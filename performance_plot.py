"""Run the centerline baseline and your policy on one start seed and plot the comparison.

    python performance_plot.py --checkpoint submission.npz --seed 1000 --output performance.png

Writes one PNG per surface (performance-dry.png, performance-low-grip.png): track trajectory,
measured speed and effective bend grip. It prints only each lap's status and time.
"""

import numpy as np


def smooth_bends(values):
    """Centered distance average, keeping straight and unvisited gaps blank."""
    result = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    cuts = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    for start, end in cuts:
        segment = values[start:end]
        weights = np.ones(min(5, len(segment)))
        result[start:end] = (np.convolve(segment, weights, mode="same")
                             / np.convolve(np.ones_like(segment), weights, mode="same"))
    return result


def _close_loop(points):
    pts = np.asarray(points, dtype=float)
    return np.vstack((pts, pts[:1]))


def plot_comparison(record, seed, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    # The laps to draw: the centerline baseline and, if present, the submitted policy
    laps = [(label, color, next(lap for lap in record[key]["episodes"] if lap["seed"] == seed))
            for key, label, color in (("baseline", "Centerline baseline", "#285273"),
                                      ("policy", "Submitted policy", "#b34026")) if key in record]
    profile = laps[0][2]["profile"]
    arc = np.asarray(profile["arc_m"])
    bends = np.asarray(profile["bend"])
    straight = np.asarray(profile["straight"])
    limit = profile["max_speed_mps"]

    fig = plt.figure(figsize=(16.5, 7.0), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.05, 1.45))
    traj_axis = fig.add_subplot(grid[:, 0])
    speed_axis = fig.add_subplot(grid[0, 1])
    grip_axis = fig.add_subplot(grid[1, 1], sharex=speed_axis)

    # 1. Track trajectory subplot
    left = _close_loop(profile["track_left_xy"])
    right = _close_loop(profile["track_right_xy"])
    center = _close_loop(profile["track_center_xy"])
    road_poly = np.vstack((left, right[::-1]))
    traj_axis.fill(road_poly[:, 0], road_poly[:, 1], color="#e5e8ea", alpha=.75, label="Track surface")
    traj_axis.plot(left[:, 0], left[:, 1], color="#5c6670", lw=1.0)
    traj_axis.plot(right[:, 0], right[:, 1], color="#5c6670", lw=1.0)
    traj_axis.plot(center[:, 0], center[:, 1], color="#7d8790", lw=.9, ls="--", label="Centerline")

    # 2. Speed & grip subplots
    speed_axis.fill_between(arc, 0, 1, where=straight, transform=speed_axis.get_xaxis_transform(),
                            step="mid", alpha=.38, color="#d6ece4", label="Straight samples")
    grip_axis.fill_between(arc, 0, 1, where=bends, transform=grip_axis.get_xaxis_transform(),
                           step="mid", alpha=.4, color="#dce7f3", label="Bend samples")

    for label, color, ep in laps:
        values = ep["profile"]
        note = f'{ep["time_s"]:.2f} s' if ep["status"] == "finished" else ep["status"].replace("_", " ")
        traj = np.asarray(values["trajectory_xy"], dtype=float)
        if len(traj):
            traj_axis.plot(traj[:, 0], traj[:, 1], color=color, lw=1.6, alpha=.9, label=f"{label} · {note}")
        speed_axis.plot(arc, np.asarray(values["speed_mps"], dtype=float), color=color,
                        lw=1.65, label=f"{label} · {note}")
        grip = np.full(arc.shape, np.nan)
        grip[bends] = np.asarray(values["effective_grip"], dtype=float)
        grip_axis.plot(arc, grip, color=color, lw=.65, marker=".", ms=2., alpha=.24)
        grip_axis.plot(arc, smooth_bends(grip), color=color, lw=1.55, label=f"{label} · 0.5 m average")
        if label == "Submitted policy" or len(laps) == 1:
            raw = np.full(arc.shape, np.nan)
            raw[bends] = np.asarray(values["inward_grip_before_slip_discount"], dtype=float)
            grip_axis.plot(arc, smooth_bends(raw), color=color, lw=1., ls=":",
                           alpha=.8, label="Before slip discount · 0.5 m average")
        if label == "Submitted policy":
            speed_axis.plot(arc, np.asarray(values["target_mps"], dtype=float), color=color,
                            lw=.9, ls=":", alpha=.72, label="Actuator speed target")

    traj_axis.set(title="Track Trajectory (XY)", xlabel="X (m)", ylabel="Y (m)")
    traj_axis.set_aspect("equal", adjustable="datalim")
    traj_axis.grid(alpha=.22)
    traj_axis.legend(loc="upper right", frameon=True, framealpha=.9, fontsize=8)

    # Reference lines: speed limit, 85% speed line and the 50% grip target
    speed_axis.axhline(limit, color="#42515d", ls="--", lw=1, label=f"Configured limit · {limit:.2f} m/s")
    speed_axis.axhline(.85 * limit, color="#657b6c", ls=":", lw=1, label="85% of configured limit")
    grip_axis.axhline(.50, color="#42515d", ls="--", lw=.9, label="50% target grip")
    speed_axis.set(ylabel="Speed (m/s)", ylim=(0, limit * 1.07))
    grip_axis.set(xlabel="Centerline distance (m)", ylabel="Effective inward grip", ylim=(0, 1.06),
                  xlim=(0, arc[-1]))
    grip_axis.yaxis.set_major_formatter(PercentFormatter(1))
    for axis in (speed_axis, grip_axis):
        axis.grid(alpha=.22)
        axis.legend(loc="lower left", bbox_to_anchor=(0., 1.005), borderaxespad=0,
                    ncol=3, frameon=False, fontsize=8)

    fig.suptitle(f'{record["layout"].title()} · {record["surface"]} · paired seed {seed}',
                 fontsize=15, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)


def _run_lap(lab, seed, act):
    """Run one lap with the given policy; return its result together with the recorded plot data."""
    from lab import InvalidAction

    obs, _ = lab.reset(seed)
    while True:
        obs.setflags(write=False)
        try:
            action = act(obs)
        except Exception:
            info = {"status": "policy_error", "time_s": float(lab._env.data.time)}
            break
        try:
            obs, _, term, trunc, info = lab.step(action)
        except InvalidAction:
            info = {"status": "invalid_action", "time_s": float(lab._env.data.time)}
            break
        if term or trunc:
            break
    return {"seed": seed, **info, "profile": lab.performance()}


def main():
    import argparse
    import importlib
    from functools import partial
    from pathlib import Path

    from lab import SURFACES, Lab, baseline

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="Frozen Q table (.npz); omit to plot the baseline only")
    parser.add_argument("--policy-module", default="q_policy",
                        help="Module providing load_policy (default: q_policy)")
    parser.add_argument("--seed", type=int, default=1000, help="Start seed of the plotted lap")
    parser.add_argument("--output", type=Path, default=Path("performance.png"))
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    factory = None
    if args.checkpoint is not None:
        factory = partial(importlib.import_module(args.policy_module).load_policy, args.checkpoint)

    for surface in SURFACES:  # always both: one figure for dry, one for low-grip
        lab = Lab(surface=surface, record=True)
        try:
            record = {"layout": "shanghai", "surface": surface,
                      "baseline": {"episodes": [_run_lap(lab, args.seed, baseline)]}}
            if factory is not None:
                record["policy"] = {"episodes": [_run_lap(lab, args.seed, factory())]}
        finally:
            lab.close()
        path = args.output.with_name(f"{args.output.stem}-{surface}{args.output.suffix or '.png'}")
        plot_comparison(record, args.seed, path)
        for key in ("baseline", "policy"):
            if key in record:
                ep = record[key]["episodes"][0]
                print(f"[{surface}] seed {args.seed} {key}: {ep['status']}, {ep['time_s']:.2f} s")
        print(f"[{surface}] plot -> {path}")


if __name__ == "__main__":
    main()
