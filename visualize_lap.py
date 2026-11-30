"""Watch one lap in the MuJoCo window, with a live lap timer.

    python visualize_lap.py --surface dry                                  # centerline baseline
    python visualize_lap.py --checkpoint submission.npz --surface low-grip # your policy

The window shows the whole track from above. The timer starts at 0 when the car is released (0.65 m
behind the start line) and stops when the car crosses the finish line after passing all 8 checkpoints;
it is the same lap time as in the plots. Close the window to quit. macOS needs `mjpython` instead of `python`.
"""

import argparse
import importlib
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from lab import SURFACES, InvalidAction, Lab, baseline

BIG = mujoco.mjtFontScale.mjFONTSCALE_200
NORMAL = mujoco.mjtFontScale.mjFONTSCALE_150
TOPLEFT = mujoco.mjtGridPos.mjGRID_TOPLEFT
BOTTOMLEFT = mujoco.mjtGridPos.mjGRID_BOTTOMLEFT

HEADLINES = {"running": "Lap time", "ready": "Ready", "finished": "FINISHED", "off_track": "OFF TRACK",
             "rollover": "ROLLOVER", "overspeed": "OVERSPEED", "timeout": "TIME OUT",
             "invalid_action": "INVALID ACTION", "policy_error": "POLICY ERROR", "physics_error": "PHYSICS ERROR"}


def overlay(viewer, status, lap_s, gates, total_gates, speed, surface, seed):
    """Draw the lap timer (top left) and the lap details (bottom left) in the window."""
    viewer.set_texts([
        (BIG, TOPLEFT, HEADLINES.get(status, status.upper()), f"{lap_s:6.2f} s"),
        (NORMAL, BOTTOMLEFT, "Checkpoints\nSpeed\nSurface\nSeed",
         f"{gates} / {total_gates}\n{speed:4.1f} m/s\n{surface}\n{seed}"),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="Frozen Q table (.npz); omit to watch the centerline baseline")
    parser.add_argument("--policy-module", default="q_policy",
                        help="Module providing load_policy (default: q_policy)")
    parser.add_argument("--surface", choices=tuple(SURFACES), default="dry")
    parser.add_argument("--seed", type=int, default=1000, help="Start seed of the lap")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed, 1.0 = real time")
    parser.add_argument("--hold", type=float, default=0.0,
                        help="Close the window this many seconds after the lap ends (default: stay open)")
    args = parser.parse_args()
    if args.seed < 0 or args.speed <= 0 or args.hold < 0:
        parser.error("seed and hold must be nonnegative and speed positive")
    act = baseline
    if args.checkpoint is not None:
        act = importlib.import_module(args.policy_module).load_policy(args.checkpoint)

    # Build the environment with the track visuals and place the car at the start
    lab = Lab(surface=args.surface, visual=True)
    total_gates = len(lab._env.track.gates)
    obs, _ = lab.reset(args.seed)
    try:
        viewer = mujoco.viewer.launch_passive(lab.model, lab.data, show_left_ui=False, show_right_ui=False)
    except Exception as exc:
        raise SystemExit(f"Cannot open the MuJoCo window ({exc}). A graphical display is required; "
                         "on a machine without one use performance_plot.py instead.")
    try:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED   # fixed overview of the whole track
        viewer.cam.fixedcamid = lab.model.camera("overview").id
        overlay(viewer, "ready", 0., 0, total_gates, 0., args.surface, args.seed)
        viewer.sync()
        time.sleep(1.5)  # let the window appear before the car moves

        # Drive the lap: one control step per iteration, shown in the window
        info = {"status": "running", "time_s": 0., "gates": 0}
        wall_start = time.perf_counter()
        while viewer.is_running():
            obs.setflags(write=False)
            try:
                action = act(obs)
            except Exception:
                info = {**info, "status": "policy_error"}
                break
            with viewer.lock():
                try:
                    obs, _, term, trunc, info = lab.step(action)
                except InvalidAction:
                    info = {**info, "status": "invalid_action"}
                    break
            overlay(viewer, info["status"], info["time_s"], info["gates"], total_gates,
                    float(obs[13]) * lab.max_speed, args.surface, args.seed)
            viewer.sync()
            if term or trunc:
                break
            # Pace the playback so that simulated time follows the wall clock (scaled by --speed)
            delay = wall_start + lab.data.time / args.speed - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

        if not viewer.is_running() and info["status"] == "running":
            print("Window closed before the lap ended.")
            return
        status = info["status"]
        overlay(viewer, status, info["time_s"], info["gates"], total_gates,
                float(obs[13]) * lab.max_speed, args.surface, args.seed)
        viewer.sync()
        print(f"[{args.surface}] seed {args.seed}: {status}, {info['time_s']:.2f} s, "
              f"{info['gates']}/{total_gates} checkpoints")
        # Keep the final result on screen until the window is closed (or until --hold seconds have passed)
        end = time.perf_counter()
        while viewer.is_running() and (args.hold == 0 or time.perf_counter() - end < args.hold):
            time.sleep(0.1)
    finally:
        viewer.close()
        lab.close()


if __name__ == "__main__":
    main()
