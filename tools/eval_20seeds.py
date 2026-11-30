#!/usr/bin/env python3
"""Standardized multi-seed evaluator for AIR5058 Lab 1 racing policies."""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab import Lab  # noqa: E402


def _menger_curvature(a, b, c):
    """Return unsigned three-point Menger curvature (1/m)."""
    abx, aby = float(b[0] - a[0]), float(b[1] - a[1])
    bcx, bcy = float(c[0] - b[0]), float(c[1] - b[1])
    acx, acy = float(c[0] - a[0]), float(c[1] - a[1])
    la = math.hypot(abx, aby)
    lb = math.hypot(bcx, bcy)
    lc = math.hypot(acx, acy)
    if min(la, lb, lc) < 1e-9:
        return 0.0
    cross = abx * acy - aby * acx
    return min(2.0 * abs(cross) / (la * lb * lc), 10.0)


def _validate_q_table(checkpoint: Path):
    """Validate Q-table structure and value constraints per README."""
    with np.load(checkpoint) as data:
        if "q_table" not in data:
            raise ValueError(f"{checkpoint} missing 'q_table' key")
        q_table = np.array(data["q_table"], copy=False)
    if q_table.ndim != 2:
        raise ValueError(f"q_table must be 2-D, got {q_table.ndim}-D")
    if not np.isfinite(q_table).all():
        raise ValueError("q_table contains non-finite values")
    if q_table.shape[0] > 5000 or q_table.shape[1] > 100:
        raise ValueError(f"q_table shape {q_table.shape} exceeds 5000x100 limit")
    return tuple(int(x) for x in q_table.shape)


def _load_policy(policy_path: Path, checkpoint: Path):
    """Dynamically load load_policy(checkpoint) from the target policy file."""
    spec = importlib.util.spec_from_file_location("target_q_policy", policy_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load policy module from {policy_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_policy(checkpoint)


def _surface_score(finish_rate, lap_time, straight_ratio, grip_mean):
    """Estimated 100-point score for a single surface."""
    if finish_rate < 0.95 or not math.isfinite(lap_time):
        return 0.0
    time_pts = max(0.0, min(28.0, 28.0 * (46.0 - lap_time) / 12.0))
    straight_pts = 6.0 * min(1.0, straight_ratio / 0.70)
    grip_pts = 6.0 * min(1.0, grip_mean / 0.50)
    return 60.0 + time_pts + straight_pts + grip_pts


def evaluate(policy_path: Path, checkpoint: Path, start_seed: int, num_seeds: int):
    """Evaluate policy across dry and low-grip surfaces and compute metrics."""
    q_shape = _validate_q_table(checkpoint)
    act = _load_policy(policy_path, checkpoint)
    seeds = list(range(start_seed, start_seed + num_seeds))

    surface_stats = {}
    all_straight_lat_rms = []

    for surface in ("dry", "low-grip"):
        lab = Lab(surface=surface, record=True)
        finished = 0
        lap_times = []
        straight_ratios = []
        grip_means = []
        failures = []
        try:
            for sd in seeds:
                obs, _ = lab.reset(seed=sd)
                straight_lats = []
                while True:
                    pts = np.asarray(obs[0:6], dtype=np.float64).reshape(3, 2) * 5.0
                    if _menger_curvature(pts[0], pts[1], pts[2]) < 0.08:
                        straight_lats.append(float(obs[10]) * 1.05)
                    action = act(obs)
                    obs, _, term, trunc, info = lab.step(action)
                    if term or trunc:
                        break
                if info["status"] == "finished":
                    finished += 1
                    lap_times.append(float(info["time_s"]))
                    perf = lab.performance()
                    spds = np.array(
                        [x if x is not None else 0.0 for x in perf["speed_mps"]],
                        dtype=np.float64,
                    )
                    straight_mask = np.array(perf["straight"], dtype=bool)
                    eff_grip = np.array(
                        [x if x is not None else 0.0 for x in perf["effective_grip"]],
                        dtype=np.float64,
                    )
                    straight_ratios.append(
                        float(np.mean(spds[straight_mask] >= 4.25)) if straight_mask.any() else 0.0
                    )
                    grip_means.append(float(np.mean(eff_grip)) if len(eff_grip) else 0.0)
                    if straight_lats:
                        all_straight_lat_rms.append(
                            float(np.sqrt(np.mean(np.square(straight_lats))))
                        )
                else:
                    failures.append(
                        f"seed={sd}:{info['status']}@{info['progress'] * 100:.0f}%"
                    )
        finally:
            lab.close()

        finish_rate = finished / len(seeds)
        mean_time = float(np.mean(lap_times)) if lap_times else math.inf
        mean_straight = float(np.mean(straight_ratios)) if straight_ratios else 0.0
        mean_grip = float(np.mean(grip_means)) if grip_means else 0.0
        s_score = _surface_score(finish_rate, mean_time, mean_straight, mean_grip)
        surface_stats[surface] = {
            "finished": finished,
            "total": len(seeds),
            "finish_rate": finish_rate,
            "mean_lap_time_s": mean_time,
            "straight_ratio": mean_straight,
            "grip_mean": mean_grip,
            "surface_score": s_score,
            "failures": failures,
        }

    overall_score = 0.5 * (
        surface_stats["dry"]["surface_score"] + surface_stats["low-grip"]["surface_score"]
    )
    lat_rms = float(np.mean(all_straight_lat_rms)) if all_straight_lat_rms else 0.0

    return {
        "q_table_shape": list(q_shape),
        "start_seed": start_seed,
        "num_seeds": num_seeds,
        "dry": surface_stats["dry"],
        "low-grip": surface_stats["low-grip"],
        "straight_lat_rms_m": lat_rms,
        "overall_score": overall_score,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate AIR5058 tabular Q-learning policy")
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "submission.npz")
    parser.add_argument("--policy", type=Path, default=REPO_ROOT / "q_policy.py")
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate(args.policy.resolve(), args.checkpoint.resolve(), args.start_seed, args.num_seeds)

    d = res["dry"]
    l = res["low-grip"]
    print(
        f"=== Evaluation ({res['num_seeds']} seeds: {res['start_seed']}..{res['start_seed'] + res['num_seeds'] - 1}) "
        f"| q_table={tuple(res['q_table_shape'])} ==="
    )
    print(
        f"  dry     : {d['finished']}/{d['total']} ({d['finish_rate'] * 100:5.1f}%) | "
        f"lap={d['mean_lap_time_s']:6.2f}s | straight={d['straight_ratio'] * 100:5.1f}% | "
        f"grip={d['grip_mean'] * 100:5.1f}% | score={d['surface_score']:5.2f}"
    )
    print(
        f"  low-grip: {l['finished']}/{l['total']} ({l['finish_rate'] * 100:5.1f}%) | "
        f"lap={l['mean_lap_time_s']:6.2f}s | straight={l['straight_ratio'] * 100:5.1f}% | "
        f"grip={l['grip_mean'] * 100:5.1f}% | score={l['surface_score']:5.2f}"
    )
    print(
        f"  straight_lat_rms={res['straight_lat_rms_m']:.3f}m | OVERALL_EST_SCORE={res['overall_score']:.2f}"
    )
    if d["failures"]:
        print(f"  dry failures     : {', '.join(d['failures'])}")
    if l["failures"]:
        print(f"  low-grip failures: {', '.join(l['failures'])}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
