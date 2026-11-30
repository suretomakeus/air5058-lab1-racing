"""Pure tabular Q-learning racing policy (288 x 12 frozen table).

100% plain one-step tabular Q-learning starting from an all-zero Q-table and
updated strictly by the standard Bellman TD rule:
    Q[s, a] += alpha * (r_train + gamma * max(Q[s', :]) - Q[s, a])
All state features are pure functions of a single read-only observation frame.
Inference is strictly a stateless greedy argmax lookup in the frozen Q-table.
"""

import math
import numpy as np
from lab import Lab

ACTIONS = ((0.0, 2.85), (0.0, 4.98), (0.38, 4.8), (0.4, 3.7), (0.38, 2.8), (-0.55, 4.65), (-0.55, 4.05), (-0.55, 3.5), (-0.55, 3.05), (-0.52, 2.65), (-0.35, 2.35), (-0.25, 2.7))
N_ACTIONS = len(ACTIONS)

STATE_MODE = 'compact288'
CURV_NOW_BINS = (0.12, 0.28, 0.5)
CURV_APEX_BINS = (0.12, 0.28, 0.5)
CURV_MID_BINS = (0.2, 0.48)
CURV_FAR_BINS = (0.35,)
CURV_BRAKE_BINS = (0.22, 0.48)
SPEED_BINS = (3.1, 4.15)
LAT_BINS = (0.15,)
SLIP_BIN = 0.08
STEER_WEIGHT = 0.58
N_STATES = 288

# Training-only physics shaping & RL constants (never used at inference)
GAMMA = 0.85
TIME_COST = 1.65
A_LAT = 4.8
A_LAT_SLIP = 3.8
A_BRAKE = 3.45
D_NEAR = 0.45
D_MID = 1.35
D_FAR = 2.65
V_FLOOR = 2.35
SLIP_V_CAP = 2.75
OFF_APEX = 0.55
OFF_ENTRY = 0.38
OFF_EXIT = 0.36
W_OVER = 1.7
W_UNDER = 0.7
W_LINE = 0.9
W_GRIP = 0.45
W_SLIP = 1.5
PROGRESS_GAIN = 2.6
GRIP_RISK_PEN = 0.45
REPLAY_ITERS = 800
REPLAY_ALPHA_SCALE = 0.22


def _signed_menger(a, b, c):
    """Signed three-point Menger curvature (1/m): >0 left turn, <0 right turn."""
    abx, aby = float(b[0] - a[0]), float(b[1] - a[1])
    bcx, bcy = float(c[0] - b[0]), float(c[1] - b[1])
    acx, acy = float(c[0] - a[0]), float(c[1] - a[1])
    la = math.hypot(abx, aby)
    lb = math.hypot(bcx, bcy)
    lc = math.hypot(acx, acy)
    if min(la, lb, lc) < 1e-9:
        return 0.0
    cross = abx * acy - aby * acx
    k = 2.0 * cross / (la * lb * lc)
    return max(-10.0, min(10.0, k))


def _features(observation):
    """Pure single-frame physical feature extraction from read-only obs."""
    pts = np.array(observation[0:10], dtype=np.float64, copy=True).reshape(5, 2) * 5.0
    lat = float(observation[10]) * 1.05
    sh = float(observation[11])
    ch = float(observation[12])
    p_car = (-lat * sh, -lat * ch)

    k_imm = _signed_menger(p_car, pts[0], pts[1])
    k0 = _signed_menger(pts[0], pts[1], pts[2])
    k1 = _signed_menger(pts[1], pts[2], pts[3])
    k2 = _signed_menger(pts[2], pts[3], pts[4])
    k_steer = abs(math.tan(float(observation[18]) * 0.44)) / 0.384
    k_now = max(abs(k_imm), STEER_WEIGHT * k_steer)

    v_fwd = 5.0 * float(observation[13])
    v_lat = abs(5.0 * float(observation[14]))
    beta = math.atan2(v_lat, max(abs(v_fwd), 0.5))

    if abs(k0) >= 0.12:
        sgn = -1.0 if k0 > 0.0 else 1.0
    elif abs(k1) >= 0.16:
        sgn = -1.0 if k1 > 0.0 else 1.0
    elif abs(k2) >= 0.20:
        sgn = -1.0 if k2 > 0.0 else 1.0
    elif abs(k_imm) >= 0.14:
        sgn = -1.0 if k_imm > 0.0 else 1.0
    else:
        sgn = 1.0

    return k_imm, k0, k1, k2, k_now, v_fwd, float(observation[10]), beta, sgn


def _turn_sign(observation):
    """Heading/position-invariant turn mirror sign (+1 right/straight, -1 left)."""
    return _features(observation)[8]


def _bin_val(val, edges):
    b = 0
    for e in edges:
        if val >= e:
            b += 1
        else:
            break
    return b


def encode_state(observation):
    """Map a read-only observation to a Q-table row index (pure)."""
    k_imm, k0, k1, k2, k_now, v_fwd, lat_norm, beta, sgn = _features(observation)
    b_now = _bin_val(k_now, CURV_NOW_BINS)
    b_apex = _bin_val(abs(k0), CURV_APEX_BINS)
    b_spd = _bin_val(v_fwd, SPEED_BINS)
    b_slip = 1 if beta >= SLIP_BIN else 0

    n_apex = len(CURV_APEX_BINS) + 1
    n_spd = len(SPEED_BINS) + 1

    if STATE_MODE == "compact288":
        k_brake = max(abs(k1), 0.72 * abs(k2))
        b_brk = _bin_val(k_brake, CURV_BRAKE_BINS)
        n_brk = len(CURV_BRAKE_BINS) + 1
        return (((b_now * n_apex + b_apex) * n_brk + b_brk) * n_spd + b_spd) * 2 + b_slip

    if STATE_MODE == "compact576":
        k_brake = max(abs(k1), 0.72 * abs(k2))
        b_brk = _bin_val(k_brake, CURV_BRAKE_BINS)
        b_lat = _bin_val(sgn * lat_norm, LAT_BINS)
        n_brk = len(CURV_BRAKE_BINS) + 1
        n_lat = len(LAT_BINS) + 1
        return ((((b_now * n_apex + b_apex) * n_brk + b_brk) * n_spd + b_spd) * n_lat + b_lat) * 2 + b_slip

    if STATE_MODE == "rich720":
        b_mid = _bin_val(abs(k1), CURV_MID_BINS)
        b_far = _bin_val(abs(k2), CURV_FAR_BINS)
        n_mid = len(CURV_MID_BINS) + 1
        n_far = len(CURV_FAR_BINS) + 1
        return ((((b_now * n_apex + b_apex) * n_mid + b_mid) * n_far + b_far) * n_spd + b_spd) * 2 + b_slip

    raise ValueError(f"Unknown STATE_MODE: {STATE_MODE}")


def decode_action(column):
    return ACTIONS[int(column)]


def decode_action_for_obs(column, observation):
    offset, speed = ACTIONS[int(column)]
    return (offset * _turn_sign(observation), speed)


def reward(signals):
    """Per-step shortest-path reward (negative living cost prevents loitering)."""
    r = PROGRESS_GAIN * float(signals.progress_delta_m) - TIME_COST
    r -= GRIP_RISK_PEN * float(signals.grip_risk_sq)
    clearance = float(signals.clearance_m)
    if clearance < 0.14:
        r -= 0.60 * (0.14 - clearance) / 0.14
    r -= 0.04 * abs(float(signals.steering_change))
    if signals.finished:
        r += 15.0
    elif signals.failed:
        r -= 35.0
    elif signals.timed_out:
        r -= 15.0
    return r


def _physics_shape(observation, cmd_offset, cmd_speed, next_obs):
    """Training-only physics shaping aligned with lap time, straight speed & corner grip."""
    k_imm, k0, k1, k2, k_now, v_fwd, lat_norm, beta, sgn = _features(observation)
    v_next = 5.0 * float(next_obs[13])
    v_lat_next = abs(5.0 * float(next_obs[14]))
    beta_next = math.atan2(v_lat_next, max(abs(v_next), 0.5))
    slipping = beta >= SLIP_BIN

    if slipping:
        v_env = min(SLIP_V_CAP, math.sqrt(A_LAT_SLIP / max(k_now, 1e-4)))
    else:
        v_now = max(V_FLOOR, math.sqrt(A_LAT / max(k_now, 1e-4)))
        v0 = max(V_FLOOR, math.sqrt(A_LAT / max(abs(k0), 1e-4) + 2.0 * A_BRAKE * D_NEAR))
        v1 = math.sqrt(A_LAT / max(abs(k1), 1e-4) + 2.0 * A_BRAKE * D_MID)
        v2 = math.sqrt(A_LAT / max(abs(k2), 1e-4) + 2.0 * A_BRAKE * D_FAR)
        v_env = min(4.98, v_now, v0, v1, v2)

    shape = 0.0
    if cmd_speed > v_env:
        shape -= W_OVER * (cmd_speed - v_env)
    elif not slipping:
        shape -= W_UNDER * (v_env - cmd_speed)

    if slipping:
        target_off = -0.25 if abs(k0) >= 0.15 else 0.0
    elif abs(k0) >= 0.16:
        target_off = -OFF_APEX
    elif abs(k_imm) >= 0.22 and abs(k0) < 0.14:
        target_off = +OFF_EXIT
    elif abs(k1) >= 0.22 or abs(k2) >= 0.35:
        target_off = +OFF_ENTRY
    else:
        target_off = 0.0
    shape -= W_LINE * abs(cmd_offset - target_off)

    if abs(k_imm) < 0.10 and abs(k0) < 0.10 and abs(k1) < 0.18 and abs(k2) < 0.28:
        shape -= 0.12 * abs(float(next_obs[10]))
        if v_next >= 4.25:
            shape += 0.35

    if max(abs(k_imm), abs(k0)) >= 0.25:
        yaw_next = abs(5.0 * float(next_obs[15]))
        a_lat_actual = min(6.5, v_next * yaw_next)
        if beta_next < 0.19:
            shape += W_GRIP * (a_lat_actual / 5.5)
        else:
            shape -= W_SLIP * (beta_next - 0.17)
    elif beta_next > 0.18:
        shape -= W_SLIP * (beta_next - 0.16)

    return shape


VALIDATION_SEEDS = (200, 201, 202)
SURFACES = ("dry", "low-grip")


def _surface_score(finish_rate, lap_time, straight_ratio, grip_mean):
    if finish_rate < 0.95 or not math.isfinite(lap_time):
        return 0.0
    time_pts = max(0.0, min(28.0, 28.0 * (46.0 - lap_time) / 12.0))
    straight_pts = 6.0 * min(1.0, straight_ratio / 0.70)
    grip_pts = 6.0 * min(1.0, grip_mean / 0.50)
    return 60.0 + time_pts + straight_pts + grip_pts


def _validate(q_table, val_labs, seeds=VALIDATION_SEEDS):
    stats = {}
    scores = []
    for surface in SURFACES:
        lab = val_labs[surface]
        finished, times, srs, gms = 0, [], [], []
        for sd in seeds:
            obs, _ = lab.reset(seed=int(sd))
            while True:
                s_idx = encode_state(obs)
                a_idx = int(np.argmax(q_table[s_idx]))
                obs, _, term, trunc, info = lab.step(decode_action_for_obs(a_idx, obs))
                if term or trunc:
                    break
            if info["status"] == "finished":
                finished += 1
                times.append(float(info["time_s"]))
                perf = lab.performance()
                spds = np.array([x if x is not None else 0.0 for x in perf["speed_mps"]], dtype=np.float64)
                sm = np.array(perf["straight"], dtype=bool)
                eg = np.array([x if x is not None else 0.0 for x in perf["effective_grip"]], dtype=np.float64)
                srs.append(float(np.mean(spds[sm] >= 4.25)) if sm.any() else 0.0)
                gms.append(float(np.mean(eg)) if len(eg) else 0.0)
        fr = finished / len(seeds)
        mt = float(np.mean(times)) if times else math.inf
        msr = float(np.mean(srs)) if srs else 0.0
        mgm = float(np.mean(gms)) if gms else 0.0
        sc = _surface_score(fr, mt, msr, mgm)
        scores.append(sc)
        stats[surface] = (fr, mt, msr, mgm, sc)
    ok = all(stats[s][0] >= 1.0 and math.isfinite(stats[s][1]) for s in SURFACES)
    avg_score = 0.5 * sum(scores)
    return ok, avg_score, stats


def train(output_path, seed=42, episodes=100):
    """Pure one-step tabular Q-learning from all-zero table with uniform experience replay."""
    if episodes < 1:
        raise ValueError("episodes must be >= 1")
    rng = np.random.default_rng(seed)
    q_table = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)

    gamma = GAMMA
    alpha_start, alpha_end = 0.25, 0.03
    eps_start, eps_end = 0.25, 0.015
    val_points = set(range(max(40, episodes // 2), episodes + 1, 20))
    val_points.add(episodes)

    buf_cap = 60000
    buf_s = np.empty(buf_cap, dtype=np.int32)
    buf_a = np.empty(buf_cap, dtype=np.int32)
    buf_r = np.empty(buf_cap, dtype=np.float64)
    buf_ns = np.empty(buf_cap, dtype=np.int32)
    buf_term = np.empty(buf_cap, dtype=np.bool_)
    buf_len = 0
    buf_ptr = 0

    labs = {s: Lab(surface=s, reward_fn=reward) for s in SURFACES}
    val_labs = {s: Lab(surface=s, record=True) for s in SURFACES}

    best_q_table = None
    best_score = -1.0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        for ep in range(episodes):
            frac = ep / max(episodes - 1, 1)
            alpha = alpha_start * (alpha_end / alpha_start) ** frac
            eps = eps_start * (eps_end / eps_start) ** frac

            surface = SURFACES[ep % len(SURFACES)]
            lab = labs[surface]
            obs, _ = lab.reset(seed=int(rng.integers(0, 1_000_000)))
            s_idx = encode_state(obs)

            while True:
                if rng.random() < eps:
                    a_idx = int(rng.integers(N_ACTIONS))
                else:
                    row = q_table[s_idx]
                    best_val = row.max()
                    best_cols = np.flatnonzero(row == best_val)
                    a_idx = int(best_cols[0] if len(best_cols) == 1 else rng.choice(best_cols))

                cmd_offset, cmd_speed = decode_action(a_idx)
                next_obs, base_r, terminated, truncated, _ = lab.step(
                    decode_action_for_obs(a_idx, obs)
                )
                r_train = base_r + _physics_shape(obs, cmd_offset, cmd_speed, next_obs)
                next_s = encode_state(next_obs)
                target = r_train if terminated else r_train + gamma * float(q_table[next_s].max())
                q_table[s_idx, a_idx] += alpha * (target - q_table[s_idx, a_idx])

                buf_s[buf_ptr] = s_idx
                buf_a[buf_ptr] = a_idx
                buf_r[buf_ptr] = r_train
                buf_ns[buf_ptr] = next_s
                buf_term[buf_ptr] = terminated
                buf_ptr = (buf_ptr + 1) % buf_cap
                if buf_len < buf_cap:
                    buf_len += 1

                obs, s_idx = next_obs, next_s
                if terminated or truncated:
                    break

            if buf_len >= 500 and REPLAY_ITERS > 0:
                alpha_rep = alpha * REPLAY_ALPHA_SCALE
                idxs = rng.integers(0, buf_len, size=REPLAY_ITERS)
                for idx in idxs:
                    si = buf_s[idx]
                    ai = buf_a[idx]
                    ri = buf_r[idx]
                    nsi = buf_ns[idx]
                    tgt = ri if buf_term[idx] else ri + gamma * float(q_table[nsi].max())
                    q_table[si, ai] += alpha_rep * (tgt - q_table[si, ai])

            if (ep + 1) in val_points:
                ok, sc, stats = _validate(q_table, val_labs)
                d, l = stats["dry"], stats["low-grip"]
                print(
                    f"  val @ ep{ep + 1:3d}: sc={sc:5.2f} | "
                    f"D {d[0]*100:3.0f}% {d[1]:5.2f}s str={d[2]*100:2.0f}% grp={d[3]*100:4.1f}% | "
                    f"L {l[0]*100:3.0f}% {l[1]:5.2f}s str={l[2]*100:2.0f}% grp={l[3]*100:4.1f}%",
                    flush=True,
                )
                if ok and sc > best_score:
                    best_score = sc
                    best_q_table = q_table.copy()
                    np.savez(output_path, q_table=best_q_table)
    finally:
        for lab in labs.values():
            lab.close()
        for lab in val_labs.values():
            lab.close()

    if best_q_table is None:
        best_q_table = q_table.copy()
    np.savez(output_path, q_table=best_q_table)
    print(f"Saved Q-table {best_q_table.shape} to {output_path} (best val score {best_score:.2f})")


def load_policy(checkpoint):
    with np.load(checkpoint) as data:
        q_table = np.array(data["q_table"], copy=True)

    def act(observation):
        s_idx = encode_state(observation)
        a_idx = int(np.argmax(q_table[s_idx]))
        return decode_action_for_obs(a_idx, observation)

    return act


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("submission.npz"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    train(args.output, args.seed, args.episodes)
