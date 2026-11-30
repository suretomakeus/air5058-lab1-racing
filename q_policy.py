"""Pure tabular Q-learning racing policy (96 x 9 frozen table).

Method
------
100% plain one-step tabular Q-learning starting from an all-zero Q-table and
updated strictly by the standard Bellman TD rule:

    Q[s, a] += alpha * (r_train + gamma * max(Q[s', :]) - Q[s, a])

All state features (centerline Menger curvatures, Ackermann steering curvature
from obs[18], forward speed, mirrored lateral error, and single-frame sideslip
angle from obs[13:15]) are pure functions of a single read-only observation
frame. Inference is strictly a stateless greedy argmax lookup in the frozen
Q-table.
"""

import math

import numpy as np

from lab import Lab


# ===========================================================================
# [TODO 1] Discrete action space (right-turn baseline view)
# ===========================================================================
ACTIONS = (
    (+0.00, 3.05),  # 0: safe fallback / centerline
    (+0.00, 4.98),  # 1: main straight full sprint
    (+0.00, 4.55),  # 2: short straight fast cruise
    (-0.45, 4.20),  # 3: gentle bend fast inside
    (-0.55, 3.70),  # 4: medium bend fast inside
    (-0.45, 3.35),  # 5: medium-sharp planted inside
    (-0.22, 2.95),  # 6: hairpin planted inside
    (+0.00, 2.75),  # 7: hairpin low-grip brake / slip recovery
    (+0.40, 3.15),  # 8: outside entry / recovery
)
N_ACTIONS = len(ACTIONS)


# ===========================================================================
# [TODO 2] State features and binning (mirrored into the right-turn view)
# ===========================================================================
CURV_NEAR_BINS = (0.1, 0.28, 0.5)
CURV_MID_BINS = (0.22,)
CURV_FAR_BINS = (0.35,)
SPEED_BINS = (3.25, 4.2)
LAT_BINS = (0.25,)
STEER_WEIGHT = 0.0
USE_SLIP_BIN = False
SLIP_ANGLE_BIN = 0.12

N_NEAR = 4
N_MID = 2
N_FAR = 2
N_SPD = 3
N_LAT = 2
N_SLIP = 1
N_STATES = N_NEAR * N_MID * N_FAR * N_SPD * N_LAT * N_SLIP  # 96

SIGN_NEAR_DEADZONE = 0.04
SIGN_FAR_DEADZONE = 0.06

# Training-only physics shaping constants (never used at inference)
A_LAT = 4.45
A_BRAKE = 3.1
D_MID = 0.88
D_FAR = 1.92
CORNER_FLOOR = 2.95
OVERSPEED_GAIN = 1.85
HAIRPIN_KAPPA = 0.5
HAIRPIN_OFF_LIMIT = -0.3
HAIRPIN_OFF_PEN = 0.55
STRAIGHT_NEAR_K = 0.1
STRAIGHT_MID_K = 0.18
STRAIGHT_BONUS = 0.35
STRAIGHT_OFF_PEN = 0.3
STRAIGHT_LAT_PEN = 0.12
STEER_CHANGE_PEN = 0.07
GRIP_RISK_PEN = 0.85
CORNER_GRIP_BONUS = 0.3
SLIP_PEN = 1.3
SLIP_A_LAT_SCALE = 0.82


def _lookahead_points(observation):
    """Pure helper: 5 centerline lookahead (x, y) points in meters."""
    return np.array(observation[0:10], dtype=np.float64, copy=True).reshape(5, 2) * 5.0


def _menger_curvature(a, b, c):
    """Unsigned three-point Menger curvature (1/m) of a -> b -> c."""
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


def _curvatures(observation):
    """Return (k_eff_near, k_mid, k_far, k_near_raw), all >= 0, from a single frame."""
    pts = _lookahead_points(observation)
    k_near_raw = _menger_curvature(pts[0], pts[1], pts[2])
    k_mid = _menger_curvature(pts[1], pts[2], pts[3])
    k_far = _menger_curvature(pts[2], pts[3], pts[4])
    k_steer = abs(math.tan(float(observation[18]) * 0.44)) / 0.384
    k_eff_near = max(k_near_raw, STEER_WEIGHT * k_steer)
    return k_eff_near, k_mid, k_far, k_near_raw


def _sideslip_angle(observation):
    """Single-frame sideslip angle |beta| in radians."""
    v_fwd = 5.0 * float(observation[13])
    v_lat = abs(5.0 * float(observation[14]))
    return math.atan2(v_lat, max(abs(v_fwd), 0.5))


def _turn_sign(observation):
    """+1 in the right-turn/straight standard view, -1 for a left corner."""
    y_near = float(observation[5])
    if abs(y_near) >= SIGN_NEAR_DEADZONE:
        return -1.0 if y_near > 0.0 else 1.0
    y_far = float(observation[9])
    if abs(y_far) >= SIGN_FAR_DEADZONE:
        return -1.0 if y_far > 0.0 else 1.0
    return 1.0


def encode_state(observation):
    """[TODO 2] Map a read-only observation to a Q-table row index (pure)."""
    sgn = _turn_sign(observation)
    k_near, k_mid, k_far, _ = _curvatures(observation)
    v_fwd = 5.0 * float(observation[13])
    lat = sgn * float(observation[10])

    near_b = int(np.digitize(k_near, CURV_NEAR_BINS))
    mid_b = int(np.digitize(k_mid, CURV_MID_BINS))
    far_b = int(np.digitize(k_far, CURV_FAR_BINS))
    spd_b = int(np.digitize(v_fwd, SPEED_BINS))
    lat_b = int(np.digitize(lat, LAT_BINS))

    idx = (((near_b * N_MID + mid_b) * N_FAR + far_b) * N_SPD + spd_b) * N_LAT + lat_b
    if USE_SLIP_BIN:
        slip_b = 1 if _sideslip_angle(observation) >= SLIP_ANGLE_BIN else 0
        idx = idx * N_SLIP + slip_b
    return idx


def decode_action(column):
    """Map a Q-table column to the right-turn-view (offset, speed) pair."""
    return ACTIONS[int(column)]


def decode_action_for_obs(column, observation):
    """Decode column and un-mirror lateral offset for this observation (pure)."""
    offset, speed = ACTIONS[int(column)]
    return (offset * _turn_sign(observation), speed)


# ===========================================================================
# [TODO 3] Base reward + training-only physics & grip-aligned shaping
# ===========================================================================
def reward(signals):
    """[TODO 3] Per-step base reward from RewardSignals."""
    r = 2.2 * float(signals.progress_delta_m)
    r -= GRIP_RISK_PEN * float(signals.grip_risk_sq)

    clearance = float(signals.clearance_m)
    if clearance < 0.15:
        r -= 0.50 * (0.15 - clearance) / 0.15

    r -= STEER_CHANGE_PEN * abs(float(signals.steering_change))

    if signals.finished:
        r += 35.0
    elif signals.failed:
        r -= 38.0
    elif signals.timed_out:
        r -= 15.0
    return r


def _physics_shape(observation, cmd_offset, cmd_speed, next_obs):
    """Single-frame physics braking-envelope, grip, and straight shaping (train only)."""
    k_eff, k_mid, k_far, k_raw = _curvatures(observation)
    beta_now = _sideslip_angle(observation)
    beta_next = _sideslip_angle(next_obs)
    slipping = beta_now >= SLIP_ANGLE_BIN

    a_lat_eff = A_LAT * (SLIP_A_LAT_SCALE if slipping else 1.0)
    v_near = max(CORNER_FLOOR, math.sqrt(a_lat_eff / max(k_eff, 1e-4)))
    v_mid = math.sqrt(a_lat_eff / max(k_mid, 1e-4) + 2.0 * A_BRAKE * D_MID)
    v_far = math.sqrt(a_lat_eff / max(k_far, 1e-4) + 2.0 * A_BRAKE * D_FAR)
    v_env = min(5.0, v_near, v_mid, v_far)

    shape = 0.0
    if cmd_speed > v_env:
        shape -= OVERSPEED_GAIN * (cmd_speed - v_env)

    # Hairpin inside-curb safety
    if k_raw >= HAIRPIN_KAPPA and cmd_offset < HAIRPIN_OFF_LIMIT:
        shape -= HAIRPIN_OFF_PEN

    # Straight-line speed & smoothness (directly aligned with 6-pt straight metric)
    if k_raw < STRAIGHT_NEAR_K and k_mid < STRAIGHT_MID_K:
        shape -= STRAIGHT_OFF_PEN * abs(float(cmd_offset))
        shape -= STRAIGHT_LAT_PEN * abs(float(next_obs[10]))
        v_next = 5.0 * float(next_obs[13])
        if v_next >= 4.25 and abs(float(next_obs[10])) < 0.35:
            shape += STRAIGHT_BONUS
        elif v_next >= 4.25:
            shape += 0.5 * STRAIGHT_BONUS

    # Corner grip & anti-slide shaping (aligned with 6-pt grip metric: SLIP_FULL = 12 deg = 0.209 rad)
    if k_raw >= 0.25:
        v_next = 5.0 * float(next_obs[13])
        yaw_next = abs(5.0 * float(next_obs[15]))
        a_lat_actual = min(6.5, v_next * yaw_next)
        if beta_next < 0.20:
            shape += CORNER_GRIP_BONUS * (a_lat_actual / 5.5)
        else:
            shape -= SLIP_PEN * (beta_next - 0.18)
    elif beta_next > 0.20:
        shape -= SLIP_PEN * (beta_next - 0.18)

    return shape


# ===========================================================================
# [TODO 4] Pure tabular Q-learning training with incremental best saving
# ===========================================================================
VALIDATION_SEEDS = (200, 201, 202, 203)
SURFACES = ("dry", "low-grip")


def _validate(q_table, val_labs, seeds=VALIDATION_SEEDS):
    """Greedy validation: finish rate and mean lap time on both surfaces."""
    stats = {}
    for surface in SURFACES:
        lab = val_labs[surface]
        finished, times = 0, []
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
        stats[surface] = (
            finished / len(seeds),
            float(np.mean(times)) if times else math.inf,
        )

    ok = all(math.isfinite(stats[s][1]) and stats[s][0] >= 1.0 for s in SURFACES)
    lap = sum(stats[s][1] for s in SURFACES)
    return ok, lap, stats


def _fmt(stats):
    return " | ".join(
        f"{s}: {stats[s][0] * 100:3.0f}% {stats[s][1]:6.2f}s"
        if math.isfinite(stats[s][1])
        else f"{s}: {stats[s][0] * 100:3.0f}%   n/a"
        for s in SURFACES
    )


def train(output_path, seed=42, episodes=180):
    """[TODO 4] Plain one-step tabular Q-learning from an all-zero table."""
    if episodes < 1:
        raise ValueError("episodes must be >= 1: pure Q-learning requires training")
    rng = np.random.default_rng(seed)
    q_table = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)

    gamma = 0.96
    alpha_start, alpha_end = 0.26, 0.03
    eps_start, eps_end = 0.28, 0.02
    val_start = 60
    val_every = 20

    labs = {s: Lab(surface=s, reward_fn=reward) for s in SURFACES}
    val_labs = {s: Lab(surface=s, record=False) for s in SURFACES}

    best_q_table = None
    best_lap = math.inf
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

                obs, s_idx = next_obs, next_s
                if terminated or truncated:
                    break

            if (ep + 1) >= val_start and ((ep + 1) % val_every == 0 or ep + 1 == episodes):
                ok, lap, stats = _validate(q_table, val_labs)
                print(f"  val @ ep{ep + 1:3d}: {_fmt(stats)}", flush=True)
                if ok and lap < best_lap:
                    best_lap = lap
                    best_q_table = q_table.copy()
                    np.savez(output_path, q_table=best_q_table)
                    print(f"  val @ ep{ep + 1:3d}: new best (combined {lap:.2f}s)", flush=True)
    finally:
        for lab in labs.values():
            lab.close()
        for lab in val_labs.values():
            lab.close()

    if best_q_table is None:
        print("Warning: no checkpoint reached 100% finishes on both surfaces; saving final trained table")
        best_q_table = q_table.copy()
    np.savez(output_path, q_table=best_q_table)
    print(f"Saved Q-table {best_q_table.shape} to {output_path} (best combined lap {best_lap:.2f}s)")


def load_policy(checkpoint):
    """Load the frozen Q-table and return a stateless, deterministic greedy policy."""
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

    parser = argparse.ArgumentParser(description="Train tabular Q-learning racing policy on Shanghai")
    parser.add_argument("--output", type=Path, default=Path("submission.npz"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=180)
    args = parser.parse_args()
    train(args.output, args.seed, args.episodes)
