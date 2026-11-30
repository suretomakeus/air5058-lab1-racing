"""Basic tabular Q-learning policy (complete reference implementation; it runs as is and reliably gets
the 60+ base points).

How to run (from the project directory, i.e. the directory that contains lab.py):
    python baseline/baseline_q_policy.py --output baseline_submission.npz
    python performance_plot.py --policy-module baseline.baseline_q_policy --checkpoint baseline_submission.npz

No trained weights are included; run the training command above to obtain baseline_submission.npz yourself.
"""

import sys
from pathlib import Path

import numpy as np

# Make sure lab.py in the parent directory can be imported also when running from the baseline/ directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab import Lab


# 1. Discrete action set: only drive along the track centerline (lateral offset 0.0 m) at a fixed low speed
ACTIONS = (
    (0.0, 2.80),
    (0.0, 3.20),
)
N_ACTIONS = len(ACTIONS)

# 2. State binning: only split by the current lateral error into 3 states (left / center / right)
LAT_BINS = (-0.35, 0.35)
N_STATES = 3


def encode_state(observation):
    """Map the 20-dimensional continuous observation to a discrete state index (0 ~ N_STATES - 1)."""
    lateral_norm = float(observation[10])  # current lateral error / half_width
    return int(np.digitize(lateral_norm, LAT_BINS))


def decode_action(column):
    """Map the discrete action index to (lateral offset in m, target speed in m/s)."""
    return ACTIONS[int(column)]


def reward(signals):
    """Basic reward: encourage progress along the track; penalize leaving the track, rollover, overspeed
    or timeout."""
    r = float(signals.progress_delta_m)
    if signals.finished:
        r += 20.0
    elif signals.failed:
        r -= 20.0
    elif signals.timed_out:
        r -= 10.0
    return r


def train(output_path, seed=42, episodes=12):
    """Train the basic Q-table alternately on the dry and low-grip surfaces and save it."""
    rng = np.random.default_rng(seed)
    q_table = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
    gamma = 0.98
    alpha = 0.20

    labs = {
        "dry": Lab(surface="dry", reward_fn=reward),
        "low-grip": Lab(surface="low-grip", reward_fn=reward),
    }
    try:
        for ep in range(episodes):
            surface = "dry" if ep % 2 == 0 else "low-grip"
            lab = labs[surface]
            # Exploration rate decays linearly, with a floor of 0.05
            eps = max(0.05, 0.30 * (1.0 - ep / max(1, episodes - 1)))

            obs, _ = lab.reset(seed=int(seed + ep))
            s_idx = encode_state(obs)
            while True:
                # epsilon-greedy exploration
                if rng.random() < eps:
                    a_idx = int(rng.integers(N_ACTIONS))
                else:
                    a_idx = int(np.argmax(q_table[s_idx]))

                next_obs, r, term, trunc, info = lab.step(decode_action(a_idx))
                ns_idx = encode_state(next_obs)

                # One-step Q-learning update
                target = r if term else r + gamma * float(np.max(q_table[ns_idx]))
                q_table[s_idx, a_idx] += alpha * (target - q_table[s_idx, a_idx])
                s_idx = ns_idx

                if term or trunc:
                    print(
                        f"ep {ep + 1:2d}/{episodes} [{surface:8s}] "
                        f"status={info['status']:8s} time={info['time_s']:5.2f}s"
                    )
                    break
    finally:
        for lab in labs.values():
            lab.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, q_table=q_table)
    print(f"Saved baseline Q-table {q_table.shape} to {output_path}")


def load_policy(checkpoint):
    """Load the frozen Q-table and return a stateless, deterministic greedy decision function act(observation)."""
    with np.load(checkpoint) as data:
        q_table = np.array(data["q_table"], copy=True)

    def act(observation):
        s_idx = encode_state(observation)
        a_idx = int(np.argmax(q_table[s_idx]))
        return decode_action(a_idx)

    return act


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the basic centerline Q-learning baseline")
    parser.add_argument("--output", type=Path, default=Path("baseline_submission.npz"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=12)
    args = parser.parse_args()
    train(args.output, args.seed, args.episodes)
