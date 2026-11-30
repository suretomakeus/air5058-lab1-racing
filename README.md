# AIR5058 · Lab 1 · Tabular Q-learning Control of a MuJoCo Race Car

## 1. Assignment Goal

Use the **tabular Q-learning** from Lecture 6 to train a race car on the Shanghai track in MuJoCo. Design the **state features and binning, the discrete actions, the reward function and the training strategy** yourself, and submit **one and the same frozen Q-table** that finishes the lap reliably on both the **dry** and the **low-grip** surface, while driving as fast as possible.

---

## 2. Environment Setup

Install Miniconda or Anaconda first. Then run in this directory:

```bash
conda env create -f environment.yml
conda activate air5058-lab1-racing
```

The environment is Python 3.11 + mujoco, gymnasium, numpy and matplotlib. Every time you open a new terminal, run `conda activate air5058-lab1-racing` first.

**Files** (all commands are run in this directory):

- [q_policy.py](q_policy.py): the policy template, **the only code file you need to modify**;
- [baseline/baseline_q_policy.py](baseline/baseline_q_policy.py): the complete reference code of the basic centerline version (no weights are included; you have to train it yourself);
- The other files (`lab.py`, `racing/`, `telemetry.py`, `performance_plot.py`, `visualize_lap.py`) are the framework; **do not modify them**.

---

## 3. Interface

**Action**: at every step the policy outputs `(lateral offset offset, target speed speed)`. A positive `offset` means left, with a range of ±1.05 m; `speed` ranges from 0 to 5.00 m/s. A built-in common executor in the environment converts them into steering and drive/brake commands. The baseline is a fixed centerline cruise with `offset = 0` and `speed = 3.20 m/s`.

**Observation**: a 20-dimensional vector; the shape of the track can only be obtained from the centerline lookahead points.

| Index | Meaning | Normalization and sign |
| --- | --- | --- |
| 0–9 | The 5 centerline lookahead points `x0, y0, …, x4, y4`: they lie on the centerline, 0.6 / 1.3 / 2.2 / 3.5 / 5.0 m ahead of the car's projection point along the centerline; car body frame, x forward, y left | meters ÷ 5.0 |
| 10 | Lateral error | ÷ 1.05 m; a positive value means the car is to the left of the centerline |
| 11, 12 | sin and cos of the heading error (car heading minus centerline tangent direction) | positive when the car's nose points to the left |
| 13 | Forward speed | m/s ÷ 5.0 |
| 14 | Lateral (sideslip) speed | m/s ÷ 5.0; positive to the left |
| 15 | Yaw rate | rad/s ÷ 5.0; counter-clockwise is positive |
| 16, 17 | Left and right front wheel angle | ÷ 0.54 rad; positive to the left |
| 18 | Equivalent steering angle | ÷ 0.44 rad; positive to the left |
| 19 | Current target speed | m/s ÷ 5.0 |

The observation contains no absolute position, no distance driven and no surface type. Start: the car starts at rest 0.65 m behind the start line, with the lateral error random within ±0.25 m and the heading error random within ±0.14 rad.

---

## 4. Vehicle and Track

| Item | Specification |
| --- | --- |
| Vehicle | Front-wheel steering, rear-wheel drive, four-wheel braking; mass 1.77 kg, wheelbase 0.384 m |
| Steering | Equivalent steering command ±25.2°, single front wheel angle limit ±30.9°, wheel angle rate limit 1.85 rad/s |
| Acceleration and braking | The target speed can rise by at most 3.0 m/s per second and fall by at most 5.0 m/s per second; the actual acceleration is limited by tire grip |
| Speed | Target speed 0–5.00 m/s, top speed on flat ground about 4.98 m/s; an actual speed above 5.10 m/s for 0.10 s is judged as overspeed |
| Surface | Dry friction coefficient 0.65, low-grip 0.55; the theoretical pure lateral acceleration limits are 6.38 and 5.40 m/s² respectively |
| Track | Shanghai track, about 136.4 m per lap, 2.10 m wide, minimum corner radius about 1.23 m; control period 0.05 s |

Both surfaces use the same Q-table, and the surface type is not given to the policy; please alternate the two surfaces during training (the template is already written this way).

---

## 5. Rules

1. **Finishing**: pass all 8 checkpoints in order and cross the finish line within **55.0 seconds**. The official result is evaluated by the TAs on start points that you cannot see.
2. **Failure**: leaving the track entirely (it does not count as leaving the track as long as part of the car body is still on the track), rollover, sustained overspeed, timeout and returning an invalid action are all counted as not finished.
3. **Pure tabular Q-learning**: the policy may only do a greedy lookup (`argmax Q[s, :]`) in the frozen Q-table, based on the binned index of the current observation.
   - **Forbidden**: analytic or rule-based controllers that are not Q-tables, and hard-coding corner-by-corner racing lines and braking points by distance, checkpoint number, evaluation seed or track geometry fingerprint;
   - **Forbidden**: modifying the framework code; deriving physical features such as curvature from a single-frame observation for binning or rewards is allowed;
   - `encode_state` and the decision must be **pure functions**: they must not modify the incoming `obs` (it is a read-only array during evaluation).
4. The TAs will review the submitted policy code.

---

## 6. Scoring (100 points in total)

The dry and low-grip scores are **computed separately and then averaged**. If the completion rate on a surface is below 95%, that surface scores 0.

| Item | Points | Description |
| --- | ---: | --- |
| Base completion | 60 | Completion rate on that surface ≥ 95% (the provided basic centerline version reaches it after training) |
| Lap time | 28 | The shorter the lap time, the higher the score; start points that are not finished score 0. Please try to design a policy that runs fast enough |
| Straight-line speed | 6 | Full score when the proportion of straight-line samples where the speed reaches 4.25 m/s (85% of the top speed) or more reaches 70%; scored proportionally below that |
| Corner grip | 6 | Full score when the mean share of effective lateral grip in sharp corners (centerline curvature ≥ 0.25 m⁻¹) reaches 50% of the maximum friction force; scored proportionally below that |

`submission.npz` must contain a 2-D array `q_table` of finite values, with at most 5000 state rows and at most 100 action columns.

---

## 7. Common Commands (run in this directory)

```bash
# Baseline: training (about 20 seconds). If it runs normally, the environment is installed correctly
python baseline/baseline_q_policy.py --output baseline_submission.npz

# Train your policy and save the frozen Q-table (complete the [TODO] in q_policy.py first)
python q_policy.py --output submission.npz --seed 42

# Plot: one figure for dry and one for low-grip, two in total (performance-dry.png, performance-low-grip.png)
python performance_plot.py --checkpoint submission.npz --seed 1000 --output performance.png

# Watch one lap in a MuJoCo window (the top-left corner is the lap timer, which freezes after the finish line)
python visualize_lap.py --checkpoint submission.npz --surface dry --seed 1000
python visualize_lap.py --checkpoint submission.npz --surface low-grip --seed 1000
```

- Each figure contains the track trajectory, the speed curve and the corner grip, compared with the centerline baseline; change `--seed` to check whether the car finishes reliably from different start points.
- To view the baseline, replace `--checkpoint submission.npz` in the two scripts above with `--policy-module baseline.baseline_q_policy --checkpoint baseline_submission.npz`.
- `visualize_lap.py` needs a graphical display (use `mjpython` on macOS); if the car fails midway, the timer area shows the failure reason.

---

## 8. What to Submit

All three items below are required:

1. **Source package (`.zip`)**: the whole `air5058-lab1-racing/` directory, containing all code, the frozen weights `submission.npz`, and `commands.txt` — command lines that can be copied and run as they are, including at least the training command (with the random seed and all parameters), the command that generates the two figures, and the commands that open the MuJoCo window (one for dry and one for low-grip). Do not include unrelated files such as `__pycache__`. The TAs will run the commands in `commands.txt` **exactly as written; command lines that cannot run will receive a corresponding penalty**. Before submitting, please run all of them completely in a freshly unzipped directory.
2. **English report (`report.pdf`)**: the main text must be no fewer than **500 English words**, covering the method used, the Q-table setup (how the number of states is computed, the action set, the reward function, and hyper-parameters such as learning rate / discount factor / exploration rate), the training process and the interpretation of the experimental results (including an analysis of failure cases), and it must include the **two speed figures for dry and low-grip** (they must be generated by this assignment's `performance_plot.py`).
3. **Two demo videos**: one for dry and one for low-grip (`demo_dry.mp4`, `demo_low-grip.mp4`), recorded from the `visualize_lap.py` window at the default 1x speed; the timer must be visible in the frame, and each video must contain one complete lap from the start to crossing the finish line.

**The report, the videos, the source package and the weights must be the same version**: the method, the Q-table setup and the results described in the report must match the submitted code and `submission.npz` exactly. The TAs will later evaluate the performance of the version you submit.
