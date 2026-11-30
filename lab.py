"""Interface to the MuJoCo racing environment: surfaces, the common action executor and the baseline."""

import math

import numpy as np

from racing import RaceEnv
from racing.vehicle import MAX_STEER, WHEELBASE
from telemetry import Telemetry


# Tire-road friction coefficient of each surface
SURFACES = {"dry": .65, "low-grip": .55}
# Constant target speed (m/s) of the fixed centerline baseline
BASELINE_SPEED = 3.20


class InvalidAction(ValueError):
    """The policy returned an out-of-range or malformed action."""


class Lab:
    """Actions are (lateral offset in m, target speed in m/s).

    record=True attaches the plot-only telemetry recorder (used by performance_plot.py).
    visual=True builds the model with the track and car visuals (used by visualize_lap.py);
    the visual geometry has no mass and no contacts, so the dynamics are unchanged.
    """

    def __init__(self, surface="dry", reward_fn=None, record=False, visual=False):
        kwargs = {} if reward_fn is None else {"reward_fn": reward_fn}
        self._env = RaceEnv(diagnostics=True, render_mode="rgb_array" if visual else None, **kwargs)
        # Apply the friction of the chosen surface to every tire-road contact
        self._env.model.pair_friction[:, :2] = SURFACES[surface]
        self._telemetry = Telemetry(self._env, SURFACES[surface]) if record else None
        if self._telemetry is not None:
            self._env.step_observer = self._telemetry.record
        self.half_width = self._env.track.half_width
        self.max_speed = self._env.max_speed
        self.control_dt = self._env.control_dt

    def reset(self, seed=None):
        obs, info = self._env.reset(seed=seed)
        if self._telemetry is not None:
            self._telemetry.reset()
        return obs, info

    def step(self, action):
        # Check the action format and ranges
        try:
            offset, speed = map(float, action)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidAction("Expected two numeric action fields") from exc
        if not math.isfinite(offset) or not -self.half_width <= offset <= self.half_width:
            raise InvalidAction("Offset must be finite and within the road half-width")
        if not math.isfinite(speed) or not 0. <= speed <= self.max_speed:
            raise InvalidAction("Speed must be finite and within [0, 5] m/s")
        env = self._env
        before = env.data.qpos[:2].copy()
        # Same geometric preview executor for every policy and for the baseline.
        speed_now = math.hypot(*env.data.qvel[:2])
        point, index = env.track.sample(env.arc + .95 + .18 * speed_now)
        tx, ty = env.track.tangents[index]
        delta = point + offset * np.array([-ty, tx]) - before
        yaw = env._yaw()
        across = delta @ np.array([-math.sin(yaw), math.cos(yaw)])
        steer = math.atan2(2. * WHEELBASE * across, delta @ delta)
        command = (float(np.clip(steer / MAX_STEER, -1., 1.)), 2. * speed / self.max_speed - 1.)
        # Pass the normalized (steering, speed) command to the environment
        return env.step(command)

    @property
    def model(self):
        return self._env.model

    @property
    def data(self):
        return self._env.data

    def performance(self):
        """Recorded plot data of the current lap, or None when record=False."""
        return self._telemetry.profile(self.max_speed) if self._telemetry is not None else None

    def close(self):
        self._env.close()


def baseline(_observation):
    """Fixed centerline baseline: zero lateral offset at a constant speed."""
    return 0., BASELINE_SPEED
