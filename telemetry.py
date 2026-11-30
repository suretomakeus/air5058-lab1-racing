"""Plot-only telemetry: records the data behind the performance plots.

This module only *records* trajectory, speed and tire-force data for `performance_plot.py`.
It contains no scoring, no pass/fail gate and no comparison against any threshold.
"""

import math

import mujoco
import numpy as np


GRID_STEP = .10                 # m between recorded arc samples
CURVATURE_MIN = .25             # 1/m, centerline curvature that marks a bend sample
STRAIGHT_MAX = .05              # 1/m, centerline curvature that marks a straight sample
SLIP_FULL = math.radians(12)    # slip angle up to which the grip sample keeps full weight
SLIP_ZERO = math.radians(24)    # slip angle at which the grip sample is fully discounted


class Telemetry:
    def __init__(self, env, friction):
        track = env.track
        count = math.ceil(track.length / GRID_STEP)
        arcs = (np.arange(count) + .5) * track.length / count
        _, before = track.sample(arcs - .55)
        _, after = track.sample(arcs + .55)
        a, b = track.tangents[before], track.tangents[after]
        turn = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1))
        curvature = np.abs(turn) / 1.10
        self.bend = curvature >= CURVATURE_MIN
        self.straight = curvature <= STRAIGHT_MAX
        self.grid = arcs
        self.arcs = arcs[self.bend]
        if len(self.arcs) == 0:
            raise ValueError("No bend samples for this layout")
        _, at = track.sample(self.arcs)
        forward = track.tangents[at]
        self.road_forward = forward
        self.inward = np.sign(turn[self.bend, None]) * np.column_stack((-forward[:, 1], forward[:, 0]))
        self.track_center = track.points
        normals = np.column_stack((-track.tangents[:, 1], track.tangents[:, 0]))
        self.track_left = track.points + track.half_width * normals
        self.track_right = track.points - track.half_width * normals
        gravity = float(np.linalg.norm(env.model.opt.gravity))
        self.capacity_floor = .75 * friction * mujoco.mj_getTotalmass(env.model) * gravity
        self.force = np.zeros(6)
        self.reset()

    def reset(self):
        self.next_sample = 0
        self.speed_index = 0
        self.speed = [None] * len(self.grid)
        self.target = [None] * len(self.grid)
        self.xy = []
        self.effective = [None] * len(self.arcs)
        self.raw = [None] * len(self.arcs)

    def profile(self, max_speed):
        return {
            "max_speed_mps": max_speed,
            "arc_m": self.grid.tolist(),
            "straight": self.straight.tolist(),
            "bend": self.bend.tolist(),
            "speed_mps": self.speed,
            "target_mps": self.target,
            "trajectory_xy": self.xy,
            "track_center_xy": self.track_center.tolist(),
            "track_left_xy": self.track_left.tolist(),
            "track_right_xy": self.track_right.tolist(),
            "bend_arc_m": self.arcs.tolist(),
            "effective_grip": self.effective,
            "inward_grip_before_slip_discount": self.raw,
        }

    def record(self, env):
        """Step observer: called after every physics step that stays on the road."""
        self.xy.append([float(env.data.qpos[0]), float(env.data.qpos[1])])
        end = int(np.searchsorted(self.grid, env.arc, side="right"))
        if end > self.speed_index:
            speed = math.hypot(*env.data.qvel[:2])
            target = float(env.vehicle.speed_target)
            self.speed[self.speed_index:end] = [speed] * (end - self.speed_index)
            self.target[self.speed_index:end] = [target] * (end - self.speed_index)
            self.speed_index = end
        # Each bend sample is recorded once, when the car's arc position first passes it.
        stop = int(np.searchsorted(self.arcs, env.arc, side="right"))
        if stop <= self.next_sample:
            return
        indices = slice(self.next_sample, stop)
        inward = self.inward[indices]
        self.next_sample = stop
        vx, vy = env.data.qvel[:2]
        yaw = env._yaw()
        c, s = math.cos(yaw), math.sin(yaw)
        forward, lateral = vx * c + vy * s, -vx * s + vy * c
        slip = abs(math.atan2(lateral, forward))
        quality = (max(0., min(1., (SLIP_ZERO - slip) / (SLIP_ZERO - SLIP_FULL)))
                   if forward > 0. else 0.)
        lateral_force = np.zeros(2)
        capacity = 0.
        floor, tires = env.vehicle.floor, env.vehicle.tire_body
        for index, contact in enumerate(env.data.contact):
            if contact.efc_address < 0:
                continue
            if contact.geom1 == floor and contact.geom2 in tires:
                direction = 1.
            elif contact.geom2 == floor and contact.geom1 in tires:
                direction = -1.
            else:
                continue
            mujoco.mj_contactForce(env.model, env.data, index, self.force)
            normal = self.force[0]
            if normal <= .10:
                continue
            axes = contact.frame.reshape(3, 3)
            lateral_force += direction * (self.force[1:3] @ axes[1:, :2])
            capacity += normal * contact.friction[0]
        forward_progress = self.road_forward[indices] @ np.array([vx, vy]) > 0.
        useful = (inward @ lateral_force) * forward_progress
        raw = np.clip(useful / max(self.capacity_floor, capacity), 0., 1.)
        self.effective[indices] = (quality * raw).tolist()
        self.raw[indices] = raw.tolist()
