"""Hand-written controllers for the two tasks, to say what the learned ones are worth.

Each is a function from the task's observations to its actions, like a trained policy.
"""

from __future__ import annotations

import numpy as np

from .envs import Pendulum, Quadrotor


def swing_up(seen, pump=1.0, stiffness=10.0, damping=2.0, catch=0.5):
    """Pendulum: add energy in step with the swing until the rod has enough to reach the top, then hold it there
    with a spring and a damper (Astrom and Furuta, 2000)."""
    cosine, sine, speed = seen[:, 0], seen[:, 1], seen[:, 2]
    angle = np.arctan2(sine, cosine)
    energy = 0.5 * speed ** 2 + 1.5 * Pendulum.gravity * (cosine - 1.0)          # zero at rest at the top
    pumping = -pump * energy * np.sign(np.where(speed == 0, 1.0, speed))
    holding = -(stiffness * angle + damping * speed)
    near_top = (np.abs(angle) < catch) & (np.abs(energy) < 3.0)
    return np.clip(np.where(near_top, holding, pumping) / Pendulum.torque, -1.0, 1.0)[:, None]


class Cascade:
    """Quadrotor: an outer loop turns the position error into a tilt and a total thrust, an inner loop turns the
    tilt error into a difference between the rotors. It assumes the nominal mass. With `integral` the height loop
    also sums its error, which is what removes the sag of a craft heavier than assumed."""

    def __init__(self, count, integral=0.0):
        self.integral, self.summed = integral, np.zeros(count)

    def __call__(self, seen):
        x, z, tilt, vx, vz, spin = seen[:, 0], seen[:, 1], np.arctan2(seen[:, 2], seen[:, 3]), seen[:, 4], seen[:, 5], seen[:, 6]
        self.summed = np.clip(self.summed - z * Quadrotor.dt, -2.0, 2.0)
        wanted_tilt = np.clip((4.0 * x + 3.0 * vx) / Quadrotor.gravity, -0.5, 0.5)
        lift = Quadrotor.nominal * (Quadrotor.gravity - 12.0 * z - 6.0 * vz + self.integral * self.summed) / np.maximum(np.cos(tilt), 0.3)
        twist = Quadrotor.inertia * (120.0 * (wanted_tilt - tilt) - 20.0 * spin)
        thrust = np.column_stack([lift / 2 + twist / (2 * Quadrotor.arm), lift / 2 - twist / (2 * Quadrotor.arm)])
        return np.clip(thrust / (0.5 * Quadrotor.nominal * Quadrotor.gravity) - 1.0, -1.0, 1.0)
