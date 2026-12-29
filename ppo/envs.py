"""Two control tasks, each simulated for many copies at once in NumPy.

Both follow the same small interface: `reset()` gives observations; `step(actions)` gives the next observations,
the rewards, which copies *failed* (terminated), which ran out of time (truncated), and the observations those
copies ended on. A copy that ends is started again at once, so `step` always returns something to act on. Telling
failure from running out of time matters to the learner: after a failure there is no future, and when the clock
runs out there is one, it just is not simulated.
"""

from __future__ import annotations

import numpy as np


class Task:
    """Shared bookkeeping: the clock of every copy, and starting copies again."""

    observations = actions = limit = 0

    def __init__(self, count, seed=0):
        self.count, self.rng = count, np.random.default_rng(seed)
        self.clock = np.zeros(count, int)
        self.state = np.zeros((count, 0))

    def reset(self):
        self.clock[:] = 0
        self.state = self.fresh(self.count)
        return self.observe()

    def step(self, action):
        action = np.clip(np.asarray(action, float).reshape(self.count, self.actions), -1.0, 1.0)
        reward, failed = self.advance(action)
        self.clock += 1
        out_of_time = (self.clock >= self.limit) & ~failed
        final = self.observe()
        over = failed | out_of_time
        if over.any():
            self.state[over] = self.fresh(int(over.sum()), over)
            self.clock[over] = 0
        return self.observe(), reward, failed, out_of_time, final


class Pendulum(Task):
    """A rod on a motor too weak to lift it directly: it has to be swung up, and then held up.

    State: angle from upright and angular velocity. Action: torque, as a share of the 2 N m limit. Reward: minus
    (angle^2 + 0.1 speed^2 + 0.001 torque^2). An episode is 200 steps of 0.05 s and never fails. The same task as
    Gymnasium's Pendulum-v1.
    """

    observations, actions, limit = 3, 1, 200
    torque, dt, gravity = 2.0, 0.05, 10.0

    def fresh(self, count, which=None):
        return np.column_stack([self.rng.uniform(-np.pi, np.pi, count), self.rng.uniform(-1, 1, count)])

    def observe(self):
        return np.column_stack([np.cos(self.state[:, 0]), np.sin(self.state[:, 0]), self.state[:, 1]])

    def advance(self, action):
        angle, speed = self.state[:, 0], self.state[:, 1]
        torque = self.torque * action[:, 0]
        wrapped = (angle + np.pi) % (2 * np.pi) - np.pi
        reward = -(wrapped ** 2 + 0.1 * speed ** 2 + 0.001 * torque ** 2)
        speed = np.clip(speed + self.dt * (1.5 * self.gravity * np.sin(angle) + 3.0 * torque), -8.0, 8.0)
        self.state = np.column_stack([angle + self.dt * speed, speed])
        return reward, np.zeros(self.count, bool)


class Quadrotor(Task):
    """A quadrotor seen from the side: two rotors, and it must fly to a point and hover there.

    State: position (x, z), tilt, their velocities, and the craft's mass (which the controller is not told).
    Action: each rotor's thrust, as a change from the thrust that hovers the *nominal* mass. Reward each step:
    1 - distance - 0.1 |tilt| - 0.05 speed, so hovering at the target earns 1 a step. An episode is 300 steps of
    0.02 s; flying 3 m away or tilting past 80 degrees is a failure and ends it.

    `mass` gives the range the true mass is drawn from at the start of every episode, as multiples of the nominal.
    """

    observations, actions, limit = 7, 2, 300
    nominal, arm, inertia, gravity, dt, most = 0.5, 0.15, 0.004, 9.81, 0.02, 5.5

    def __init__(self, count, seed=0, mass=(1.0, 1.0)):
        self.mass = mass
        super().__init__(count, seed)

    def fresh(self, count, which=None):
        place = self.rng.uniform(-1, 1, (count, 2))
        tilt = self.rng.uniform(-0.3, 0.3, (count, 1))
        moving = self.rng.uniform(-0.5, 0.5, (count, 3))
        mass = self.nominal * self.rng.uniform(self.mass[0], self.mass[1], (count, 1))
        return np.hstack([place, tilt, moving, mass])

    def observe(self):
        s = self.state
        return np.column_stack([s[:, 0], s[:, 1], np.sin(s[:, 2]), np.cos(s[:, 2]), s[:, 3], s[:, 4], s[:, 5]])

    def thrusts(self, action):
        return np.clip(0.5 * self.nominal * self.gravity * (1.0 + action), 0.0, self.most)

    def advance(self, action):
        s = self.state
        thrust = self.thrusts(action)
        total, twist = thrust.sum(1), (thrust[:, 0] - thrust[:, 1]) * self.arm
        mass = s[:, 6]
        ax, az = -total * np.sin(s[:, 2]) / mass, total * np.cos(s[:, 2]) / mass - self.gravity
        spin = twist / (self.inertia * mass / self.nominal)
        velocity = s[:, 3:6] + self.dt * np.column_stack([ax, az, spin])
        place = s[:, 0:3] + self.dt * velocity
        self.state = np.hstack([place, velocity, mass[:, None]])
        distance = np.hypot(place[:, 0], place[:, 1])
        reward = 1.0 - distance - 0.1 * np.abs(place[:, 2]) - 0.05 * np.hypot(velocity[:, 0], velocity[:, 1])
        failed = (np.abs(place[:, 0]) > 3) | (np.abs(place[:, 1]) > 3) | (np.abs(place[:, 2]) > 1.4)
        return reward, failed

    def distance(self):
        return np.hypot(self.state[:, 0], self.state[:, 1])


TASKS = {"pendulum": Pendulum, "quadrotor": Quadrotor}
