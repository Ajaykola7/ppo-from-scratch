import dataclasses
import unittest

import numpy as np
import torch

import run_study
from ppo.agent import Policy, Running, Settings, advantages, controller, judge, train
from ppo.baselines import Cascade, swing_up
from ppo.envs import TASKS, Pendulum, Quadrotor


def set_state(task, state):
    task.reset()
    task.state = np.array(state, float)
    return task


class Pendulums(unittest.TestCase):
    def test_what_it_shows(self):
        task = set_state(Pendulum(2), [[0.0, 0.0], [np.pi / 2, 3.0]])
        np.testing.assert_allclose(task.observe(), [[1, 0, 0], [0, 1, 3]], atol=1e-12)

    def test_reward_and_one_step_of_motion(self):
        task = set_state(Pendulum(1), [[np.pi / 2, 1.0]])
        _, reward, failed, out_of_time, _ = task.step([[0.5]])                             # half the torque limit: 1 N m
        self.assertAlmostEqual(reward[0], -((np.pi / 2) ** 2 + 0.1 * 1.0 + 0.001 * 1.0))
        speed = 1.0 + 0.05 * (15.0 * 1.0 + 3.0 * 1.0)
        np.testing.assert_allclose(task.state, [[np.pi / 2 + 0.05 * speed, speed]])
        self.assertFalse(failed[0] or out_of_time[0])

    def test_the_top_is_balanced_and_the_motor_is_too_weak_to_lift(self):
        task = set_state(Pendulum(2), [[0.0, 0.0], [np.pi, 0.0]])
        for _ in range(100):
            task.step([[0.0], [1.0]])                                                      # leave the top alone; push the hanging rod as hard as allowed
        self.assertEqual(task.state[0].tolist(), [0.0, 0.0])
        self.assertGreater(abs((task.state[1, 0] + np.pi) % (2 * np.pi) - np.pi), 1.5)     # it never gets near upright

    def test_actions_are_clipped_and_angles_wrap_in_the_reward(self):
        strong, weak = set_state(Pendulum(1), [[1.0, 0.0]]), set_state(Pendulum(1), [[1.0, 0.0]])
        strong.step([[5.0]])
        weak.step([[1.0]])
        np.testing.assert_allclose(strong.state, weak.state)
        task = set_state(Pendulum(1), [[2 * np.pi + 0.1, 0.0]])                            # one full turn and a little
        self.assertAlmostEqual(task.step([[0.0]])[1][0], -0.01)

    def test_an_episode_is_200_steps_and_then_starts_again(self):
        task = Pendulum(3, seed=1)
        task.reset()
        for step in range(200):
            seen, _, failed, out_of_time, final = task.step(np.zeros((3, 1)))
            self.assertFalse(failed.any())
            self.assertEqual(out_of_time.all(), step == 199)
        self.assertTrue((task.clock == 0).all())
        self.assertFalse(np.allclose(seen, final))                                         # what it ended on, and where it starts next
        np.testing.assert_allclose(seen, task.observe())


class Quadrotors(unittest.TestCase):
    def test_the_nominal_craft_hovers_on_zero_action(self):
        task = set_state(Quadrotor(1), [[0.2, -0.1, 0.0, 0.0, 0.0, 0.0, Quadrotor.nominal]])
        for _ in range(50):
            _, reward, failed, _, _ = task.step([[0.0, 0.0]])
        np.testing.assert_allclose(task.state[0, :6], [0.2, -0.1, 0, 0, 0, 0], atol=1e-12)
        self.assertAlmostEqual(reward[0], 1.0 - np.hypot(0.2, 0.1))
        self.assertFalse(failed[0])

    def test_a_heavier_craft_sinks_and_a_lighter_one_rises(self):
        task = set_state(Quadrotor(2), [[0, 0, 0, 0, 0, 0, 1.3 * Quadrotor.nominal], [0, 0, 0, 0, 0, 0, 0.7 * Quadrotor.nominal]])
        for _ in range(20):
            task.step(np.zeros((2, 2)))
        self.assertLess(task.state[0, 1], -0.1)
        self.assertGreater(task.state[1, 1], 0.1)

    def test_unequal_thrust_tilts_and_tilt_moves_it_sideways(self):
        task = set_state(Quadrotor(1), [[0, 0, 0, 0, 0, 0, Quadrotor.nominal]])
        task.step([[0.2, -0.2]])
        self.assertGreater(task.state[0, 5], 0)                                            # more thrust on the first rotor: positive spin
        self.assertAlmostEqual(task.state[0, 4], 0.0)                                      # total thrust unchanged: no climb
        task = set_state(Quadrotor(1), [[0, 0, 0.3, 0, 0, 0, Quadrotor.nominal]])
        task.step([[0.0, 0.0]])
        self.assertLess(task.state[0, 3], 0)                                               # tilted: pushed along -x
        self.assertLess(task.state[0, 4], 0)                                               # and no longer holding its height

    def test_thrust_limits(self):
        np.testing.assert_allclose(Quadrotor(1).thrusts(np.array([[-1.0, 1.0]])), [[0.0, 0.5 * 0.5 * 9.81 * 2]])
        self.assertEqual(Quadrotor(1).thrusts(np.array([[9.0, 9.0]])).max(), Quadrotor.most)

    def test_flying_away_or_tipping_over_ends_the_episode(self):
        task = set_state(Quadrotor(3), [[2.99, 0, 0, 5, 0, 0, 0.5], [0, 0, 1.39, 0, 0, 5, 0.5], [0, 0, 0, 0, 0, 0, 0.5]])
        _, _, failed, out_of_time, final = task.step(np.zeros((3, 2)))
        np.testing.assert_array_equal(failed, [True, True, False])
        self.assertFalse(out_of_time.any())
        self.assertGreater(final[0, 0], 3.0)                                               # the observation it failed on is kept
        self.assertTrue((np.abs(task.state[:2, 0]) <= 1).all())                            # and both are started afresh
        self.assertEqual(task.clock.tolist(), [0, 0, 1])

    def test_masses_are_drawn_from_the_range_given(self):
        task = Quadrotor(400, seed=0, mass=(0.7, 1.3))
        task.reset()
        ratio = task.state[:, 6] / Quadrotor.nominal
        self.assertTrue(0.7 <= ratio.min() < 0.75 and 1.25 < ratio.max() <= 1.3)
        self.assertEqual(task.observe().shape, (400, 7))                                   # the mass is not among what it sees


class Learning(unittest.TestCase):
    def test_running_statistics(self):
        rng = np.random.default_rng(0)
        data = rng.normal(3.0, 2.0, (1000, 4))
        running = Running(4)
        for part in np.split(data, [10, 300, 301]):
            running.update(part)
        np.testing.assert_allclose(running.mean, data.mean(0), atol=1e-6)
        np.testing.assert_allclose(running.variance, data.var(0), rtol=1e-5)
        self.assertLessEqual(np.abs(running.scale(data * 100)).max(), 10.0)
        single = Running(())
        single.update(data[:, 0])
        self.assertAlmostEqual(float(single.variance), data[:, 0].var(), places=5)

    def test_advantages_against_the_definition(self):
        rng = np.random.default_rng(1)
        steps, discount, trace = 12, 0.9, 0.8
        rewards, values, last = rng.normal(size=(steps, 1)), rng.normal(size=(steps, 1)), rng.normal(size=1)
        got, target = advantages(rewards, values, last, np.zeros((steps, 1)), discount, trace)
        ahead = np.append(values[:, 0], last)
        surprise = rewards[:, 0] + discount * ahead[1:] - ahead[:-1]
        for now in range(steps):                                                           # the sum the estimator is defined as
            wanted = sum((discount * trace) ** k * surprise[now + k] for k in range(steps - now))
            self.assertAlmostEqual(got[now, 0], wanted)
        np.testing.assert_allclose(target, got + values)

    def test_trace_of_one_is_the_discounted_return_and_of_zero_is_one_step(self):
        rewards, values, last = np.ones((5, 1)), np.full((5, 1), 0.3), np.array([2.0])
        got, target = advantages(rewards, values, last, np.zeros((5, 1)), 0.5, 1.0)
        np.testing.assert_allclose(target[:, 0], [sum(0.5 ** k for k in range(5 - t)) + 0.5 ** (5 - t) * 2.0 for t in range(5)])
        got, _ = advantages(rewards, values, last, np.zeros((5, 1)), 0.5, 0.0)
        np.testing.assert_allclose(got[:, 0], [1 + 0.5 * 0.3 - 0.3] * 4 + [1 + 0.5 * 2.0 - 0.3])

    def test_nothing_is_carried_across_the_end_of_an_episode(self):
        rewards, values, last = np.ones((6, 1)), np.zeros((6, 1)), np.array([100.0])
        over = np.zeros((6, 1))
        over[2] = 1                                                                        # the episode ends after the third step
        got, _ = advantages(rewards, values, last, over, 1.0, 1.0)
        np.testing.assert_allclose(got[:, 0], [3, 2, 1, 103, 102, 101])

    def test_policy_shapes_and_a_quiet_start(self):
        torch.manual_seed(0)
        policy = Policy(7, 2)
        seen = torch.randn(5, 7)
        chosen = policy.distribution(seen)
        self.assertEqual((chosen.mean.shape, policy.value(seen).shape), ((5, 2), (5,)))
        self.assertLess(chosen.mean.abs().max().item(), 0.1)                               # the last layer starts small
        torch.testing.assert_close(chosen.stddev, torch.ones(5, 2))

    def test_the_policy_as_a_controller_has_no_noise(self):
        torch.manual_seed(0)
        act = controller(Policy(3, 1))
        seen = np.random.default_rng(0).normal(size=(4, 3))
        np.testing.assert_array_equal(act(seen), act(seen))

    def test_learns_to_hover(self):
        """300,000 steps on the quadrotor take the return from below zero to well above 150 of a possible 300.
        (It ends near 265 where the limit is 150, on each of six seeds tried.)"""
        torch.set_num_threads(1)
        policy, scaler, history = train(Quadrotor(64, seed=0), 300_000, Settings(), seed=0)
        total, failed, _ = judge(controller(policy, scaler), Quadrotor(200, seed=5))
        untrained = judge(controller(Policy(7, 2)), Quadrotor(200, seed=5))[0]
        self.assertGreater(total.mean(), 150.0)
        self.assertLess(untrained.mean(), 80.0)
        self.assertEqual(history[-1]["steps"], 36 * 64 * 128)

    def test_judging_counts_each_copy_once(self):
        total, failed, ending = judge(lambda seen: np.zeros((len(seen), 1)), Pendulum(5, seed=2))
        self.assertEqual((total.shape, ending.shape), ((5,), (5, 3)))
        self.assertTrue((total < 0).all() and not failed.any())
        total, failed, _ = judge(lambda seen: np.tile([1.0, -1.0], (len(seen), 1)), Quadrotor(5, seed=2))     # spin until it tips over
        self.assertTrue(failed.all())
        self.assertTrue((total < 60).all())                                                # cut short, so far below the 300 of a full episode


class Baselines(unittest.TestCase):
    def test_swing_up_ends_upright_from_hanging(self):
        task = set_state(Pendulum(1), [[np.pi, 0.01]])
        seen = task.observe()
        for _ in range(199):
            seen = task.step(swing_up(seen))[0]
        self.assertLess(abs((task.state[0, 0] + np.pi) % (2 * np.pi) - np.pi), 0.05)
        self.assertLess(abs(task.state[0, 1]), 0.1)

    def test_the_integral_term_is_what_carries_a_wrong_mass(self):
        for integral, arrives in ((0.0, False), (8.0, True)):
            total, failed, ending = judge(Cascade(100, integral), Quadrotor(100, seed=3, mass=(1.3, 1.3)))
            distance = np.hypot(ending[:, 0], ending[:, 1])
            self.assertFalse(failed.any())
            self.assertEqual(bool((distance < 0.1).all()), arrives)
        plain = judge(Cascade(100), Quadrotor(100, seed=3))
        self.assertTrue((np.hypot(plain[2][:, 0], plain[2][:, 1]) < 0.02).all())           # at the mass it assumes it needs no help


class Study(unittest.TestCase):
    def test_every_variant_changes_a_real_setting(self):
        names = {field.name for field in dataclasses.fields(Settings)}
        for name, changes in run_study.VARIANTS.items():
            self.assertTrue(set(changes) <= names, name)
            self.assertNotEqual(dataclasses.replace(Settings(), **changes), Settings() if changes else None)
        self.assertEqual(run_study.VARIANTS["Full method"], {})
        self.assertEqual(set(TASKS), {"pendulum", "quadrotor"})

    def test_summaries(self):
        self.assertEqual(run_study.spread([1.0, 2.0, 6.0]), {"mean": 3.0, "low": 1.0, "high": 6.0})
        history = [(100, None), (200, -900.0), (300, -250.0), (400, -100.0)]
        self.assertEqual(run_study.first_reaching(history, -300.0), 300)
        self.assertIsNone(run_study.first_reaching(history, -50.0))

    def test_hover_scores(self):
        row = run_study.hover(Cascade(50, 8.0), 1.15, count=50)
        self.assertEqual((row["arrived"], row["failed"]), (1.0, 0.0))
        self.assertLess(row["distance"], 0.02)


if __name__ == "__main__":
    unittest.main()
