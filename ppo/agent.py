"""Proximal policy optimisation (Schulman et al., 2017), with each of its usual parts behind a switch.

The loop: act in many copies of the task for a while; work out how much better each action turned out than the
critic expected (the advantage, by generalised advantage estimation); then take several passes of gradient steps
that make the better actions more likely, without letting the policy move far from the one that gathered the data.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
import torch.nn as nn


@dataclasses.dataclass
class Settings:
    copies: int = 64                 # copies of the task run side by side
    horizon: int = 128               # steps gathered from each copy before every update
    passes: int = 10                 # passes over each batch of experience
    batches: int = 8                 # mini-batches per pass
    discount: float = 0.99
    trace: float = 0.95              # lambda of generalised advantage estimation; 1 is plain returns minus the critic
    clip: float = 0.2                # how far the probability of an action may move in one update; 0 switches it off
    rate: float = 3e-4
    entropy: float = 0.0
    critic_weight: float = 0.5
    largest_gradient: float = 0.5
    scale_observations: bool = True  # running mean and spread of what the policy sees
    scale_rewards: bool = True       # rewards divided by the running spread of the discounted return
    scale_advantages: bool = True    # advantages standardised within each mini-batch
    bootstrap_time_limits: bool = True   # when the clock runs out, count the critic's estimate of what was still to come
    anneal: bool = True              # learning rate falling linearly to zero


class Running:
    """Mean and variance of everything seen so far."""

    def __init__(self, size):
        self.mean, self.variance, self.count = np.zeros(size), np.ones(size), 1e-4

    def update(self, batch):
        batch = np.asarray(batch, float).reshape(-1, len(self.mean)) if np.ndim(self.mean) else np.asarray(batch, float).reshape(-1)
        mean, variance, count = batch.mean(0), batch.var(0), len(batch)
        total = self.count + count
        shift = mean - self.mean
        self.variance = (self.variance * self.count + variance * count + shift ** 2 * self.count * count / total) / total
        self.mean, self.count = self.mean + shift * count / total, total

    def scale(self, batch):
        return np.clip((batch - self.mean) / np.sqrt(self.variance + 1e-8), -10.0, 10.0)


def layer(inputs, outputs, gain):
    made = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(made.weight, gain)
    nn.init.zeros_(made.bias)
    return made


class Policy(nn.Module):
    """An actor that gives the mean of a Gaussian over actions, with one learned spread per action, and a critic."""

    def __init__(self, observations, actions, width=64):
        super().__init__()
        self.actor = nn.Sequential(layer(observations, width, 2 ** 0.5), nn.Tanh(), layer(width, width, 2 ** 0.5), nn.Tanh(), layer(width, actions, 0.01))
        self.critic = nn.Sequential(layer(observations, width, 2 ** 0.5), nn.Tanh(), layer(width, width, 2 ** 0.5), nn.Tanh(), layer(width, 1, 1.0))
        self.spread = nn.Parameter(torch.zeros(actions))                 # log of the standard deviation

    def distribution(self, seen):
        return torch.distributions.Normal(self.actor(seen), self.spread.exp())

    def value(self, seen):
        return self.critic(seen)[:, 0]


def advantages(rewards, values, last_value, over, discount, trace):
    """Generalised advantage estimation (Schulman et al., 2016) over a rollout of shape (steps, copies).

    `over[t]` says the episode ended after step t, so nothing after it belongs to the same episode. Returns the
    advantages and the returns the critic should predict.
    """
    steps = len(rewards)
    out = np.zeros_like(rewards)
    ahead, carried = last_value, np.zeros_like(last_value)
    for now in reversed(range(steps)):
        alive = 1.0 - over[now]
        surprise = rewards[now] + discount * ahead * alive - values[now]
        carried = surprise + discount * trace * alive * carried
        out[now], ahead = carried, values[now]
    return out, out + values


def train(task, steps, settings=None, seed=0, report=None, every=10):
    """Train a policy on `task` for about `steps` steps of experience.

    Returns the policy, the observation scaler and a history of (steps so far, mean return of the episodes that
    finished since the last entry). `report(policy, scaler)` may add its own numbers to each history entry.
    """
    settings = settings or Settings()
    torch.manual_seed(seed)
    policy = Policy(task.observations, task.actions)
    optimiser = torch.optim.Adam(policy.parameters(), settings.rate, eps=1e-5)
    seen_scale, return_scale = Running(task.observations), Running(())
    updates = max(1, steps // (settings.copies * settings.horizon))
    shape = (settings.horizon, settings.copies)
    seen = task.reset()
    running_return, episode_return, finished, history = np.zeros(settings.copies), np.zeros(settings.copies), [], []

    def scaled(batch):
        return seen_scale.scale(batch) if settings.scale_observations else batch

    for update in range(updates):
        if settings.anneal:
            for group in optimiser.param_groups:
                group["lr"] = settings.rate * (1 - update / updates)
        memory = {"seen": np.zeros(shape + (task.observations,)), "action": np.zeros(shape + (task.actions,)), "chance": np.zeros(shape),
                  "value": np.zeros(shape), "reward": np.zeros(shape), "over": np.zeros(shape)}
        for now in range(settings.horizon):
            if settings.scale_observations:
                seen_scale.update(seen)
            with torch.no_grad():
                tensor = torch.as_tensor(scaled(seen), dtype=torch.float32)
                chosen = policy.distribution(tensor)
                action = chosen.sample()
                memory["chance"][now] = chosen.log_prob(action).sum(1).numpy()
                memory["value"][now] = policy.value(tensor).numpy()
            memory["seen"][now], memory["action"][now] = scaled(seen), action.numpy()
            seen, reward, failed, out_of_time, final = task.step(action.numpy())
            episode_return += reward
            over = failed | out_of_time
            finished.extend(episode_return[over])
            episode_return[over] = 0.0
            if settings.scale_rewards:
                running_return = running_return * settings.discount + reward
                return_scale.update(running_return)
                running_return[over] = 0.0
                reward = reward / np.sqrt(return_scale.variance + 1e-8)
            if settings.bootstrap_time_limits and out_of_time.any():
                with torch.no_grad():
                    still_to_come = policy.value(torch.as_tensor(scaled(final[out_of_time]), dtype=torch.float32)).numpy()
                reward = reward.copy()
                reward[out_of_time] += settings.discount * still_to_come
            memory["reward"][now], memory["over"][now] = reward, over
        with torch.no_grad():
            last_value = policy.value(torch.as_tensor(scaled(seen), dtype=torch.float32)).numpy()
        gain, target = advantages(memory["reward"], memory["value"], last_value, memory["over"], settings.discount, settings.trace)
        flat = {key: torch.as_tensor(value.reshape((-1,) + value.shape[2:]), dtype=torch.float32) for key, value in memory.items()}
        gain, target = torch.as_tensor(gain.reshape(-1), dtype=torch.float32), torch.as_tensor(target.reshape(-1), dtype=torch.float32)
        rows = shape[0] * shape[1]
        for _ in range(settings.passes):
            order = torch.randperm(rows)
            for pick in order.split(rows // settings.batches):
                chosen = policy.distribution(flat["seen"][pick])
                ratio = (chosen.log_prob(flat["action"][pick]).sum(1) - flat["chance"][pick]).exp()
                better = gain[pick]
                if settings.scale_advantages:
                    better = (better - better.mean()) / (better.std() + 1e-8)
                if settings.clip > 0:
                    actor_loss = -torch.min(ratio * better, ratio.clamp(1 - settings.clip, 1 + settings.clip) * better).mean()
                else:
                    actor_loss = -(ratio * better).mean()
                critic_loss = ((policy.value(flat["seen"][pick]) - target[pick]) ** 2).mean()
                loss = actor_loss + settings.critic_weight * critic_loss - settings.entropy * chosen.entropy().sum(1).mean()
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), settings.largest_gradient)
                optimiser.step()
        if (update + 1) % every == 0 or update + 1 == updates:
            row = {"steps": (update + 1) * rows, "return": float(np.mean(finished)) if finished else None}
            if report:
                row.update(report(policy, seen_scale if settings.scale_observations else None))
            history.append(row)
            finished = []
    return policy, (seen_scale if settings.scale_observations else None), history


def controller(policy, scaler=None):
    """The trained policy as a plain function from observations to actions: the mean of the Gaussian, no noise."""

    def act(seen):
        seen = scaler.scale(seen) if scaler is not None else seen
        with torch.no_grad():
            return policy.actor(torch.as_tensor(seen, dtype=torch.float32)).numpy()

    return act


def judge(act, task):
    """Run `act` for one episode in every copy of `task`. Returns each copy's return, whether it failed, and the
    observation its episode ended on."""
    seen = task.reset()
    total, failed, running = np.zeros(task.count), np.zeros(task.count, bool), np.ones(task.count, bool)
    ending = np.zeros((task.count, task.observations))
    for _ in range(task.limit):
        seen, reward, fell, out_of_time, final = task.step(act(seen))
        total += reward * running
        failed |= fell & running
        over = running & (fell | out_of_time)
        ending[over] = final[over]
        running &= ~over
        if not running.any():
            break
    return total, failed, ending
