"""Every experiment in the README. About 5 minutes on a laptop, on the CPU, six runs at a time.

    python3 run_study.py               # writes results/study.json
    python3 run_study.py --quick       # two seeds and shorter runs, under a minute

Pendulum: proximal policy optimisation with each of its parts switched off in turn, five seeds each, against a
hand-written swing-up controller. Quadrotor: a policy trained at one mass and one trained across a range of masses,
tested on craft lighter and heavier than either was told about, against two hand-written controllers.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing
import pathlib
import time

import numpy as np
import torch

from ppo.agent import Settings, controller, judge, train
from ppo.baselines import Cascade, swing_up
from ppo.envs import Pendulum, Quadrotor

ROOT = pathlib.Path(__file__).resolve().parent
VARIANTS = {                                     # what is changed from the full method
    "Full method": {},
    "No clipping": {"clip": 0.0},
    "One pass over each batch": {"passes": 1},
    "Plain returns for advantages (trace 1)": {"trace": 1.0},
    "One-step advantages (trace 0)": {"trace": 0.0},
    "Advantages not scaled": {"scale_advantages": False},
    "Observations not scaled": {"scale_observations": False},
    "Rewards not scaled": {"scale_rewards": False},
    "Time limit treated as failure": {"bootstrap_time_limits": False},
}
MASSES = (0.6, 0.7, 0.85, 1.0, 1.15, 1.3, 1.4)
TRAINED_ON = {"Learned at the nominal mass": (1.0, 1.0), "Learned across masses 0.7 to 1.3": (0.7, 1.3)}


def pendulum_run(job):
    name, seed, steps = job
    torch.set_num_threads(1)
    settings = dataclasses.replace(Settings(), **VARIANTS[name])
    policy, scaler, history = train(Pendulum(settings.copies, seed), steps, settings, seed)
    total, _, _ = judge(controller(policy, scaler), Pendulum(500, seed=10_000))
    return name, seed, float(total.mean()), [(row["steps"], row["return"]) for row in history]


def hover(act, mass, count=500):
    """How a controller does on craft of one mass: the share that end within 10 cm of the target without failing,
    the median distance at the end, and the mean return."""
    total, failed, ending = judge(act, Quadrotor(count, seed=20_000, mass=(mass, mass)))
    distance = np.hypot(ending[:, 0], ending[:, 1])
    return {"arrived": float(((distance < 0.1) & ~failed).mean()), "failed": float(failed.mean()), "distance": float(np.median(distance)), "return": float(total.mean())}


def quadrotor_run(job):
    name, seed, steps = job
    torch.set_num_threads(1)
    settings = Settings()
    policy, scaler, history = train(Quadrotor(settings.copies, seed, TRAINED_ON[name]), steps, settings, seed)
    act = controller(policy, scaler)
    return name, seed, {str(mass): hover(act, mass) for mass in MASSES}, [(row["steps"], row["return"]) for row in history]


def spread(values):
    return {"mean": float(np.mean(values)), "low": float(np.min(values)), "high": float(np.max(values))}


def first_reaching(history, level):
    """The number of steps after which the training return first reached `level`, or None."""
    for steps, value in history:
        if value is not None and value >= level:
            return steps
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="two seeds and shorter runs")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "results/study.json")
    arguments = parser.parse_args()
    seeds = [0, 1] if arguments.quick else [0, 1, 2, 3, 4]
    pendulum_steps, quadrotor_steps = (300_000, 300_000) if arguments.quick else (500_000, 1_000_000)
    begin = time.time()
    with multiprocessing.get_context("spawn").Pool(arguments.workers) as pool:
        swung = pool.map(pendulum_run, [(name, seed, pendulum_steps) for name in VARIANTS for seed in seeds])
        flown = pool.map(quadrotor_run, [(name, seed, quadrotor_steps) for name in TRAINED_ON for seed in seeds])

    pendulum = {"steps": pendulum_steps, "seeds": len(seeds), "variants": {}}
    for name in VARIANTS:
        mine = [row for row in swung if row[0] == name]
        reached = [first_reaching(row[3], -300.0) for row in mine]
        pendulum["variants"][name] = {"return": spread([row[2] for row in mine]), "each_seed": [row[2] for row in mine],
                                      "seeds_reaching_minus_300": sum(r is not None for r in reached),
                                      "steps_to_minus_300": float(np.mean([r for r in reached if r is not None])) if any(reached) else None,
                                      "curve": {"steps": [s for s, _ in mine[0][3]],
                                                "return": [float(np.mean([row[3][i][1] for row in mine if row[3][i][1] is not None])) for i in range(len(mine[0][3]))]}}
        row = pendulum["variants"][name]["return"]
        print(f"pendulum, {name}: {row['mean']:.0f} ({row['low']:.0f} to {row['high']:.0f})", flush=True)
    untrained = np.random.default_rng(0)
    pendulum["baselines"] = {"Random torques": float(judge(lambda seen: untrained.uniform(-1, 1, (len(seen), 1)), Pendulum(500, seed=10_000))[0].mean()),
                             "Hand-written swing-up": float(judge(swing_up, Pendulum(500, seed=10_000))[0].mean())}
    print("pendulum baselines:", pendulum["baselines"], flush=True)

    quadrotor = {"steps": quadrotor_steps, "seeds": len(seeds), "masses": list(MASSES), "controllers": {}}
    for name in TRAINED_ON:
        mine = [row for row in flown if row[0] == name]
        quadrotor["controllers"][name] = {str(mass): {key: spread([row[2][str(mass)][key] for row in mine]) for key in ("arrived", "failed", "distance", "return")} for mass in MASSES}
    for name, integral in (("Hand-written, no integral term", 0.0), ("Hand-written, with an integral term", 8.0)):
        quadrotor["controllers"][name] = {str(mass): {key: spread([value]) for key, value in hover(Cascade(500, integral), mass).items()} for mass in MASSES}
    for name, rows in quadrotor["controllers"].items():
        print(f"quadrotor, {name}: arrived " + ", ".join(f"x{mass}: {100 * rows[str(mass)]['arrived']['mean']:.0f}%" for mass in MASSES), flush=True)

    results = {"pendulum": pendulum, "quadrotor": quadrotor, "minutes": (time.time() - begin) / 60}
    arguments.out.parent.mkdir(exist_ok=True)
    arguments.out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"done in {results['minutes']:.1f} minutes")


if __name__ == "__main__":
    main()
