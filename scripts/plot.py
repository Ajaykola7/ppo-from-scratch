"""The figure in the README, from results/study.json.

    python3 scripts/plot.py        (after run_study.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUE, RED, GREY, GREEN, ORANGE, PURPLE = "#1a73e8", "#d93025", "#5f6368", "#188038", "#f29900", "#9334e6"
CURVES = {"Full method": BLUE, "No clipping": RED, "One-step advantages (trace 0)": ORANGE, "Rewards not scaled": PURPLE,
          "Time limit treated as failure": GREEN}
FLYERS = {"Learned at the nominal mass": (BLUE, "o"), "Learned across masses 0.7 to 1.3": (GREEN, "s"), "Hand-written, no integral term": (RED, "v"),
          "Hand-written, with an integral term": (GREY, "D")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/study.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    if not arguments.results.exists():
        raise SystemExit(f"{arguments.results} is missing: run `python3 run_study.py` first")
    results = json.loads(arguments.results.read_text())
    pendulum, quadrotor = results["pendulum"], results["quadrotor"]
    figure, ((curves, bars), (arrived, distance)) = plt.subplots(2, 2, figsize=(13, 9.2))

    for name, colour in CURVES.items():
        curve = pendulum["variants"][name]["curve"]
        curves.plot(np.array(curve["steps"]) / 1e3, curve["return"], color=colour, lw=2, label=name)
    curves.axhline(pendulum["baselines"]["Hand-written swing-up"], color=GREY, lw=1, ls="--")
    curves.text(495, pendulum["baselines"]["Hand-written swing-up"] + 20, "hand-written swing-up", fontsize=8.5, color=GREY, ha="right")
    curves.set_ylim(top=-40)
    curves.set_xlabel("thousands of steps of experience")
    curves.set_ylabel("return while learning (mean of 5 seeds)")
    curves.set_title("Pendulum: learning with one part changed")
    curves.legend(frameon=False, fontsize=8.5, loc="upper left")

    names = list(pendulum["variants"])
    mean = np.array([pendulum["variants"][n]["return"]["mean"] for n in names])
    low = np.array([pendulum["variants"][n]["return"]["low"] for n in names])
    high = np.array([pendulum["variants"][n]["return"]["high"] for n in names])
    where = np.arange(len(names))[::-1]
    bars.barh(where, mean, xerr=[mean - low, high - mean], color=[BLUE if n == "Full method" else "#a8c7fa" for n in names],
              error_kw={"ecolor": "#3c4043", "capsize": 3})
    for name, value in pendulum["baselines"].items():
        bars.axvline(value, color=GREY, lw=1, ls="--")
        bars.text(value - 15, len(names) - 0.42, name.lower(), fontsize=8, color=GREY, ha="right")
    bars.set_yticks(where)
    bars.set_yticklabels(names, fontsize=8.5)
    bars.set_ylim(-0.6, len(names) - 0.1)
    bars.set_xlabel("return of the finished policy (mean and range of 5 seeds; 0 is perfect)")
    bars.set_title("Pendulum: what each part is worth")

    masses = quadrotor["masses"]
    for name, (colour, mark) in FLYERS.items():
        rows = quadrotor["controllers"][name]
        arrived.plot(masses, [100 * rows[str(m)]["arrived"]["mean"] for m in masses], color=colour, marker=mark, lw=2, label=name)
        arrived.fill_between(masses, [100 * rows[str(m)]["arrived"]["low"] for m in masses], [100 * rows[str(m)]["arrived"]["high"] for m in masses],
                             color=colour, alpha=0.12, lw=0)
        distance.plot(masses, [max(100 * rows[str(m)]["distance"]["mean"], 0.02) for m in masses], color=colour, marker=mark, lw=2, label=name)
    arrived.set_xlabel("true mass, as a multiple of the mass assumed")
    arrived.set_ylabel("flights ending within 10 cm of the target (%)")
    arrived.set_title("Quadrotor: a mass nobody told the controller")
    arrived.set_ylim(-45, 105)
    arrived.set_yticks([0, 20, 40, 60, 80, 100])
    arrived.legend(frameon=False, fontsize=8, loc="lower center", ncol=2)
    distance.axhline(10, color=GREY, lw=1, ls="--")
    distance.set_yscale("log")
    distance.set_xlabel("true mass, as a multiple of the mass assumed")
    distance.set_ylabel("median distance from the target at the end (cm)")
    distance.set_title("Quadrotor: how far off it settles")

    for axis in (curves, bars, arrived, distance):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
