"""Summarize the nested low-temperature sample-budget experiment.

The four budgets use prefixes of the same per-component evaluation pool within
each group and repeat.  This script therefore treats them as paired budget
levels, while the three stored pools quantify only evaluation-pool variation.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("amis_relerr", "resampled_relerr", "uniform_relerr")


def read_csv(path):
    rows = np.genfromtxt(path, delimiter=",", names=True)
    return np.atleast_1d(rows)


def metrics(rows, name):
    values = np.asarray(rows[name], dtype=float)
    return {
        "max": float(values.max()),
        "median": float(np.median(values)),
        "rms": float(np.sqrt(np.mean(values * values))),
    }


def summarize(root="runs/budget_v1"):
    root = Path(root)
    status = json.loads((root / "status.json").read_text())
    if status.get("state") != "complete":
        raise RuntimeError("budget experiment is not complete")
    plan = json.loads((root / "plan.json").read_text())
    groups = plan["groups"]
    budgets = [int(x) for x in plan["budgets"]]
    repeats = int(plan["replicates"])
    report = {
        "plan": plan,
        "wall_seconds": status["finished_unix"] - status["started_unix"],
        "scope": (
            "cold N=20, alpha=0.05, M=1, one fixed WPE instance, fixed "
            "width-128 checkpoints; largest evaluated total budget is %d" % max(budgets)
        ),
        "groups": {},
    }
    out = root / "report"
    out.mkdir(exist_ok=True)
    colors = {"seeds3": "#2166ac", "seeds6": "#b2182b"}
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.22})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    for group, seeds in groups.items():
        group_report = {"seed_count": len(seeds), "budgets": {}}
        color = colors.get(group, None)
        for budget in budgets:
            arrays = [read_csv(root / group / f"replicate{r}" / f"budget{budget}" / "results.csv") for r in range(repeats)]
            beta = np.asarray(arrays[0]["beta"], dtype=float)
            group_report["budgets"][str(budget)] = {
                method: {
                    "per_repeat_max": [metrics(a, method)["max"] for a in arrays],
                    "per_repeat_median": [metrics(a, method)["median"] for a in arrays],
                    "pooled": metrics(np.concatenate(arrays), method),
                }
                for method in METHODS
            }
            amis = np.stack([np.asarray(a["amis_relerr"], dtype=float) for a in arrays])
            se = np.stack([np.asarray(a["amis_F_se_conditional"], dtype=float) for a in arrays])
            group_report["budgets"][str(budget)]["amis_conditional_se"] = {
                "max": float(se.max()), "median": float(np.median(se))
            }
            table = np.column_stack([beta, amis.T, se.T])
            np.savetxt(
                out / f"{group}_budget{budget}.csv", table, delimiter=",",
                header="beta,amis_rep0,amis_rep1,amis_rep2,se_rep0,se_rep1,se_rep2", comments="",
            )
        report["groups"][group] = group_report

        x = np.asarray(budgets, dtype=float)
        y = np.asarray([
            np.median(group_report["budgets"][str(b)]["amis_relerr"]["per_repeat_max"])
            for b in budgets
        ])
        ymin = np.asarray([
            min(group_report["budgets"][str(b)]["amis_relerr"]["per_repeat_max"])
            for b in budgets
        ])
        ymax = np.asarray([
            max(group_report["budgets"][str(b)]["amis_relerr"]["per_repeat_max"])
            for b in budgets
        ])
        axes[0].plot(x, y, "-o", color=color, label=f"{len(seeds)} seeds")
        axes[0].fill_between(x, ymin, ymax, color=color, alpha=0.14)

        final_arrays = [read_csv(root / group / f"replicate{r}" / f"budget{max(budgets)}" / "results.csv") for r in range(repeats)]
        err = np.stack([np.asarray(a["amis_relerr"], dtype=float) for a in final_arrays])
        axes[1].plot(beta, np.median(err, axis=0), color=color, label=f"{len(seeds)} seeds")
        axes[1].fill_between(beta, err.min(axis=0), err.max(axis=0), color=color, alpha=0.14)

    # The comparison table is intentionally paired by the same declared total budget.
    paired = {}
    for budget in budgets:
        entry = {}
        for group in groups:
            per_repeat = report["groups"][group]["budgets"][str(budget)]["amis_relerr"]["per_repeat_max"]
            entry[group] = {
                "median_repeat_max": float(np.median(per_repeat)),
                "range_repeat_max": [float(min(per_repeat)), float(max(per_repeat))],
            }
        paired[str(budget)] = entry
    report["matched_budget_seed_comparison"] = paired
    report["best_observed_within_declared_budget"] = min(
        (
            {"group": group, "budget": budget, "repeat": repeat, "max_relerr": value}
            for group in groups for budget in budgets
            for repeat, value in enumerate(report["groups"][group]["budgets"][str(budget)]["amis_relerr"]["per_repeat_max"])
        ), key=lambda x: x["max_relerr"],
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set(
        title="Nested evaluation-budget comparison", xlabel="Total evaluation samples", ylabel="Max relative free-energy error",
    )
    axes[1].set_yscale("log")
    axes[1].set(
        title="AMIS at largest evaluated budget", xlabel=r"$\beta$", ylabel="Relative free-energy error",
    )
    for axis in axes:
        axis.legend(fontsize=8)
    fig.savefig(out / "budget_scaling.png", dpi=180)
    plt.close(fig)
    (out / "budget_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["matched_budget_seed_comparison"], indent=2))
    print(json.dumps(report["best_observed_within_declared_budget"], indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/budget_v1")
    args = parser.parse_args()
    summarize(args.run)
