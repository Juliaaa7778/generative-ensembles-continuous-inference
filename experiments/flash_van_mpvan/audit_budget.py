"""Audit all completed nested-budget artifacts without recomputing estimates."""
import argparse
import json
from pathlib import Path

import numpy as np

from wpe_van.estimation import load_pool, validate_pool
from wpe_van.physics import WPE


def audit(root="runs/budget_v1", experiment="runs/instance0"):
    root, experiment = Path(root), Path(experiment)
    status = json.loads((root / "status.json").read_text())
    if status.get("state") != "complete":
        raise RuntimeError("budget experiment is not complete")
    plan = json.loads((root / "plan.json").read_text())
    instance = WPE.load(experiment / "instance.npz")
    result = {"all_finite": True, "checked": []}
    for group, seeds in plan["groups"].items():
        components = len(seeds) * 6
        for repeat in range(int(plan["replicates"])):
            base = root / group / f"replicate{repeat}"
            maximum = load_pool(base / "evaluation_max.npz")
            validate_pool(maximum)
            max_counts = np.bincount(maximum["source"].astype(int), minlength=components)
            expected_max = max(plan["budgets"]) // components
            if not np.all(max_counts == expected_max):
                raise AssertionError("maximum source counts do not match plan")
            for budget in plan["budgets"]:
                bdir = base / f"budget{budget}"
                pilot, evaluation = load_pool(bdir / "pilot.npz"), load_pool(bdir / "evaluation.npz")
                validate_pool(pilot)
                validate_pool(evaluation)
                if str(pilot["instance_hash"]) != instance.digest or str(evaluation["instance_hash"]) != instance.digest:
                    raise AssertionError("instance hash mismatch")
                expected = int(budget) // components
                counts = np.bincount(evaluation["source"].astype(int), minlength=components)
                if not np.all(counts == expected) or len(evaluation["energy"]) != int(budget):
                    raise AssertionError("evaluation budget/source count mismatch")
                # Every budget uses the first prefix for each proposal component.
                for component in range(components):
                    actual = evaluation["bits"][evaluation["source"] == component]
                    reference = maximum["bits"][maximum["source"] == component][:expected]
                    if not np.array_equal(actual, reference):
                        raise AssertionError("non-nested evaluation pool")
                energy_error = float(np.max(np.abs(instance.energy(evaluation["bits"]) - evaluation["energy"])))
                if energy_error > 1e-12:
                    raise AssertionError("stored evaluation energy mismatch")
                rows = np.genfromtxt(bdir / "results.csv", delimiter=",", names=True)
                rows = np.atleast_1d(rows)
                if len(rows) != 101 or not all(np.all(np.isfinite(rows[name])) for name in rows.dtype.names):
                    raise AssertionError("non-finite or incomplete result table")
                meta = json.loads((bdir / "results.json").read_text())
                alpha = np.asarray(meta["alphas"], dtype=float)
                if np.any(alpha < 0) or np.max(np.abs(alpha.sum(axis=1) - 1)) > 1e-12:
                    raise AssertionError("invalid adaptive mixture weights")
                result["checked"].append({
                    "group": group, "repeat": repeat, "budget": int(budget),
                    "evaluation_samples": len(evaluation["energy"]), "energy_error": energy_error,
                })
    (root / "audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/budget_v1")
    parser.add_argument("--experiment", default="runs/instance0")
    args = parser.parse_args()
    audit(args.run, args.experiment)
