# Running the scientific stages

Use a fresh checkout for a new experiment so its results remain separate from the frozen release. Commands below are launcher arguments; append `--execute` to run them. Training and pool stages use `--gpu 0` by default; change this to the GPU assigned to your job. References/bootstrap are CPU jobs except XY TI. The default worker count is four, not all available CPU cores.

First install `requirements.txt`, the vendored Kac–Ward package, compile kernels, and run `scripts/stage_inputs.py`, as in the README. To skip training, install the optional archived assets before selecting inference/bootstrap stages.

| Experiment | Stages in order | Collection | Figures |
|---|---|---|---|
| ising16-pbc | train, pool, evaluate, bootstrap | `collect_results.py ising16-pbc` | 1 |
| ising16-obc | train, pool, evaluate | `collect_results.py ising16-obc` | 2 |
| ising32-obc | train, pool, evaluate | `collect_results.py ising32-obc` | 2 |
| ising64-obc | train, pool, evaluate, bootstrap | `collect_results.py ising64-obc` | 1,2,3 |
| ising64-obc-seed7/25/24 | train for each, plus seed11 above | `collect_results.py anchors` | 6 |
| field2d | train, pool, reference, evaluate, bootstrap | `collect_results.py field2d` | 4 |
| field3d | train, pool, evaluate, reference, bootstrap | `collect_results.py field3d` | 8 |
| xy | train, pool, reference (or archived TI), evaluate, bootstrap | `collect_results.py xy` | 7 |
| fa | train, pool, reference (or archived exact), bootstrap | `collect_results.py fa` | 5 |
| wpe | prepare, train, pool, bootstrap | `collect_results.py wpe` | 9 |

For example, `python scripts/pipeline.py fa train --gpu 0 --execute` runs the3000-step stage and then the resume-to6000 stage sequentially. `fa pool` and `fa bootstrap` are separate so archived pools can skip GPU work. CPU exact FA output goes to `reproduction-runs/references/exact_grid81.npz`; `assemble_fa.py` uses it when present, otherwise the frozen exact table.

For figures2 and6, `scripts/rebuild_kacward.py` rebuilds the exact open-lattice references. Figure6's anchor bootstrap is part of `plotting/anchors.py`; running the renderer recalculates it from the four current VFE tables.

The 3D point-estimation stage historically builds a pool internally; the `pool` stage creates the distinct seed20261011 cache used for the ESS bootstrap. This is intentional. The collector maps original output names into the stable plotting schema; it checks all required files before replacing any data.

Full resampling can be CPU and RAM intensive. Source arrays are shared through Linux fork workers. New runs write into `experiments/*/out`, `experiments/*/runs`, or FA's final-results directory; these are ignored by Git. Supported commands use repository-relative paths. Older historical scripts outside the recipe manifest remain research records, not alternative supported entry points.

## Validation commands

```bash
python scripts/build_kernels.py
(cd experiments/flash_van_mpvan && python -m unittest discover -s tests -p 'test_*.py')
python scripts/validate_cached_kernels.py
python scripts/check_release.py
```

The cache-kernel validation requires the optional installed assets; the release check does not. Existing WPE tests include an enumerated small system, normalized autoregressive probabilities, estimator checks, gradient checks and a tiny training run. They do not train L64.

## Interpreting archived and new results

Exact plotting reproduction uses the frozen data without `collect_results.py`. Scientific regeneration uses new checkpoints/caches or recovered frozen assets and then explicitly collects the new outputs. These are different reproducibility levels. Different GPU/BLAS/PyTorch versions may change stochastic trajectories. Some historical samplers did not persist their complete RNG state; fixed checkpoint weights alone cannot promise bitwise cache reconstruction. The supplied caches are the reference for replaying those downstream calculations.
