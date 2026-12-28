# Continuous Inference in Statistical Mechanics with Generative Ensembles

Code, compact numerical archives, and figure recipes accompanying **“Asymptotically Unbiased Continuous Inference via Discrete Generative Ensembles.”** The release covers 2D zero-field and field Ising models, 3D field Ising, the 2D XY model, Wishart planted ensembles, and FA trajectory ensembles. It also includes a separate recipe for the L=64, m0=200 online TA-MIS experiment.

## Quick start: render the archived paper figures

Python 3.10 or later is recommended. The archived tables, bootstrap replicates, and compact references needed by the nine figure scripts are included. No GPU, checkpoint, or large sample pool is needed to render these figures.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-plot.txt
python scripts/render_paper_figures.py
```

This writes the nine current PDF and PNG figures to `figures/`. The included `scripts/check_release.py` checks canvas geometry, text bounds, and frozen input hashes.

## Repository layout

- `experiments/` contains model, sampling, inference, and reference implementations for the six benchmark families.
- `experiments/online_l64_m0_200/` contains the independent online TA-MIS runner and Fig. 3 renderer.
- `plotting/` contains the current Uni-MIS paper figure builders and shared style settings.
- `special/plotting/` and `special/data/` contain the archived FA, XY, 3D Ising, and WPE figure recipes and compact numerical inputs.
- `data/` contains compact tables, exact references, and archived bootstrap arrays. `data/paper_final/` stores the final Fig. 3 bootstrap summaries and allocation weights used by the paper renderer. Large model checkpoints and sample pools are distributed separately.
- `configs/` and `docs/` contain selected protocol settings and the pipeline guide.
- `vendor/pykacward/` contains the separately attributed Kac–Ward implementation and its MIT license.

## Benchmarks and figure entry points

| Benchmark | Figure code |
|---|---|
| 2D zero-field Ising | `plotting/fig1.py`, `plotting/fig2.py`, `plotting/fig3.py` |
| 2D field Ising | `plotting/field2d.py` |
| 3D field Ising | `plotting/field3d.py` |
| 2D XY | `plotting/xy.py` |
| Wishart planted ensemble (WPE) | `plotting/wpe.py` |
| FA trajectory ensemble | `plotting/fa.py` |

The full training-to-figure workflows are described in [docs/PIPELINE.md](docs/PIPELINE.md), and selected scientific settings are recorded in [docs/PROTOCOLS.md](docs/PROTOCOLS.md). The scripts under `experiments/` retain historical diagnostics as well as selected methods. Use the documented pipeline recipes for the paper results.

## L=64 online TA-MIS, m0=200

The `data/online_l64_m0_200/` directory contains the exact reference, the validated phase-one configuration, anchors, and the frozen comparison CSV. The checkpoint is not included. Supply a compatible L=64 OBC Z2 checkpoint, an isolated Python environment with PyTorch, NumPy, and SciPy, and two idle CUDA devices. The launcher checks both devices before starting and keeps all new output under the selected run directory.

```bash
bash experiments/online_l64_m0_200/run_online_m0_200.sh \
  5 6 /path/to/L64_checkpoint.pt /path/to/python \
  /path/to/private-run-directory
```

The fixed protocol uses 200 new pilot samples per each of 69 reference states, 100 target temperatures on `linspace(0.1, 1.0, 100)`, 100 multiplicative-update iterations with `gamma=0`, 69,000 fresh evaluation samples per target, and 400 conditional stratified bootstrap replicates. The runner saves resumable target files and produces a new `fig3_efficiency.pdf` and PNG only in the run directory. The copied Uni-MIS comparison rows reuse the archived cache and are correlated with the offline result; they are not new independent runs.

Install a CUDA-compatible PyTorch build for the host separately. The Python environment must also provide NumPy and SciPy. Render-only dependencies are listed in `requirements-plot.txt`; the broader scientific environment is listed in `requirements.txt`.

## Reproducibility scope

The nine paper figures can be rendered from the compact archived inputs with `python scripts/render_paper_figures.py`. This repository consolidation did not retrain every neural model or regenerate every large sample pool. The missing historical PBC checkpoint/pool and the supplied VaTD comparison array are documented in [docs/VALIDATION.md](docs/VALIDATION.md). Reproduction claims should follow those recorded limits. Running the training workflows is separate and may require compatible checkpoints, large sample pools, and GPU resources.

## Data and model assets

Large checkpoints and sample pools are excluded from Git. `provenance/assets.json` records asset names, sizes, and hashes where known. Provide these files through a durable research-data archive and verify them with `scripts/install_assets.py --verify-only` after staging. Do not commit model weights, private paths, or experiment logs.

## License and attribution

Original project code and data in this repository are released under the MIT License, except components and data with separate terms identified in [THIRD_PARTY.md](THIRD_PARTY.md). The vendored `pykacward` package retains its own MIT notice. Dependencies retain their respective licenses.
