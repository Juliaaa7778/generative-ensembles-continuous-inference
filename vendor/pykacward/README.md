# pykacward

Exact autoregressive sampling of planar Ising spin glasses via the Kac--Ward theory, [arXiv:2608.24382](https://arxiv.org/abs/2608.24382)

## Architecture

The package provides two sampler classes sharing a common `_PlanarIsingBase` abstract base:

- **`LatticeIsing`** — optimized for grid graphs (square, triangular, etc.) with `(int, int)` node labels.

- **`PlanarIsing`** — handles arbitrary connected planar graphs. Spins are visited in a connected search ordering.

Convenience wrappers (`logZ()`, `sampler()`, `internal_energy()`, `specific_heat()`) auto-detect the graph type and dispatch to the appropriate class. Both `PlanarIsing` and the convenience wrappers also accept scipy sparse matrices as input.

## Install

This project uses [uv](https://docs.astral.sh/uv/) for dependency management. After [installing uv](https://docs.astral.sh/uv/getting-started/installation/), set up the environment with:

```bash
uv sync
```

Alternatively, install with `pip`:

```bash
pip install -e .
```

## Basic usage

```python
# grid graph
import networkx as nx
from pykacward import LatticeIsing

G = nx.grid_2d_graph(8, 8)
for i, j in G.edges:
    G[i][j]["weight"] = 1

model = LatticeIsing(G)
for beta in [0.3, 0.44, 0.6]:
    logZ_value = model.logZ(beta)
    U = model.internal_energy(beta)
    C = model.specific_heat(beta)
    config, log_prob = model.sample(beta)

# planar graph
from pykacward import PlanarIsing

model = PlanarIsing(G)  # G should be a planar NetworkX graph
config, log_prob = model.sample(beta)
```

For more examples (partition function computation, specific heat, visualization, etc.), see the [`examples/`](examples/) folder.

## Citation

If you find this package useful, please cite:

```bibtex
@misc{liu2026exact,
      title={Exact autoregressive sampling of planar Ising spin glasses via the Kac--Ward theory},
      author={Jing Liu and Tao Chen and Tianrui Che and Lei Wang and Youjin Deng and Pan Zhang},
      year={2026},
      eprint={2608.24382},
      archivePrefix={arXiv},
      primaryClass={cond-mat.stat-mech},
      url={https://arxiv.org/abs/2608.24382},
}
```

## License

[MIT](LICENSE)