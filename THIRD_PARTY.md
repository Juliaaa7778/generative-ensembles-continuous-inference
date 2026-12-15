# Third-party code and data

- `vendor/pykacward/` retains its upstream README, metadata, tests, and MIT license. Preserve that notice when redistributing it.
- Recovered Transformer, attention, Muon, and experiment code retains its source attribution comments. The MIT license in this repository applies to the authors’ project contributions, subject to those upstream notices.
- The VaTD comparison array in `data/zero_field/isinglnZ.npy` was supplied as an archived baseline. Its original training implementation and separate license could not be identified during consolidation. The repository license does not grant rights beyond those held by the baseline's owner.
- Python, PyTorch, NumPy, SciPy, Matplotlib, pandas, NetworkX, and other dependencies are installed separately and retain their own licenses.

Source provenance is recorded in `provenance/import_manifest.json`; hashes and portability edits are recorded in `provenance/`.
