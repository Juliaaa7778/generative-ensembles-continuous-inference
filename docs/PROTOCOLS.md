# Final paper protocols

These settings are selected from checkpoint metadata, training summaries, final inference scripts, and stored results. They are not inferred from the newest modification time of a directory. The manuscript and numerical definitions are not edited in this figure-layout revision.

## Zero-field Ising (Figs. 1–3, 6)

All networks use patch size 2, token dimension 64, positional dimension 256, two layers, four heads, and global Z2 symmetrization. Training uses the Muon optimizer, initial learning rate 0.001, batch budget 2000, 2000 warmup steps and cosine scheduling. Actual per-anchor batch counts use integer division.

| System | Anchors | Seed | Steps | Annealing steps | Archived cache entries/anchor |
|---|---:|---:|---:|---:|---:|
| L16 PBC | 18 | 7 | 10000 | 10000 | missing historical cache; new recipe uses 10000 |
| L16 OBC | 19 | 11 | 20000 | 15000 | 30000 (570000 total) |
| L32 OBC | 36 | 7 | 10000 | 8000 | 20000 (720000 total) |
| L64 OBC | 69 | 11 | 20000 | 15000 | 10000 (690000 total) |
| L64 OBC anchor validation | 69 | 7,25,24 in addition to 11 | 20000 | 15000 | direct evaluation 100000/anchor |

Anchor locations are in `configs/`. The three-phase annealing schedule is implemented in the trainer; an old docstring calling it linear is stale. The Figure 6 band is a 5000-resample, 15.9–84.1 percentile bootstrap of the mean across four training seeds. Figure 1 uses 2000 within-anchor resamples with fixed stationary source masses, not a complete repeated MH allocation. Preserve its original point curve separately from the conditional-bootstrap center.

The zero-field MH budgets used by the relevant drivers default to the actual cache size. Specific heat is computed from the reweighted energy variance. The new Kac–Ward reference uses sparse determinant evaluations and a checked finite difference; the raw MH-AMIS curves are unchanged. The PBC driver wrapper selects the recovered Kaufman reference instead of applying an OBC determinant to a periodic system.

The frozen VaTD curve is imported data; no recovered training source is asserted to be its implementation.

## 2D field (Fig. 4)

16×16 OBC, 44 anchors (not 48, despite the historical anchor filename). Architecture: patch2, token64, position256, layers2, heads4. Seed11, 16000 training steps, 4000 annealing steps, total batch2200, Muon, warmup2000. The cache has 40000 samples per anchor. Target plane: 21×21 on beta=[0.2,0.7], B=[-0.3,0.3]. Adaptive budget40000, uniform budget39996. Exact references use transfer matrices.

Final response profiles include original dense slices and additional beta=0.2,0.5,0.7 slices. ESS bands use 200 full-pipeline resamples, repeating dwell allocation, resampling and the adaptive denominator. A shared resampled source pool is used across target points within each replicate. The trained network is held fixed.

## FA trajectories (Fig. 5)

L16 FA, c=0.5, t=20, 21 anchor fields, an MLP of width256/depth4 and 538369 parameters. Training seed2026101201, pure reverse-KL variational objective, no forward-KL stage. The final checkpoint is `checkpoint_reverse_06000.pt`.

The historical schedule is **3000 steps from scratch, then resume to 6000**, resetting the learning rate to 0.0003 for the continuation and cosine-decaying to 1e-5. Starting a fresh 6000-step cosine schedule is a different experiment. The launcher encodes both calls.

Three independent trajectory pools use seeds2026101211/12/13, 10000 trajectories per anchor and 210000 MH steps. Each pool has 200 full-pipeline bootstrap replicates at 81 target fields in [-1,1.5]. Final curves average the three pools; replicate index pairs independent pools before averaging. Bands condition on one trained network. The exact benchmark is the finite-time matrix exponential, not the infinite-time eigenvalue.

## XY (Fig. 7)

L16 periodic lattice, first angle pinned; 20 anchors in [0.4,2]. An eight-component von Mises output head, token64, position256, layers2, heads4, reflection symmetry. Seed11, batch1000, 12000 steps, Muon, no beta annealing, warmup1500 with cosine decay. Cache:10000 samples/anchor. Inference:100 targets, 200000 MH steps, 500 bootstrap replicates. The archived TI reference is held fixed when computing the displayed relative-deviation bands.

The TI implementation uses heat bath/overrelaxation, blocking and integration of energy. The archived table has 161 beta points and reports a merge of five shards. The provided new-run recipe uses explicit chain/thermalization/measurement defaults, but those settings were not proven to match the historical job. Use the archived reference for exact figure reproduction.

## 3D field (Fig. 8)

4×4×4 **slab**: periodic within each layer, open between layers. The historical CLI says `PBC`; that label does not mean periodic stacking. There are 35 anchors. Token64, position256, patch2, layers2, heads4; Adam, seed11,12000 steps,3000 annealing steps,batch2800; Z2 is off in a field.

Original point estimates use 4000 samples/anchor and92000 MH steps over25×21 targets, beta=[0.15,0.4], B=[-0.1,0.1]. The final ESS bootstrap uses a separately archived seed20261011 cache, 200 complete resamples, adaptive budget92000 and uniform budget140000. Do not substitute the older 60-replicate free-energy bootstrap for the final ESS intervals. Magnetization references analytically differentiate the layer contraction.

## Wishart planted ensemble (Fig. 9)

n20, alpha0.05, instance seed0, instance hash `23ad5e99abbbc5ecf25fffba94ff1c6b28826525ebee82fe2a11d96a7fa50aab`. One seed11 network per interval, not a multiseed ensemble. Warm interval[0.25,2] uses4 anchors,token16,position48,layers2,heads4. Cold interval[50,100] uses6 anchors,token32,position96,layers2,heads4. Both use Z2.

Original warm/cold training is5000/8000 steps, annealing1000/2000, batch256 per anchor, initial lr0.001 and min_lr5e-5. Both then run4000 additional steps without annealing or early stopping, lr5e-5→1e-5. All exact `TrainConfig` fields are preserved in `configs/checkpoints.json` and consumed by `scripts/wpe_train.py`.

Pool seeds2026101311/12,360000 cached entries per interval,90000/60000 per anchor. MH budget360000, zero burn-in,200 full-pipeline bootstrap replicates, seed2026101331. The final bootstrap uses one resampled pool shared across temperatures, reruns MH allocation and the adaptive denominator. Exact energies come from enumeration of the fixed instance. Training uses no exact teacher.
