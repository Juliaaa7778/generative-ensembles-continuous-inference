#!/usr/bin/env bash
# Full L=16 OBC external-field pipeline. ~1.2 h total on one A100.
set -euo pipefail
cd "$(dirname "$0")"
DEV=${DEV:-5}
OUT=out/field_L16_fisher

# 0. sanity: exact transfer matrix vs brute force (L=4)
python tm_field.py --selftest

# 1. Fisher metric + 44 symmetric anchors  (~4 min, CPU-parallel)
python make_anchors.py --L 16 --boundary OBC \
  --K_lo 0.20 --K_hi 0.70 --B_lo -0.30 --B_hi 0.30 \
  --n_anchor 44 --symmetrize \
  --metric_out out/metric_L16_OBC.npy \
  --out out/anchors_fisher_L16_K48.txt | tee out/anchor_placement_L16.log

# 2. exact reference grids  (~3 min, parallel)
python make_exact.py --L 16 --boundary OBC --nK 21 --nB 21 \
  --out out/exact_L16_OBC_grid.npz | tee out/exact_grid.log
python make_exact.py --L 16 --boundary OBC \
  --targets_file out/targets_firstorder.txt \
  --out out/exact_L16_OBC_fo.npz | tee out/exact_fo.log

# 3. train one shared model, Z2 symmetrization OFF  (~35 min)
CUDA_VISIBLE_DEVICES=$DEV python train_field.py --L 16 --boundary OBC \
  --anchors out/anchors_fisher_L16_K48.txt --steps 16000 --seed 11 \
  --out_dir $OUT

# 4. cache the sample pool: 44 anchors x 40k  (~6 min)
CUDA_VISIBLE_DEVICES=$DEV python build_pool_field.py \
  --ckpt $OUT/model.pt --n_per_anchor 40000 \
  --out $OUT/pool_L16_OBC.npz | tee $OUT/pool.log

# 5. estimation: plane + first-order line, MH-AMIS vs Uni-AMIS at equal budget
for tag in mh uni; do
  EXTRA=""; [ $tag = uni ] && EXTRA="--uniform_alpha"
  python amis_plane.py --pool_path $OUT/pool_L16_OBC.npz --boundary OBC \
    --nK 21 --nB 21 --mh_steps 40000 --n_boot 200 $EXTRA \
    --exact_cache out/exact_L16_OBC_grid.npz --out_prefix $OUT/plane_$tag \
    | tee $OUT/plane_$tag.log
  python amis_plane.py --pool_path $OUT/pool_L16_OBC.npz --boundary OBC \
    --targets_file out/targets_firstorder.txt --mh_steps 40000 --n_boot 200 $EXTRA \
    --exact_cache out/exact_L16_OBC_fo.npz --out_prefix $OUT/fo_$tag \
    | tee $OUT/fo_$tag.log
done

# 5b. continuity check: B swept on a fine grid (dB = 0.003, 201 points) at three
#     fixed K, to show targets are not restricted to the coarse 21x21 grid
python make_exact.py --L 16 --boundary OBC --targets_file out/targets_dense.txt \
  --out out/exact_L16_OBC_dense.npz
python amis_plane.py --pool_path $OUT/pool_L16_OBC.npz --boundary OBC \
  --targets_file out/targets_dense.txt --mh_steps 40000 --n_boot 200 \
  --exact_cache out/exact_L16_OBC_dense.npz --out_prefix $OUT/dense_mh \
  | tee $OUT/dense_mh.log

# 6. figures
python make_figs.py --plane $OUT/plane_mh_plane.txt \
  --anchors out/anchors_fisher_L16_K48.txt \
  --fo_mh $OUT/fo_mh_plane.txt --fo_uni $OUT/fo_uni_plane.txt \
  --dense $OUT/dense_mh_plane.txt --out_dir figs
