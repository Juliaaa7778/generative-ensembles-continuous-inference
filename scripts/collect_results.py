"""Promote completed scientific runs into plotting data (use a fresh run checkout)."""
from pathlib import Path
import argparse,shutil,json
ROOT=Path(__file__).resolve().parents[1];E=ROOT/'experiments';D=ROOT/'data'
p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',choices=['ising16-obc','ising32-obc','ising64-obc','ising16-pbc','anchors','field2d','field3d','xy','fa','wpe']);a=p.parse_args()
pairs=[]
def take(src,dst):pairs.append((E/src,D/dst))
if a.experiment.startswith('ising'):
 L=int(a.experiment.split('-')[0][5:]);bc=a.experiment.split('-')[1]
 folder={16:'L16_observables_2',32:'L32_observables',64:'L64_observables_2'}[L]
 if bc=='pbc':
  take('ising2d_original/out/L16_pbc_observables/pbc_free_energy_results.txt','zero_field/L16_pbc/pbc_free_energy_results.txt')
  take('flash_van/out/bootstrap/bootstrap_L16_PBC.txt','zero_field/bootstrap/bootstrap_L16_PBC.txt')
 else:
  files=['specific_heat_data.txt','training_points_cv.txt']
  if L==64:files+=['free_energy_results.txt','estimate_observables_fixed.txt','normalized_ess_results.txt','normalized_ess_results_training.txt','uniform_ess_results.txt','uniform_ess_results_training.txt','alpha_matrix.txt']
  for f in files:take(f'flash_van/out/{folder}/{f}',f'zero_field/{folder}/{f}')
  if L==64:take('flash_van/out/bootstrap/bootstrap_L64_OBC.txt','zero_field/bootstrap/bootstrap_L64_OBC.txt')
elif a.experiment=='anchors':
 for suffix,seed in [(2,11),(3,7),(4,25),(5,24)]:
  f=f'L64_OBC_multitemp_seed{seed}_vfe_multitemp.txt'
  take(f'flash_van/out/L64_observables_{suffix}/{f}',f'zero_field/L64_observables_{suffix}/{f}')
elif a.experiment=='field2d':
 for src,dst in [('plane_mh_ess_plane.txt','plane_mh_ess_plane.txt'),('plane_uni_ess_plane.txt','plane_uni_ess_plane.txt'),('field_dense_mh_plane.txt','field_dense_mh.txt'),('response_extra_20261011.txt','response_extra_20261011.txt')]:
  take('flash_van_field2/out/field_L16_fisher/'+src,'field2d/'+dst)
 take('flash_van_field2/out/ess_bootstrap_2d/ess_full_bootstrap.npz','field2d/ess_full_bootstrap_2d.npz')
elif a.experiment=='field3d':
 take('flash_van/ising3d/out/amis_L4_field2d.json','field3d/plane.json')
 take('flash_van_field2/out/ess_bootstrap_3d/ess_full_bootstrap.npz','field3d/ess_full_bootstrap_3d.npz')
 pairs.append((ROOT/'reproduction-runs/references/ising3d_exact_magnetization.txt',D/'field3d/ising3d_exact_magnetization.txt'))
elif a.experiment=='xy':
 for src,dst in [('out/xy_L16_main/amis_continuous.txt','xy_amis_continuous.txt'),('out/xy_L16_main/amis_vs_ti.txt','xy.txt'),('out/relative_error_bootstrap_20261011/xy_relative_error_ci.txt','xy_relative_error_ci.txt'),('out/xy_L16_ti_reference.txt','xy_ti_reference.txt')]:take('flash_van_xy/'+src,'xy/'+dst)
elif a.experiment=='fa':
 for f in ['main_results.txt','full_bootstrap.npz','ess_mean_bootstrap.npz','summary.json']:
  take('flash_van/KCM_SCGF_demo/architecture_comparison_20261012/final_mlp6000/'+f,'fa/'+f)
elif a.experiment=='wpe':
 for region in ['warm','cold']:
  for f in ['full_bootstrap.npz','protocol.json']:take(f'flash_van_mpvan/runs/figure_single360k_20261013/{region}/bootstrap/{f}',f'wpe/{region}/{f}')
missing=[str(s) for s,d in pairs if not s.is_file()]
if missing:raise SystemExit('Run the corresponding stages first. Missing:\n'+'\n'.join(missing))
for s,d in pairs:d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(s,d);print(d.relative_to(ROOT))
