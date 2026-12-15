"""Place immutable small inputs where original experiment drivers expect them."""
from pathlib import Path
import shutil,json
ROOT=Path(__file__).resolve().parents[1]
def copy(source,dest):
 dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists():shutil.copy2(source,dest)
for d in (ROOT/'data/zero_field').iterdir():
 if not d.is_dir() or not d.name.startswith('L'):continue
 target=ROOT/'experiments'/('ising2d_original/out/L16_pbc_observables' if d.name=='L16_pbc' else 'flash_van/out/'+d.name)
 for f in d.glob('*.txt'):copy(f,target/f.name)
for src,dest in [('xy_ti_reference.txt','out/xy_L16_ti_reference.txt'),('xy_amis_continuous.txt','out/xy_L16_main/amis_continuous.txt'),('xy.txt','out/xy_L16_main/amis_vs_ti.txt')]:
 copy(ROOT/'data/xy'/src,ROOT/'experiments/flash_van_xy'/dest)
copy(ROOT/'data/field3d/plane.json',ROOT/'experiments/flash_van/ising3d/out/amis_L4_field2d.json')
# Fixed inputs only. New expensive evaluations remain opt-in through pipeline.py.
print('Staged small inputs without replacing existing results.')
