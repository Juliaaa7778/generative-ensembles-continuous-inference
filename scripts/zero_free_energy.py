"""Use the original MH-AMIS estimator, selecting the appropriate exact boundary."""
from pathlib import Path
import sys,importlib.util,shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/flash_van'))
import free_energy_surface as original
if '--boundary' in sys.argv and sys.argv[sys.argv.index('--boundary')+1]=='PBC':
 path=ROOT/'experiments/multitemp/pbc/pbc_exact.py'
 spec=importlib.util.spec_from_file_location('pbc_exact',path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 original.calculate_exact_lnZ=lambda L,beta: module.log_z(L,1.,beta)
 original.main()
 out=Path(sys.argv[sys.argv.index('--out_dir')+1])
 shutil.copy2(out/'free_energy_results.txt',out/'pbc_free_energy_results.txt')
else:original.main()
