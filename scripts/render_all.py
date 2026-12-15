"""Reproduce all nine paper figures using the bundled numerical data, on CPU."""
from pathlib import Path
import argparse,subprocess,sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=['fig1','fig2','fig3','field2d','fa','anchors','xy','field3d','wpe']
p=argparse.ArgumentParser();p.add_argument('--figures',nargs='+',type=int,default=list(range(1,10)));a=p.parse_args()
for i in a.figures:
 if not 1<=i<=9:p.error('figure numbers must be in 1..9')
 subprocess.run([sys.executable,str(ROOT/'plotting'/f'{SCRIPTS[i-1]}.py')],check=True,cwd=ROOT)
 print(f'Figure {i} regenerated',flush=True)
manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((ROOT/'figures').glob('*.pdf'))}
(ROOT/'figures/sha256.json').write_text(json.dumps(manifest,indent=2))
