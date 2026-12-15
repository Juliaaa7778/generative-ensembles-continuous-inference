"""Check the release's figure geometry, text bounds and frozen data integrity."""
from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
expected={'A':((7,2.65),(2.5,2),2),'B':((7,2.25),(1.63,1.63),3),'C':((7,5.1),(2.2,1.804),4),'D':((3.375,2.55),(2.5,2),1)}
files=sorted((ROOT/'figures').glob('*.geometry.json'));assert len(files)==9
for p in files:
 d=json.loads(p.read_text());canvas,box,n=expected[d['layout']]
 np.testing.assert_allclose(d['canvas_inches'],canvas,atol=1e-12)
 a=np.array(d['axes_inches']);assert len(a)==n
 np.testing.assert_allclose(a[:,2:],np.tile(box,(n,1)),atol=1e-12)
 assert not d['text_outside_canvas'],p
 if d['layout']=='C':np.testing.assert_allclose(a[:2,[0,2]],a[2:,[0,2]],atol=1e-12)
 if d['layout']=='B':np.testing.assert_allclose(a[:,1],a[0,1],atol=1e-12)
for manifest,directory in [('figures/sha256.json','figures'),('provenance/data_sha256.json','.')]:
 hashes=json.loads((ROOT/manifest).read_text())
 for name,h in hashes.items():assert hashlib.sha256((ROOT/directory/name).read_bytes()).hexdigest()==h,name
print('PASS: nine canvases, equal panel boxes, aligned rows/columns, no out-of-canvas text, frozen data and PDF hashes.')
