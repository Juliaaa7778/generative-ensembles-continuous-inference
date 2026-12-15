"""Original conditional bootstrap, optionally for just one available cache."""
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--tag',choices=['L16_PBC','L64_OBC'],required=True);a=p.parse_args()
sys.path.insert(0,str(ROOT/'experiments/flash_van'))
import bootstrap_fig1 as b
b.process_pool(a.tag,b.POOLS[a.tag])
