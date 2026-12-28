
import json
from pathlib import Path
from matplotlib.legend import Legend

def capture_finish(fig, finish, name):
    labels={}
    for i,ax in enumerate(fig._main_axes):
        groups = [[t.get_text() for t in obj.get_texts()]
                  for obj in ax.get_children() if isinstance(obj,Legend)]
        labels[i] = groups
    finish(fig,name)
    out=Path(__file__).resolve().parents[1]/'figures'/f'{name}.legends.json'
    out.write_text(json.dumps(labels,indent=2))
