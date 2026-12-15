import argparse
from wpe_van.training import configure_torch
from wpe_van.exact_model import audit_checkpoint
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--instance',default='runs/instance0/instance.npz');p.add_argument('--out',required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch',type=int,default=2048)
    a=p.parse_args();configure_torch();audit_checkpoint(a.checkpoint,a.instance,a.out,a.device,a.batch)
