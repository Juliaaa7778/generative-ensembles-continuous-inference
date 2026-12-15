"""Command line interface. See README.md for the staged reproducible workflow."""
import argparse,json
from pathlib import Path
from wpe_van.physics import prepare


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare')
    prep.add_argument('--out',default='runs/instance0')
    prep.add_argument('--instance-seed',type=int,default=0)
    prep.add_argument('--warm-ds',type=float,default=.2)
    prep.add_argument('--cold-ds',type=float,default=.1)
    t=sub.add_parser('train')
    t.add_argument('--experiment',default='runs/instance0')
    t.add_argument('--region',choices=['warm','cold'],required=True)
    t.add_argument('--out',required=True)
    t.add_argument('--seed',type=int,default=11)
    t.add_argument('--steps',type=int,default=10000)
    t.add_argument('--anneal-steps',type=int,default=3000)
    t.add_argument('--start-beta',type=float,default=.25)
    t.add_argument('--batch-per-anchor',type=int,default=256)
    t.add_argument('--width',type=int,default=64)
    t.add_argument('--layers',type=int,default=2)
    t.add_argument('--heads',type=int,default=4)
    t.add_argument('--lr',type=float,default=.001)
    t.add_argument('--eval-every',type=int,default=500)
    t.add_argument('--eval-samples',type=int,default=8192)
    t.add_argument('--no-early-stop',action='store_true')
    t.add_argument('--no-z2',action='store_true')
    t.add_argument('--device',default='cuda:0')
    b=sub.add_parser('pool')
    b.add_argument('--instance',default='runs/instance0/instance.npz')
    b.add_argument('--checkpoints',nargs='+',required=True)
    b.add_argument('--samples-per-component',type=int,default=5000)
    b.add_argument('--seed',type=int,required=True)
    b.add_argument('--out',required=True)
    b.add_argument('--device',default='cuda:0')
    e=sub.add_parser('evaluate')
    e.add_argument('--experiment',default='runs/instance0')
    e.add_argument('--region',choices=['warm','cold'],required=True)
    e.add_argument('--pilot',required=True)
    e.add_argument('--pool',required=True)
    e.add_argument('--out',required=True)
    e.add_argument('--mh-steps',type=int,default=50000)
    e.add_argument('--burnin',type=int,default=2000)
    e.add_argument('--seed',type=int,default=123)
    args=p.parse_args()
    if args.command=='prepare':
        result=prepare(args.out,seed=args.instance_seed,warm_ds=args.warm_ds,cold_ds=args.cold_ds)
    elif args.command=='train':
        from wpe_van.model import ModelConfig
        from wpe_van.training import TrainConfig,train
        folder=Path(args.experiment)
        spec=json.loads((folder/'experiment.json').read_text())
        betas=spec['regions'][args.region]['betas']
        mc=ModelConfig(n=spec['n'],beta_bins=len(betas),token_dim=args.width//4,
                       pos_dim=args.width-args.width//4,layers=args.layers,heads=args.heads,z2=not args.no_z2)
        tc=TrainConfig(steps=args.steps,anneal_steps=args.anneal_steps,start_beta=args.start_beta,
                       batch_per_anchor=args.batch_per_anchor,lr=args.lr,eval_every=args.eval_every,
                       eval_samples=args.eval_samples,early_stop=not args.no_early_stop,device=args.device,seed=args.seed)
        result=train(folder/'instance.npz',betas,args.out,mc,tc)
    elif args.command=='pool':
        from wpe_van.estimation import build_pool
        pool=build_pool(args.instance,args.checkpoints,args.samples_per_component,args.out,args.seed,args.device)
        result={'out':args.out,'samples':len(pool['energy']),'components':pool['logq'].shape[1]}
    elif args.command=='evaluate':
        from wpe_van.estimation import evaluate_pools
        folder=Path(args.experiment); spec=json.loads((folder/'experiment.json').read_text())
        result=evaluate_pools(args.pilot,args.pool,folder/'exact.npz',spec['regions'][args.region]['eval_betas'],
                              args.out,args.mh_steps,args.burnin,args.seed)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
