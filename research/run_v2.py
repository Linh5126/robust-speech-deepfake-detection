"""Entry point for AASIST Robust V2. Train on ASVspoof only."""
import argparse
from pathlib import Path
import pandas as pd
from src.datasets import build_asvspoof_manifests, unpack_if_needed
from src.v2 import train_v2

p=argparse.ArgumentParser()
p.add_argument('--asv-root', required=True)
p.add_argument('--output', default='/kaggle/working/robust_aasist_outputs')
p.add_argument('--experiment', default='robust_v2')
p.add_argument('--epochs',type=int,default=15)
p.add_argument('--run-epochs',type=int,default=2)
p.add_argument('--batch-size',type=int,default=6)
p.add_argument('--accum-steps',type=int,default=2)
p.add_argument('--workers',type=int,default=2)
p.add_argument('--lr',type=float,default=1e-4)
p.add_argument('--seed',type=int,default=1234)
p.add_argument('--max-train',type=int,default=0)
p.add_argument('--max-dev',type=int,default=4000)
p.add_argument('--aug-prob',type=float,default=.85)
p.add_argument('--compose-prob',type=float,default=.12)
p.add_argument('--cons-weight',type=float,default=.2)
p.add_argument('--temperature',type=float,default=2.)
p.add_argument('--cons-warmup',type=int,default=3)
p.add_argument('--resume',action='store_true')

def main():
    a=p.parse_args()
    manifest_dir=Path(a.output)/'manifests'
    if not all((manifest_dir/f'asv_{s}.csv').exists() for s in ('train','dev','eval')):
        root=unpack_if_needed(a.asv_root,Path(a.output)/'extracted_asv')
        manifest=build_asvspoof_manifests(root,manifest_dir,strict=True)
    else:
        manifest={s:pd.read_csv(manifest_dir/f'asv_{s}.csv') for s in ('train','dev','eval')}
    train_v2(manifest,a.output,tag=a.experiment,epochs=a.epochs,run_epochs=a.run_epochs,
             batch_size=a.batch_size,accum_steps=a.accum_steps,num_workers=a.workers,
             lr=a.lr,seed=a.seed,max_train=a.max_train,max_dev=a.max_dev,
             aug_prob=a.aug_prob,compose_prob=a.compose_prob,
             cons_weight=a.cons_weight,temperature=a.temperature,
             cons_warmup=a.cons_warmup,resume=a.resume)
if __name__=='__main__':main()
