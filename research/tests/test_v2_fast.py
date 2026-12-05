import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch import nn
import src.v2 as v2


def test_v2_pair_consistency_resume(monkeypatch):
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.w=nn.Parameter(torch.tensor([[.9, -.8]], dtype=torch.float32))
            self.dummy=nn.Parameter(torch.zeros(297866-2))
        def forward(self,x):
            score=x.mean(dim=1,keepdim=True) @ self.w
            return None,score
    monkeypatch.setattr(v2,'build_model',lambda device:Toy().to(device))
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        dfs={}
        for split in ('train','dev','eval'):
            rows=[]
            for i in range(4):
                f=p/f'{split}_{i}.flac'
                sf.write(f,np.ones(64600,dtype=np.float32)*(.02 if i%2 else -.02),16000)
                rows.append(dict(id=f'{split}_{i}',path=str(f),fake=i%2))
            dfs[split]=pd.DataFrame(rows)
        kw=dict(tag='robust_v2', epochs=2, run_epochs=1,
                batch_size=2,accum_steps=2,num_workers=0,aug_prob=0,
                compose_prob=0,cons_weight=.2,temperature=2,cons_warmup=1,
                max_dev=4)
        out=v2.train_v2(dfs,p/'outputs',resume=False,**kw)
        assert torch.load(out/'last.pt',map_location='cpu',weights_only=False)['epoch']==1
        out=v2.train_v2(dfs,p/'outputs',resume=True,**kw)
        assert torch.load(out/'last.pt',map_location='cpu',weights_only=False)['epoch']==2
        assert len(pd.read_csv(out/'history.csv'))==2
        assert (out/'best.pt').is_file()
