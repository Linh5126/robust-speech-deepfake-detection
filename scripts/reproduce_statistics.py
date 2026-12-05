import numpy as np,pandas as pd, numba as nb
import argparse
from sklearn.metrics import roc_curve
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description='Reproduce the 10,000-replicate paired bootstrap and Holm adjustment.')
p.add_argument('--evidence',type=Path,default=ROOT/'evidence')
p.add_argument('--output',type=Path,default=ROOT/'outputs'/'holm_bootstrap_10000.csv')
args=p.parse_args()
prefix=str(args.evidence/'robustness')+'/'
sfx=str(args.evidence/'repeat_seed')+'/'
def read(n):return pd.read_csv(n)
@nb.njit
def eer_count(y,w,order,ends):
    fp=0.;tp=0.;pfp=0.;ptp=0.
    for j in range(len(order)):
        k=order[j]
        if y[k]==1:tp+=w[k]
        else:fp+=w[k]
        if ends[j]:
            if fp+tp>=2000:
                den=fp+tp-pfp-ptp
                f=(2000-pfp-ptp)/den if den else 0.
                return (pfp+f*(fp-pfp))/20.
            pfp=fp;ptp=tp
    return np.nan
@nb.njit
def bootstrap(y,a,b,ea,eb,seed,B):
    np.random.seed(seed); real=np.where(y==0)[0];fake=np.where(y==1)[0];out=np.empty(B);w=np.ones(len(y),np.int64)
    obs=eer_count(y,w,a,ea)-eer_count(y,w,b,eb)
    for i in range(B):
        w[:]=0
        for j in range(2000):
            w[real[np.random.randint(2000)]]+=1;w[fake[np.random.randint(2000)]]+=1
        out[i]=eer_count(y,w,a,ea)-eer_count(y,w,b,eb)
    return obs,out

def prep(s):
    ix=np.argsort(-s);v=s[ix];return ix,np.r_[v[1:]!=v[:-1],True]
def eer(y,s):
    f,t,_=roc_curve(y,s,drop_intermediate=False);g=f+t-1;k=np.where(g>=0)[0][0];j=max(k-1,0);return (f[j]+(-g[j]/(g[k]-g[j]) if g[k]!=g[j] else 0)*(f[k]-f[j]))*100
old=read(ROOT/'results/robustness/ablation_comparison_4models.csv'); repeat=read(ROOT/'results/repeat_seed/seed_repeat_comparison.csv'); subset=read(prefix+'fixed_eval_subset.csv').set_index('id').sort_index(); records=[]; B=10000
for i,r in old.iterrows():
    c=r.condition; d=read(prefix+'scores_4models_'+c+'.csv').set_index('id').sort_index(); q=read(sfx+'paired_seed_scores_'+c+'.csv').set_index('id').sort_index(); assert len(d)==4000 and d.index.is_unique and q.index.equals(d.index) and d.index.equals(subset.index);assert np.array_equal(d.fake,q.fake) and np.array_equal(d.fake,subset.fake) and np.allclose(d.robust_v2_nocons_score,q.seed1234_score);y=d.fake.to_numpy();assert np.bincount(y).tolist()==[2000,2000]; a,ea=prep(d.robust_v2_score.to_numpy());b,eb=prep(d.robust_v2_nocons_score.to_numpy());obs,bs=bootstrap(y,a,b,ea,eb,49123,B);assert abs(obs-r.delta_consistency_pp)<1e-7; s1=eer(y,q.seed1234_score);s2=eer(y,q.seed2026_score); rr=repeat.loc[repeat.condition==c].iloc[0];assert np.allclose([s1,s2],[rr.seed1234_eer_pct,rr.seed2026_eer_pct]);p=(1+np.sum(np.abs(bs-obs)>=abs(obs)-1e-9))/(B+1);lo,hi=np.quantile(bs,[.025,.975]);records.append([c,obs,p,lo,hi,s1,s2]);print(c,round(obs,3),round(p,5),flush=True)
res=pd.DataFrame(records,columns=['condition','delta','p','lo','hi','seed1234','seed2026']);idx=np.argsort(res.p.to_numpy());adj=np.maximum.accumulate((len(res)-np.arange(len(res)))*res.p.to_numpy()[idx]);res['holm']=0.;res.loc[idx,'holm']=np.minimum(adj,1);args.output.parent.mkdir(parents=True,exist_ok=True);res.to_csv(args.output,index=False); print(res.sort_values('p').to_string(index=False));
for name,df in [('clean',repeat[repeat.condition=='clean']),*list(repeat[repeat.condition!='clean'].groupby('group')),('all_transformed',repeat[repeat.condition!='clean'])]:
 a=df[['seed1234_eer_pct','seed2026_eer_pct']].mean().to_numpy();print(name,a,a.mean(),a.std(ddof=1))
