"""Label-permutation test (100 x) for the subject-normalised condition-map-fit model.  python scripts/microstate_permutation.py bdf|python"""
from flowml.config import PROJECT_ROOT
import numpy as np, pandas as pd, warnings, sys; warnings.filterwarnings("ignore")
from flowml.classify import run_cv
S=str(PROJECT_ROOT/"data"/"processed")+"/"
src=sys.argv[1]; feat=pd.read_parquet(S+f"ml_features_{src}.parquet"); fit=["fit_boredom","fit_flow","fit_frustration"]
g=feat.groupby(["fold","subject"])[fit]; feat[fit]=(feat[fit]-g.transform("mean"))/(g.transform("std")+1e-12)
rng=np.random.default_rng(1)
res={}
for tn,st in {"3-class":["boredom","flow","frustration"],"flow vs frustration":["flow","frustration"]}.items():
    obs=run_cv(feat,fit,st,"logreg")[0]["bacc_mean"]; null=[]
    for i in range(100):
        f2=feat.copy(); 
        # shuffle state labels between a subject's segments (same permutation in every fold and chunk)
        perm={s:dict(zip(st,rng.permutation(st))) for s in f2.subject.unique()}
        m=f2.state.isin(st); f2.loc[m,"state"]=[perm[s][x] for s,x in zip(f2.subject[m],f2.state[m])]
        null.append(run_cv(f2,fit,st,"logreg")[0]["bacc_mean"])
    null=np.array(null); res[tn]=(obs,null); print(tn,"observed %.3f  null mean %.3f  95th pct %.3f  p = %.3f"%(obs,null.mean(),np.percentile(null,95),(1+(null>=obs).sum())/(1+len(null))),flush=True)
