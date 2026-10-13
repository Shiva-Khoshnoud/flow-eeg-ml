"""Confound check for the physio models (2026-10-12): are heart/respiration features just tracking
time in session? (Boredom is always first; flow is 2nd in 25 and 3rd in 15 participants.)

Compares, on the same undersampled chunks and folds: time only (chunk minute + segment order),
physio, physio + time, physio + EEG. Also splits balanced accuracy by flow position (2nd / 3rd):
a pure time-drift model can't separate a middle segment from both ends with a monotonic trend.
Then a 200-shuffle permutation test (flow label moved to a random segment per person) for the
logistic-regression physio models.
Outputs: data/processed/physio_vs_time.csv, physio_permutation.csv

    python scripts/physio_vs_time_check.py
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from flowml.classify import run_chunk_cv
from flowml.config import PROJECT_ROOT, load_config
from flowml.ml_features import add_flow_label, microstate_columns, normalize_within_subject, undersample_nonflow
from flowml.physio import PHYSIO_FEATURES
from flowml.segments import load_segments
cfg=load_config(); seed=42; out=PROJECT_ROOT/"data/processed"
eeg=microstate_columns(list("ABCDEF"))
ms=pd.read_parquet(out/"ml_features_python.parquet"); ph=pd.read_parquet(out/"physio_features.parquet")
seg=load_segments(cfg,with_eeg_only=True)
seg["order"]=seg.groupby("subject")["start_min"].rank()
TIME=["minute","order"]
feat=ms.merge(ph[["subject","state","chunk"]+PHYSIO_FEATURES],on=["subject","state","chunk"]).merge(seg[["subject","state","start_min","order"]],on=["subject","state"])
feat["minute"]=feat["start_min"]+0.5*feat["chunk"]
feat=add_flow_label(normalize_within_subject(feat,eeg+PHYSIO_FEATURES))
data=undersample_nonflow(feat,seed=seed)
flow_pos=seg[seg.state=="flow"].set_index("subject")["order"]
rows=[]; preds={}
for name,cols in [("time only",TIME),("physio",PHYSIO_FEATURES),("physio + time",PHYSIO_FEATURES+TIME),("physio + EEG",PHYSIO_FEATURES+eeg)]:
    for kind in ["logreg","rf"]:
        s,p,auc=run_chunk_cv(data,cols,kind,seed=seed); preds[(name,kind)]=p
        p=p.assign(flow_pos=p.subject.map(flow_pos))
        by=p.groupby("flow_pos").apply(lambda d: d.groupby("subject").apply(lambda g: ((g.y_pred==g.target)&(g.target=="flow")).sum()/max((g.target=="flow").sum(),1)/2+((g.y_pred==g.target)&(g.target!="flow")).sum()/max((g.target!="flow").sum(),1)/2).mean())
        rows.append(dict(features=name,model=kind,bacc=s["bacc_mean"],sd=s["bacc_sd"],auc=auc,bacc_flow_2nd=by.get(2.0),bacc_flow_3rd=by.get(3.0)))
        print(rows[-1],flush=True)
res=pd.DataFrame(rows); print(res.round(3).to_string(index=False)); res.to_csv(out/"physio_vs_time.csv",index=False)
# permutation: flow label moved to a random one of each person's 3 segments
N=200; rng=np.random.default_rng(seed+1)
perm=[]
for name,cols in [("physio",PHYSIO_FEATURES),("physio + EEG",PHYSIO_FEATURES+eeg)]:
    obs=res[(res.features==name)&(res.model=="logreg")].bacc.item(); null=[]
    for i in range(N):
        fake={s:rng.choice(["boredom","flow","frustration"]) for s in feat.subject.unique()}
        f2=feat.copy(); f2["target"]=np.where(f2.state.to_numpy()==f2.subject.map(fake).to_numpy(),"flow","non-flow")
        null.append(run_chunk_cv(undersample_nonflow(f2,seed=seed+2+i),cols,"logreg",seed=seed)[0]["bacc_mean"])
    null=np.array(null); perm.append(dict(features=name,model="logreg",observed=obs,null_mean=null.mean(),null_95th=np.percentile(null,95),p=(1+(null>=obs).sum())/(1+N)))
    print(perm[-1],flush=True)
pd.DataFrame(perm).to_csv(out/"physio_permutation.csv",index=False)
