"""Classify states from microstate features vs. the time-only baseline.  python scripts/microstate_classify.py bdf|python"""
from flowml.config import PROJECT_ROOT
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from flowml.classify import run_cv
from flowml.baselines import time_baseline
from flowml.evaluate import summary
from flowml.config import load_config
from flowml.segments import load_segments
src=sys.argv[1]; S=str(PROJECT_ROOT/"data"/"processed")+"/"
feat=pd.read_parquet(S+f"ml_features_{src}.parquet")
names=list("ABCDEF"); shared=[f"{n}_{k}" for n in names for k in ["gev","mean_duration_s","occurrence_per_s","coverage"]]
fit=[f"fit_{c}" for c in ["boredom","flow","frustration"]]
sets={"shared maps (24)":shared,"condition-map fit (3)":fit,"both (27)":shared+fit}
tasks={"3-class":["boredom","flow","frustration"],"flow vs frustration":["flow","frustration"]}
cfg=load_config(); seg=load_segments(cfg) if src=="bdf" else load_segments(cfg,with_eeg_only=True)
rows=[]
for tn,st in tasks.items():
    for f in ["order_in_session"]:
        s=summary(time_baseline(seg,f,5,st),labels=st); rows.append({"task":tn,"features":"time only (order)","model":"logreg","segment_bacc":s["bacc_mean"],"chunk_bacc":np.nan,"chance":s["chance"],"n":s["n_subjects"]})
    for sn,cols in sets.items():
        for m in ["logreg","rf"]:
            sg,ch,_=run_cv(feat,cols,st,m)
            rows.append({"task":tn,"features":sn,"model":m,"segment_bacc":sg["bacc_mean"],"chunk_bacc":ch["bacc_mean"],"chance":sg["chance"],"n":sg["n_subjects"]})
            print(rows[-1],flush=True)
r=pd.DataFrame(rows); r.to_csv(S+f"ml_results_{src}.csv",index=False); pd.set_option("display.width",200); print(r.round(3).to_string(index=False))
