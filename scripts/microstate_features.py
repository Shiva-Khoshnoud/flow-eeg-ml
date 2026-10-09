"""Fold-wise microstate features for every 30-s chunk.  python scripts/microstate_features.py bdf|python"""
import sys, numpy as np, pandas as pd, mne, pickle, time
mne.set_log_level("ERROR")
from sklearn.model_selection import GroupKFold
from flowml.config import load_config, PROJECT_ROOT
from flowml.segments import load_segments
from flowml.microstates import load_cartool_segments, load_segment_raws
from flowml.ml_features import chunk_iter, fold_templates, chunk_features
source=sys.argv[1]   # "bdf" or "python"
S=str(PROJECT_ROOT/"data"/"processed")+"/"
cfg=load_config(); fc=cfg["features"]; seed=cfg["cv"]["seed"]
if source=="bdf":
    subs=sorted(load_segments(cfg).subject.unique()); indiv,info=pickle.load(open(S+"indiv_bdf.pkl","rb")); ref=np.load(S+"templates_bdf.npz")["combined"]
    loader=lambda s: load_cartool_segments(s,cfg)
else:
    seg=load_segments(cfg,with_eeg_only=True); subs=sorted(seg.subject.unique()); indiv,info=pickle.load(open(S+"indiv_cartool.pkl","rb")); ref=np.load(S+"templates_cartool.npz")["combined"]
    loader=lambda s: load_segment_raws(s,seg,cfg)
names=list("ABCDEF")
folds=list(GroupKFold(n_splits=cfg["cv"]["n_splits"]).split(subs,groups=subs))
templ={}
for f,(tr,te) in enumerate(folds):
    comb,per,rmin=fold_templates(indiv,[subs[i] for i in tr],info,fc,ref,seed); templ[f]=(comb,per); print("fold",f,"min |r| to reference",round(rmin,2),flush=True)
rows=[]; t0=time.time()
for s in subs:
    raws=loader(s); f=[k for k,(tr,te) in enumerate(folds) if subs.index(s) in te][0]
    for fold,(comb,per) in templ.items():
        for state,c,X in chunk_iter(raws,fc["chunk_s"]):
            rows.append({"subject":s,"state":state,"chunk":c,"fold":fold,"is_test":fold==f,**chunk_features(X,comb,per,names,fc,250.0)})
    print(s, round(time.time()-t0),"s",flush=True)
pd.DataFrame(rows).to_parquet(S+f"ml_features_{source}.parquet")
