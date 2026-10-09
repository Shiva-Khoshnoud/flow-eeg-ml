"""Re-run the paper analysis on Shiva's own cleaned Cartool input files (data/raw/cartool_bdf, 43 subjects).
Hierarchical maps (individual -> per condition -> combined), per-condition and common back-fitting,
RM ANOVAs as in the paper, and the 3x3 cross-fit. Outputs: templates/microstate_templates_k6_cartoolbdf.npz and data/processed/replication_cartoolbdf_*."""
import numpy as np, pandas as pd, mne, pickle, time
mne.set_log_level("ERROR")
from flowml.config import load_config, PROJECT_ROOT
from flowml.segments import load_segments
from flowml.microstates import load_cartool_segments, individual_maps, group_maps, match_to_reference, backfit, segment_parameters
from flowml.replication import subject_measures, anova_table, CONDITIONS
cfg=load_config(); fc=cfg["features"]
subs=sorted(load_segments(cfg).subject.unique()); print(len(subs),"subjects")
ref=np.load(PROJECT_ROOT/fc["template_file"]); names=list(ref["names"])
t0=time.time(); indiv={}; raws={}
for s in subs:
    r=load_cartool_segments(s,cfg); raws[s]=r; indiv[s]=individual_maps(r,fc,42); info=r["flow"].info
print("individual maps", round(time.time()-t0),"s", flush=True)
comb,per=group_maps(indiv,subs,info,fc,42)
comb,rc=match_to_reference(comb,ref["combined"]); print("combined vs Python-pipeline labelled maps |r|:",dict(zip(names,np.round(rc,2))))
maps={"combined":comb}
for c in CONDITIONS:
    maps[c],r=match_to_reference(per[c],comb); print(c,"vs combined:",dict(zip(names,np.round(r,2))))
np.savez(PROJECT_ROOT/"templates/microstate_templates_k6_cartoolbdf.npz",names=np.array(names),ch_names=np.array(info["ch_names"]),**maps)
pickle.dump((indiv,info),open(PROJECT_ROOT/"data/processed/individual_maps_cartoolbdf.pkl","wb"))
rows={"per_condition":[],"common":[]}; trans={"per_condition":{},"common":{}}; cross=[]
for s in subs:
    for v,mm in {"per_condition":{c:maps[c] for c in CONDITIONS},"common":{c:comb for c in CONDITIONS}}.items():
        rr,tr=subject_measures(raws[s],mm,names,fc); rows[v]+= [{"subject":s,**x} for x in rr]; trans[v][s]=tr
    for dc,raw in raws[s].items():
        X=raw.get_data()
        for mc in CONDITIONS:
            lab,corr=backfit(X,maps[mc],fc["min_corr"],fc["reject_segments_up_to"]); p=segment_parameters(lab,corr,X,6,raw.info["sfreq"])
            cross+=[{"subject":s,"data":dc,"maps":mc,"map":n,**p[i]} for i,n in enumerate(names)]
pickle.dump((rows,trans,cross),open(PROJECT_ROOT/"data/processed/replication_cartoolbdf_results.pkl","wb"))
for v in ["per_condition","common"]:
    df=pd.DataFrame(rows[v]); tab=anova_table(df,names); tab.to_csv(PROJECT_ROOT/"data/processed"/f"replication_cartoolbdf_{v}_anova.csv",index=False)
    print(f"\n### {v}: unlabelled {100*df.unlabelled.mean():.1f}%  total GEV {100*df.groupby(['subject','condition']).gev.sum().mean():.1f}%")
    print(tab[["parameter","map","boredom","flow","frustration","F","p","np2","p_flow_vs_boredom","p_flow_vs_frustration","p_boredom_vs_frustration"]].round(4).to_string(index=False), flush=True)
