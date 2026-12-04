"""Evaluate frozen experimental checkpoints and rank candidate events on held-out combinations."""
import json
import math
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.project import ROOT,parse_list,write_json
from src.predict import Predictor
from src.train import build,pass_rows
from src.graph_builder import dataset
from src.evaluate import metrics_for,plots


def ranking(engine,k):
    truth=engine.data.rows.query("split=='test' and label==1").groupby("members").event.agg(set)
    total=[]
    for combo,relevant in truth.items():
        ranked=engine.rank(list(combo),len(engine.candidates))
        order={c:i+1 for i,c in enumerate(ranked.cui)}
        ranks=sorted(order[c] for j in relevant if (c:=engine.data.event_ids[j]) in order)
        hits=sum(r<=k for r in ranks)
        ideal=sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
        dcg=sum(1/math.log2(r+1) for r in ranks if r<=k)
        total.append((hits>0,hits/len(relevant),1/ranks[0] if ranks else 0,dcg/ideal))
    return dict(zip(("hits_at_k","recall_at_k","MRR","ndcg_at_k"),np.mean(total,axis=0).tolist()))


def quarter_interval(rows,scores,seed,repeats=250):
    """Bootstrap whole reporting quarters to keep reports from one quarter together."""
    from sklearn.metrics import f1_score
    quarters=sorted(rows.time.unique())
    indices=[np.flatnonzero(rows.time.to_numpy()==q) for q in quarters]
    rng=np.random.default_rng(seed)
    labels=rows.label.to_numpy()
    stats=[]
    for _ in range(repeats):
        pick=np.concatenate([indices[j] for j in rng.integers(len(indices),size=len(indices))])
        stats.append(f1_score(labels[pick],scores[pick]>=.5,zero_division=0))
    return np.quantile(stats,[.025,.975]).tolist()


def main():
    selection=ROOT/"reports/phase12.json"
    if not selection.exists():
        raise SystemExit("Run Phase 12 to freeze model selection before evaluating the test set.")
    selected=json.loads(selection.read_text())
    torch.set_num_threads(4)
    out=ROOT/"outputs/results"
    fig=ROOT/"outputs/figures/comparison"
    out.mkdir(parents=True,exist_ok=True)
    fig.mkdir(parents=True,exist_ok=True)
    comparison,robust=[],[]
    data={}
    for path in sorted((ROOT/"checkpoints").glob("*/summary.json")):
        info=json.loads(path.read_text())
        cfg=info["config"]
        if cfg["smoke"]:
            continue
        model_name=cfg["model"]
        protocol=cfg["protocol"]
        key=protocol if protocol!="source_quarters" else {"HyGNN":"HyGNN_HGNN-SA","HGNN-SA":"HyGNN_HGNN-SA"}.get(model_name,model_name)
        if key not in data:
            data[key]=dataset(key)
        d=data[key]
        test=d.rows[d.rows.split=="test"]
        model=build(model_name,d,source=protocol=="source_quarters")
        model.load_state_dict(torch.load(path.parent/"best.pt",map_location="cpu",weights_only=True)["model"])
        started=time.perf_counter()
        metrics,p=pass_rows(model,d,test,cfg["batch"])
        inference_seconds=time.perf_counter()-started
        lo,hi=quarter_interval(test,p,cfg["seed"])
        tag=dict(model=model_name,sampler=cfg.get("sampler","original"),protocol=protocol,seed=cfg["seed"],run=path.parent.name)
        comparison.append(dict(**tag,**metrics,parameters=info["parameters"],seconds_training=sum(t["train_seconds"] for t in info["history"]),
            seconds_inference=inference_seconds,f1_quarter_ci_low=lo,f1_quarter_ci_high=hi))
        folder=out/path.parent.name
        folder.mkdir(exist_ok=True)
        test.assign(score=p).drop(columns=["members"]).to_csv(folder/"predictions.csv",index=False)
        write_json(folder/"metrics.json",metrics)
        plots(test.label,p,info["history"],ROOT/"outputs/figures/baselines"/path.parent.name)
        length=test.members.map(len)
        training=d.rows[d.rows.split=="train"]
        train_drugs=set(training.members.explode())
        efreq=d.pos.event.value_counts()
        slices={"two":length==2,"three":length==3,"four_or_more":length>=4,
            "unseen_combination":~test.members.isin(set(training.members)),
            "unseen_drug":test.members.map(lambda g:any(i not in train_drugs for i in g)),
            "rare_event":test.event.map(efreq).fillna(0)<=10,"frequent_event":test.event.map(efreq).fillna(0)>10}
        for label,mask in slices.items():
            if mask.any():
                robust.append(dict(**tag,subgroup=label,n=int(mask.sum()),**metrics_for(test.label[mask],p[mask])))
        if protocol=="controlled":
            neg=pd.read_csv(ROOT/"data/processed/negatives/challenge.csv")
            index={s:i for i,s in enumerate(d.drug_ids)}
            neg["members"]=neg.DrugBankID.map(lambda s:tuple(sorted(index[i] for i in parse_list(s))))
            fixed=pd.concat([test[test.label==1],neg],ignore_index=True)
            metric,_=pass_rows(model,d,fixed,cfg["batch"])
            robust.append(dict(**tag,subgroup="frequency_matched_test",n=len(fixed),**metric))
    df=pd.DataFrame(comparison)
    df.to_csv(out/"model_comparison.csv",index=False)
    df.groupby(["model","sampler","protocol"])[["f1","roc_auc","average_precision","pr_auc"]].agg(["count","mean","std"]).to_csv(out/"seed_summary.csv")
    df[df.protocol=="controlled"].to_csv(out/"ablation.csv",index=False)
    pd.DataFrame(robust).to_csv(out/"robustness.csv",index=False)
    ax=df[df.protocol=="controlled"].set_index(["model","sampler"])[["f1","roc_auc","average_precision"]].plot.bar(figsize=(13,5))
    ax.set_ylabel("Held-out metric")
    ax.figure.tight_layout()
    ax.figure.savefig(fig/"controlled_comparison.png",dpi=220)
    plt.close(ax.figure)
    final=Predictor()
    write_json(ROOT/"reports/phase13.json",dict(ranking_k=10,candidates=len(final.candidates),
        candidate_universe="CUIs on supported training positives. Unreported events have unknown relevance.",
        selection=selected["selected"],ranking=ranking(final,10),evaluated_runs=len(df)))


if __name__=="__main__":
    main()
