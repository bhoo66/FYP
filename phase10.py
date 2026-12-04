"""Freeze train-only weak negatives and an additional frequency-matched test set."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from rdkit import DataStructs
from src.graph_builder import dataset
from src.negative_sampling import Sampler
from src.project import ROOT,write_json


def main():
    d=dataset()
    sampler=Sampler(d)
    directory=ROOT/"data/processed/negatives"
    directory.mkdir(parents=True,exist_ok=True)
    report={}
    original=d.rows[d.rows.split=="train"].pivot(index="row_index",columns="label",values="members").dropna()
    similarities=[]
    for negative,positive in original[[0,1]].itertuples(index=False,name=None):
        removed=set(positive)-set(negative)
        added=set(negative)-set(positive)
        if len(removed)==1 and len(added)==1:
            similarities.append(DataStructs.TanimotoSimilarity(sampler.fps[removed.pop()],sampler.fps[added.pop()]))
    report["original_training_pairs"]=dict(complete_pairs=len(original),unambiguous_substitutions=len(similarities),
        mean_replacement_similarity=float(np.mean(similarities)))
    for mode in ("hard","frequency","hybrid","challenge"):
        challenge=mode=="challenge"
        pos=d.rows[d.rows.split.eq("test") & d.rows.label.eq(1)] if challenge else d.pos
        gen=sampler.generate(pos,"frequency" if challenge else mode,43 if challenge else 42)
        filename=directory/f"{mode}.csv"
        gen.drop(columns=["members"]).to_csv(filename,index=False)
        # Audit after the file is frozen; held-out labels never filter training candidates.
        held_keys=set(zip(d.rows.loc[(d.rows.split!="train") & (d.rows.label==1),"members"],
                          d.rows.loc[(d.rows.split!="train") & (d.rows.label==1),"event"]))
        keys=set(zip(gen.members,gen.event))
        report[mode]=dict(requested=len(pos),generated=len(gen),mean_similarity=float(gen.similarity.mean()),
                          training_positive_conflicts=len(keys&sampler.known),held_positive_conflicts=len(keys&held_keys))
        assert not (keys & sampler.known)
    # Train the shortcut classifier on a different group of reports than the frequency table.
    train=d.rows[d.rows.split=="train"]
    fit=train[train.parent.map(lambda s:int(s)%2==0)]
    probe=train[~train.parent.isin(fit.parent)]
    pos=fit[fit.label==1]
    drugs=pos.members.explode().value_counts().to_dict()
    cuis=pos.event.value_counts().to_dict()
    def features(rows):
        return [[np.mean([np.log1p(drugs.get(i,0)) for i in g]),np.log1p(cuis.get(e,0)),len(g)] for g,e in zip(rows.members,rows.event)]
    model=LogisticRegression(random_state=42).fit(features(probe),probe.label)
    valid=d.rows[d.rows.split=="validation"]
    scores=model.predict_proba(features(valid))[:,1]
    report["frequency_probe_validation"]=dict(roc_auc=roc_auc_score(valid.label,scores),average_precision=average_precision_score(valid.label,scores))
    write_json(ROOT/"reports/negative_sampling_analysis.json",report)
    print(report)


if __name__=="__main__":
    main()
