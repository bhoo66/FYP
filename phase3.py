"""Reconstruct Subset 1 and make original, train-fitted and temporal partitions."""
from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.project import CUI, DRUG, MANIFEST, RAW, ROOT, molecules, parse_list, write_json

PROC = ROOT / "data/processed"
SPLITS = ROOT / "data/splits"
FIG = ROOT / "outputs/figures/eda"


def select_pairs(df, train_quarters=None):
    """Event frequencies follow the positive drug-list-length filter."""
    eligible = df[df.label.eq(1) & df.raw_length.between(2, 8)]
    fit = eligible if train_quarters is None else eligible[eligible.time.isin(train_quarters)]
    counts = fit.cui.value_counts()
    allowed = counts[counts.between(5, 50)].index
    selected = eligible.loc[eligible.cui.isin(allowed), "row_index"]
    return df[df.row_index.isin(selected)].copy()


def partition(df, quarters, controlled):
    lookup = {q: name for name, periods in quarters.items() for q in periods}
    data = df.copy()
    data["split"] = data.time.map(lookup)
    if data.split.isna().any():
        raise ValueError("A quarter has no partition")
    groups, seen_keys, seen_reports, losses = [], set(), set(), {}
    for name in ("train", "validation", "test"):
        part = data[data.split == name].copy()
        duplicate = part.key.isin(seen_keys) | part.parent.isin(seen_reports)
        losses[name] = {"overlapping_rows": int(duplicate.sum())}
        if controlled:
            # Drop both members of a conflicting pair from the later split.
            reject = part.loc[duplicate | ~part.valid, "row_index"]
            part = part[~part.row_index.isin(reject)]
        losses[name]["retained_rows"] = len(part)
        seen_keys.update(part.key)
        seen_reports.update(part.parent)
        groups.append(part)
    return pd.concat(groups), losses


def chart(table, filename, title, ylabel="Records", kind="bar"):
    fig, ax = plt.subplots(figsize=(10, 4))
    table.plot(kind=kind, ax=ax, width=0.85) if kind=="bar" else table.plot(ax=ax)
    ax.set(title=title, ylabel=ylabel)
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / (filename + ".png"), dpi=160)
    plt.close(fig)


def main():
    for folder in (PROC, SPLITS, FIG):
        folder.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(RAW / f"{s}.csv", dtype={"report_id":str}) for s in ("pos","neg")], ignore_index=True)
    df=df.rename(columns={"SE_above_0.9":"cui"})
    df["label"] = df.hyperedge_label.map({1:1, -1:0})
    df["parent"] = df.report_id.str.removesuffix("n")
    df["raw_ids"] = df.DrugBankID.map(parse_list)
    df["raw_length"] = df.raw_ids.map(len)
    df["ids"] = df.raw_ids.map(lambda v: tuple(sorted(set(v))))
    df["key"] = list(zip(df.ids, df.cui))
    df["valid"] = df.ids.map(lambda v: len(v)>=2 and all(DRUG.fullmatch(i) for i in v)) & df.cui.str.fullmatch(CUI)
    pairs = df.groupby("row_index").agg(n=("label","size"),labels=("label","sum"),reports=("parent","nunique"),quarters=("time","nunique"))
    if not (pairs.n.eq(2) & pairs.labels.eq(1) & pairs.reports.eq(1) & pairs.quarters.eq(1)).all():
        raise ValueError("Positive-negative pairing failed")
    mapping = molecules()
    seids = set(pd.read_csv(RAW / "Side_effects_unique.csv", usecols=[0]).iloc[:,0])
    stats, vocab, evocab, keys = {}, {}, {}, {}
    for label, part in df.groupby("label"):
        freq = Counter(x for ids in part.ids for x in ids)
        vocab[label], evocab[label], keys[label] = set(freq), set(part.cui), set(part.key)
        stats[str(label)] = dict(records=len(part), drugs=len(freq), events=part.cui.nunique(),
            duplicate_association_rows=int(part.key.duplicated().sum()), repeated_drug_rows=int((part.raw_length!=part.ids.map(len)).sum()),
            invalid_rows=int((~part.valid).sum()), drugs_missing_smiles=len(set(freq)-mapping.keys()),
            records_missing_any_smiles=int(part.ids.map(lambda ids:any(i not in mapping for i in ids)).sum()),
            missing_event_rows=int((~part.cui.isin(seids)).sum()))
        pd.Series(freq).sort_values(ascending=False).to_csv(PROC / f"drug_counts_{label}.csv",header=["records"])
        part.cui.value_counts().to_csv(PROC / f"event_counts_{label}.csv",header=["records"])
    subset = select_pairs(df)
    subset_counts = subset.label.value_counts().to_dict()
    alt_counts = select_pairs(df.assign(raw_length=df.ids.map(len))).label.value_counts().to_dict()
    variants = {name.replace("/","_"): (s["quarters"], False) for name,s in MANIFEST["quarter_splits"].items()}
    periods = sorted(set(df.time))
    variants["controlled"] = (variants["GAT"][0],True)
    variants["chronological"] = (dict(train=periods[:29],validation=periods[29:35],test=periods[35:]),True)
    partitions, summaries = {}, {}
    cols = ["row_index","report_id","parent","time","cui","DrugBankID","raw_length","label","split"]
    for name,(quarters,controlled) in variants.items():
        selected = select_pairs(df, quarters["train"]) if controlled else subset
        part,audit = partition(selected, quarters, controlled)
        part[cols].to_csv(SPLITS / f"{name}.csv",index=False)
        summaries[name] = audit
        partitions[name] = part.split.value_counts().to_dict()
    subset[[s for s in cols if s!="split"]].to_csv(PROC/"subset1.csv",index=False)
    labels = df.label.map({0:"Sampled negative",1:"Reported positive"})
    chart(labels.value_counts(),"classes","Association records by class")
    chart(pd.crosstab(df.raw_length, labels),"length_by_class","Drug-list length by class")
    chart(df.raw_length.value_counts().sort_index(),"drug_count","Drug-list length across records")
    chart(pd.crosstab(df.time,labels),"quarters","Quarterly reports",kind="line")
    chart(df.cui.value_counts().head(20),"top_events","Twenty most frequent event CUIs")
    chart(df.ids.explode().value_counts().head(20),"top_drugs","Twenty most frequent distinct drugs per record")
    event_hist = pd.concat({k:df.loc[labels==k,"cui"].value_counts().value_counts() for k in labels.unique()},axis=1).sort_index()
    ax=event_hist.plot(style=".",logx=True,logy=True,title="Event frequency distribution")
    ax.set(xlabel="Records per CUI",ylabel="Number of CUIs")
    ax.figure.tight_layout()
    ax.figure.savefig(FIG/"event_frequency.png",dpi=160)
    plt.close(ax.figure)
    chart(pd.DataFrame(stats).loc[["records_missing_any_smiles","missing_event_rows","invalid_rows"]],"missing","Coverage and identifiers")
    chart(pd.DataFrame(partitions).T,"splits","Rows in each quarter protocol")
    report = dict(total=len(df), by_class=stats, shared_drugs=len(vocab[0]&vocab[1]),shared_events=len(evocab[0]&evocab[1]),
        shared_associations=len(keys[0]&keys[1]), subset1=subset_counts, subset1_distinct_length_sensitivity=alt_counts,
        quarter_counts=pd.crosstab(df.time,labels).to_dict(),partitions=partitions,overlap_audit=summaries)
    write_json(ROOT / "reports/phase3.json",report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
