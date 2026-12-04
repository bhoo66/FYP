"""Stage the authors' executable scripts and legacy data layout in a separate directory."""
import argparse
import ast
import csv
import itertools
import json
import shutil
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import pandas as pd
from src.project import ROOT,RAW,MANIFEST,parse_list,write_json

BASE=ROOT/"data/reference_replay"
CODE=["demo2_MLP/demo2-1_generate_MLP_input_files.py","demo2_MLP/demo2-2_MLP.py",
      "utils/model_utils.py","demo3_GNN/demo3-1_GCN.py","demo3_GNN/demo3-2_GAT.py",
      "demo4_HGNN/main.py","demo4_HGNN/CLOSEgaps.py","demo4_HGNN/utils.py",
      "demo4_HGNN/algorithms/smiles2vec.py","LICENSE.txt"]


def stage(cache=None):
    from hashlib import sha1
    pins=json.loads((ROOT/"configs/reference_code.json").read_text())
    legacy=BASE/"dataset"
    dictionary=legacy/"dictionary"
    dictionary.mkdir(parents=True,exist_ok=True)
    for item in MANIFEST["inputs"]:
        if "/dictionary/" in item["path"]:
            name=Path(item["path"]).name
            shutil.copyfile(RAW/name,dictionary/name)
    for path in CODE:
        target=BASE/path
        target.parent.mkdir(parents=True,exist_ok=True)
        cached=Path(cache)/path if cache else target
        if cached.exists():
            raw=cached.read_bytes()
        else:
            url=f"https://raw.githubusercontent.com/TIML-Group/HODDI/{MANIFEST['commit']}/{quote(path)}"
            raw=urlopen(url,timeout=90).read()
        if sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=pins[path]:
            raise ValueError(f"Reference code mismatch for {path}; select a clean cache.")
        target.write_bytes(raw)
    rows=pd.read_csv(ROOT/"data/processed/subset1.csv",dtype={"report_id":str})
    subset="subset_drug2-8_SE5-50"
    source=legacy/"evaluation_subset"/subset
    clique=legacy/"converted_evaluation_subset"/subset/"clique_expansion"
    (source/"merged_subset").mkdir(parents=True,exist_ok=True)
    clique.mkdir(parents=True,exist_ok=True)
    n_edges=0
    for label,kind in [(1,"positive"),(0,"negative")]:
        frame=rows[rows.label==label].rename(columns={"cui":"SE_above_0.9"}).copy()
        frame["hyperedge_label"]=1 if label else -1
        fields=["report_id","SE_above_0.9","DrugBankID","hyperedge_label","time","row_index"]
        frame[fields].to_csv(source/"merged_subset"/f"{kind}_samples_2014Q3_2024Q3_step6.csv",index=False)
        for quarter,part in frame.groupby("time"):
            stem=f"{quarter}_{kind}_samples_condition123_SE_above_0.9"
            part[fields].to_csv(source/(stem+".csv"),index=False)
            with (clique/(stem+"_clique_expansion.csv")).open("w",encoding="utf8",newline="") as f:
                writer=csv.writer(f)
                writer.writerow(["source","target","SE_label","label","report_id"])
                for report,cui,drugs,y in part[fields[:4]].itertuples(index=False,name=None):
                    for a,b in itertools.combinations(parse_list(drugs),2):
                        writer.writerow([a,b,cui,y,report])
                        n_edges+=1
    write_json(ROOT/"reports/reference_preparation.json",dict(commit=MANIFEST["commit"],source_files=len(CODE),
        quarter_inputs=82,clique_rows=n_edges,report_rows=len(rows),directory=str(BASE.relative_to(ROOT))))
    print("Prepared isolated original-code replay",BASE)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source-cache",help="Optional clean checkout at the manifest commit")
    stage(p.parse_args().source_cache)
