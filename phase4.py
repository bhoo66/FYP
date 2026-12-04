"""Compute cached, fixed-padding molecular features and validate shipped CUI vectors."""
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

from src.checkpoint import checkpoint
from src.project import RAW, ROOT, molecules, parse_list, write_json

OUT = ROOT / "data/embeddings"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size",type=int,default=16)
    parser.add_argument("--length",type=int,default=32,help="HGNN helper default token length; use 256 for paper-length sensitivity")
    parser.add_argument("--threads",type=int,default=6)
    args=parser.parse_args()
    if min(args.batch_size,args.length,args.threads)<1:
        parser.error("batch size, sequence length and CPU thread count must be positive")
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    path=checkpoint()
    revision=json.loads((path/"source.json").read_text())["revision"]
    events=pd.read_csv(RAW/"Side_effects_unique.csv")
    eids=events.umls_cui_from_meddra.tolist()
    event_features=events[[str(i) for i in range(768)]].to_numpy(dtype="float32")
    if len(eids)!=len(set(eids)) or not np.isfinite(event_features).all():
        raise ValueError("Invalid side-effect feature table")
    np.save(OUT/"events.npy",event_features)
    write_json(OUT/"events.json",dict(zip(eids,events.side_effect_name)))
    mapping=molecules()
    tokens=set()
    for s in ("pos","neg"):
        for record in pd.read_csv(RAW/f"{s}.csv",usecols=["DrugBankID"]).DrugBankID:
            tokens.update(parse_list(record))
    invalid=[]
    ids=[]
    with rdBase.BlockLogs():
        for i in sorted(tokens & mapping.keys()):
            if Chem.MolFromSmiles(mapping[i]) is None:
                invalid.append(i)
            else:
                ids.append(i)
    model=AutoModelForMaskedLM.from_pretrained(path,local_files_only=True).eval()
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    width=int(model.config.hidden_size)
    key=hashlib.sha256(json.dumps([revision,args.length,[(i,mapping[i]) for i in ids]]).encode()).hexdigest()
    folder=OUT/"cache"/key
    folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    features=np.empty((len(ids),width),dtype=np.float32)
    # Commit each complete block so interrupted feature extraction can resume.
    with torch.inference_mode():
        for first in tqdm(range(0,len(ids),128),desc="Molecular feature blocks"):
            batchids=ids[first:first+128]
            chunk=folder/f"{first}.npy"
            if not chunk.exists():
                results=[]
                for k in range(0,len(batchids),args.batch_size):
                    smiles=[mapping[i] for i in batchids[k:k+args.batch_size]]
                    inputs=tokenizer(smiles,return_tensors="pt",max_length=args.length,padding="max_length",truncation=True)
                    # The released helper averages the final state across all padded positions.
                    hidden=model.base_model(**inputs).last_hidden_state
                    results.append(hidden.mean(1).numpy())
                with chunk.with_suffix(".tmp").open("wb") as f:
                    np.save(f,np.concatenate(results))
                chunk.with_suffix(".tmp").replace(chunk)
            block=np.load(chunk,allow_pickle=False)
            if block.shape!=(len(batchids),width) or not np.isfinite(block).all():
                raise ValueError(f"Invalid cached block {chunk}")
            features[first:first+len(batchids)]=block
    np.save(OUT/"drugs.npy",features)
    write_json(OUT/"drugs.json",ids)
    supported=set(ids)
    coverage={}
    for splitfile in sorted((ROOT/"data/splits").glob("*.csv")):
        df=pd.read_csv(splitfile)
        ok=df.DrugBankID.map(lambda s:set(parse_list(s))<=supported)
        coverage[splitfile.stem]=pd.crosstab(df.split,ok).to_dict()
    report=dict(revision=revision,architecture=type(model).__name__,cache_key=key,token_length=args.length,
                pooling="last hidden-state mean over all token positions, including pads",drug_shape=list(features.shape),
                event_shape=list(event_features.shape), missing_smiles=len(tokens-mapping.keys()),invalid_smiles=invalid,
                event_example=event_features[0,:8].tolist(),drug_example=features[0,:8].tolist(),
                seconds_this_run=time.perf_counter()-start,coverage=coverage)
    write_json(ROOT/"reports/phase4.json",report)
    print("Validated drug and event arrays",features.shape,event_features.shape)


if __name__=="__main__":
    main()
