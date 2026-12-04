"""Isolated replay of pinned original scripts. Controlled experiments use src/train.py."""
import argparse
import ast
import json
import os
from pathlib import Path
import random
import sys
import types

import numpy as np
import torch
from prepare_reference import BASE,CODE
from src.checkpoint import checkpoint
from src.project import ROOT,write_json


def load(path):
    from hashlib import sha1
    pins=json.loads((ROOT/"configs/reference_code.json").read_text())
    raw=(BASE/path).read_bytes()
    if sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=pins[path]:
        raise ValueError("Upstream file changed: "+path)
    return raw.decode("utf-8-sig")


def replace_once(text,old,new):
    if text.count(old)!=1:
        raise ValueError("Unexpected pinned source text: "+old)
    return text.replace(old,new)


def namespace(name,code):
    module=types.ModuleType(name)
    sys.modules[name]=module
    exec(compile(code,name,"exec"),module.__dict__)
    return module


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=["MLP","GCN","GAT","HyGNN","HGNN-SA"])
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--check",action="store_true",help="Verify patched source compiles without running training")
    args=p.parse_args()
    path=checkpoint()
    if not BASE.is_dir():
        raise FileNotFoundError("Run prepare_reference.py first.")
    os.chdir(BASE)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    src=[]
    if args.model=="MLP":
        feature=load(CODE[0]).replace('"seyonec/PubChem10M_SMILES_BPE_450k"',repr(str(path)))
        src.append((CODE[0],feature))
        training=load(CODE[1]).replace("num_epochs=500, checkpoint_path=checkpoint_path",f"num_epochs={args.epochs}, checkpoint_path=checkpoint_path")
        training=training.replace("    main()","    main(seed="+str(args.seed)+")")
        src.append((CODE[1],training))
        sys.path.insert(0,str(BASE))
    elif args.model in ("GCN","GAT"):
        name=CODE[3 if args.model=="GCN" else 4]
        code=load(name).replace("from torchinfo import summary","").replace('"seyonec/PubChem10M_SMILES_BPE_450k"',repr(str(path)))
        import re
        code=re.sub(r"(?m)^seed\s*=\s*\d+",f"seed = {args.seed}",code)
        code=re.sub(r"(?m)^(\s*)(num_epochs|max_epochs)\s*=\s*500",lambda m:m[1]+m[2]+f" = {args.epochs}",code)
        code=code.replace("range(500)",f"range({args.epochs})")
        src.append((name,code))
    else:
        import torch.nn as nn
        # Only these upstream helpers are invoked on the active molecular branch.
        # Extract their original definitions to avoid unrelated missing metabolic modules.
        util=load("demo4_HGNN/utils.py")
        funcs=[node for node in ast.parse(util).body if isinstance(node,ast.FunctionDef)
               and node.name in ("min_max_normalize_cuda","set_random_seed")]
        helpers="import os,random,torch\nimport numpy as np\n"+"\n\n".join(ast.get_source_segment(util,n) for n in funcs)
        namespace("utils",helpers)
        namespace("CLOSEgaps",load("demo4_HGNN/CLOSEgaps.py"))
        sys.path.insert(0,str(BASE/"demo4_HGNN"))
        smiles=load("demo4_HGNN/algorithms/smiles2vec.py").replace('"./PubChem10M_SMILES_BPE_450k"',repr(str(path)))
        if not args.check:
            namespace("algorithms.smiles2vec",smiles)
        code=load("demo4_HGNN/main.py")
        for unused in ("import config","from CHGNN import CHGNN","import GEM_process as GEM","torch.cuda.ipc_collect()"):
            code=replace_once(code,unused,"")
        code=replace_once(code,"from utils import set_random_seed, create_neg_rxns, getGipKernel, monitor_gradients, extract_chemicals","from utils import set_random_seed")
        options=dict(algorithm="smiles2vec",output="./output/",train=args.model,epoch=args.epochs,iteration=1,seed=args.seed,
            lr=.0005,weight_decay=.001,head=3,p=.1,L=1,emb_dim=32,conv_dim=32,batch_size=512,s2m_batch_size=32)
        code=replace_once(code,"args = config.parse()",f"from types import SimpleNamespace\n    args = SimpleNamespace(**{options!r})")
        code=code.replace("{dataset_base_dir}{sub_ds}","{dataset_base_dir}/{sub_ds}")
        if args.model=="HGNN-SA":
            code=replace_once(code,"enable_hygnn=True","enable_hygnn=False")
        src.append(("demo4_HGNN/main.py",code))
    for name,code in src:
        program=compile(code,str(BASE/name),"exec")
        if not args.check:
            exec(program,{"__name__":"__main__","__file__":str(BASE/name)})
    print(("Verified source" if args.check else "Finished source replay"),args.model)


if __name__=="__main__":
    main()
