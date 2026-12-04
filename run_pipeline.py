"""Run phase entry points with persistent progress and content-addressed resume."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from src.project import ROOT,write_json

ARTIFACTS={
 2:["reports/phase2.json","data/raw/*.csv"],3:["reports/phase3.json","data/splits/*.csv","data/processed/subset1.csv","outputs/figures/eda/*.png"],
 4:["reports/phase4.json","data/embeddings/*.json","data/embeddings/*.npy"],
 5:["reports/phase5.json","data/processed/graph/*"],6:["reports/phase6.json"],
 8:["reports/phase8.json"],9:["reports/phase9.json","data/fingerprints/*"],
 10:["reports/negative_sampling_analysis.json","data/processed/negatives/*.csv"],
 12:["reports/phase12.json","checkpoints/best_enhanced_model.pt"],
 13:["reports/phase13.json","outputs/results/model_comparison.csv","outputs/results/robustness.csv","outputs/results/ablation.csv"],
 15:["reports/phase15_pages.json"],16:["reports/research_report.md"]}


def fingerprint(paths):
    h=hashlib.sha256()
    for path in paths:
        h.update(str(path.relative_to(ROOT)).encode())
        with path.open("rb") as f:
            for block in iter(lambda:f.read(1024**2),b""):
                h.update(block)
    return h.hexdigest()


def phase_files(patterns):
    items=[]
    for pattern in patterns:
        found=sorted(p for p in ROOT.glob(pattern) if p.is_file())
        if not found:
            return []
        items.extend(found)
    return items


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phases",default="2-10",help="Comma-separated numbers or inclusive ranges")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--full-training",action="store_true",help="Run the requested full CPU experiments")
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    path=ROOT/"reports/pipeline_progress.json"
    progress=json.loads(path.read_text()) if path.exists() else {}
    phases=[]
    for token in args.phases.split(","):
        bounds=[int(k) for k in token.split("-")]
        phases.extend(range(bounds[0],bounds[-1]+1))
    if not phases or not set(phases)<=set(range(2,17)):
        p.error("Choose phases 2 through 16")
    code=sorted((ROOT/"src").rglob("*.py"))
    code_hash=fingerprint(code+sorted((ROOT/"configs").glob("*.json")))
    for i in phases:
        cmd=[sys.executable,f"phase{i}.py"]
        patterns=list(ARTIFACTS.get(i,[]))
        if i==7:
            cmd+=(["--epochs",str(args.epochs),"--seed",str(args.seed)] if args.full_training else ["--smoke"])
            patterns=["checkpoints/*/summary.json"] if args.full_training else ["reports/smoke_controlled.json"]
        if i==11:
            if not (ROOT/"checkpoints/best_enhanced_model.pt").exists():
                smoke=json.loads((ROOT/"reports/smoke_controlled.json").read_text())["event"]
                cmd+=["--smoke-checkpoint",smoke["checkpoint"]+"/best.pt"]
                patterns=["outputs/explanations/smoke/explanation.json"]
            else:
                patterns=["outputs/explanations/selected/explanation.json"]
        if i==12:
            if not args.full_training:
                p.exit(2,"Phase 12 runs full ablations. Supply --full-training after reviewing the CPU estimate.\n")
            cmd+=["--epochs",str(args.epochs),"--seed",str(args.seed)]
        if i==14:
            import pandas as pd
            from src.project import parse_list
            known=set(json.loads((ROOT/"data/embeddings/drugs.json").read_text()))
            pos=pd.read_csv(ROOT/"data/splits/controlled.csv")
            sample=next(g for g in pos[pos.split.eq("train") & pos.label.eq(1)].DrugBankID.map(parse_list) if set(g)<=known and len(set(g))>=2)
            cmd+=sorted(set(sample))
        signature=[code_hash,fingerprint([ROOT/f"phase{i}.py"]),cmd[1:]]
        files=phase_files(patterns)
        previous=progress.get(str(i),{})
        if args.resume and previous.get("signature")==signature and files and previous.get("outputs")==fingerprint(files):
            print(f"Phase {i} verified from cache",flush=True)
            continue
        progress[str(i)]=dict(state="running",signature=signature)
        write_json(path,progress)
        try:
            subprocess.run(cmd,cwd=ROOT,check=True)
            files=phase_files(patterns)
            if patterns and not files:
                raise FileNotFoundError(f"Phase {i} completed without expected outputs {patterns}")
        except (subprocess.CalledProcessError,OSError) as exc:
            progress[str(i)]["state"]="failed"
            progress[str(i)]["error"]=str(exc)
            write_json(path,progress)
            raise
        progress[str(i)].update(state="completed",outputs=fingerprint(files))
        write_json(path,progress)


if __name__=="__main__":
    main()
