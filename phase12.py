"""Select the deployable model on validation loss across predeclared feature/sampler variants."""
import argparse
import json
import shutil
from src.project import ROOT,write_json
from src.train import parser,run


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--epochs",type=int,default=20)
    cli.add_argument("--seed",type=int,default=42)
    args=cli.parse_args()
    trials=[]
    # Compare all combinations on identical splits and training budgets.
    for model in ("event","morgan","concat","gated"):
        for sampler in ("original","frequency","hard","hybrid"):
            opts=parser().parse_args(["--model",model,"--sampler",sampler,"--epochs",str(args.epochs),"--seed",str(args.seed)])
            result=run(model,opts)
            folder=ROOT/result["checkpoint"]
            import torch
            latest=torch.load(folder/"latest.pt",map_location="cpu",weights_only=True)
            trials.append(dict(model=model,sampler=sampler,checkpoint=result["checkpoint"],val_loss=latest["best"]))
            write_json(ROOT/"reports/phase12_trials.json",trials)
    best=min(trials,key=lambda t:t["val_loss"])
    dest=ROOT/"checkpoints/best_enhanced_model.pt"
    tmp=dest.with_suffix(".tmp")
    shutil.copyfile(ROOT/best["checkpoint"]/"best.pt",tmp)
    tmp.replace(dest)
    write_json(ROOT/"reports/phase12.json",dict(selection="minimum saved validation BCE",selected=best,seed=args.seed,epochs=args.epochs,trials=trials))
    print("Selected",best)


if __name__=="__main__":
    main()
