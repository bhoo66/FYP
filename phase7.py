"""Time real smoke runs, or train when explicitly invoked for a full experiment."""
from src.train import MODELS,parser,run
from src.project import ROOT,write_json


if __name__=="__main__":
    args=parser().parse_args()
    names=list(MODELS) if args.model=="all" else [args.model]
    results={}
    for name in names:
        if args.protocol=="source_quarters" and name=="event":
            continue
        results[name]=run(name,args)
        if args.smoke:
            write_json(ROOT/"reports"/f"smoke_{args.protocol}.json",results)
