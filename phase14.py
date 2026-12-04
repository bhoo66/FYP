import argparse
from src.predict import Predictor


if __name__=="__main__":
    p=argparse.ArgumentParser(description="Rank research associations for a drug combination.")
    p.add_argument("drugs",nargs="+")
    p.add_argument("--event")
    p.add_argument("--top",type=int,default=10)
    args=p.parse_args()
    engine=Predictor()
    ids=engine.drugs(args.drugs)
    print(engine.rank(ids,args.top).to_string(index=False))
    if args.event:
        print(args.event,engine.scores(ids,[engine.event(args.event)])[0])
