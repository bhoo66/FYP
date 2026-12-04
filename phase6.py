"""Check all baseline logits, gradients and parameter counts on real training rows."""
import torch
from src.graph_builder import dataset,query
from src.train import MODELS,build
from src.project import ROOT,write_json


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    d=dataset()
    rows=d.rows[d.rows.split=="train"].sample(8,random_state=42)
    q,e=query(rows,"cpu")
    report={}
    for name in MODELS:
        model=build(name,d)
        logits=model(d,q,e)
        torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(rows.label.tolist(),dtype=torch.float32)).backward()
        if logits.shape!=(8,) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError(f"Invalid outputs or gradients in {name}")
        report[name]={"parameters":sum(p.numel() for p in model.parameters()),"logit_shape":list(logits.shape)}
    write_json(ROOT/"reports/phase6.json",report)
    print(report)


if __name__=="__main__":
    main()
