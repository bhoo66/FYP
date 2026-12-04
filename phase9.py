"""Extract real radius-2 fingerprints and check each fusion path."""
import torch
from src.features.morgan import fingerprints
from src.graph_builder import dataset,query
from src.models.ef_hgnn import EFHGNN
from src.project import ROOT,write_json


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    bits=fingerprints()
    d=dataset()
    q,e=query(d.pos.iloc[:3],"cpu")
    shapes={}
    for mode in ("morgan","concat","gated"):
        model=EFHGNN(d,mode)
        logits=model(d,q,e)
        logits.sum().backward()
        if not torch.isfinite(model.fusion.morgan.weight.grad).all():
            raise ValueError("Non-finite Morgan gradients")
        shapes[mode]=list(logits.shape)
    write_json(ROOT/"reports/phase9.json",dict(radius=2,bits=2048,shape=list(bits.shape),
        mean_on_bits=float(bits.sum(axis=1).mean()),fusion_logit_shapes=shapes))
    print("Fingerprint shape",bits.shape,"fusion checks",shapes)


if __name__=="__main__":
    main()
