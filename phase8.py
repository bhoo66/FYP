"""Check event dependence, set invariance, variable size and split independence."""
import torch
import pandas as pd
from src.graph_builder import dataset,query
from src.train import build
from src.project import ROOT,write_json


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    d=dataset()
    rows=d.pos[d.pos.members.map(len)==3].iloc[:1]
    e0=int(rows.iloc[0].event)
    e1=int(d.pos[d.pos.event!=e0].iloc[0].event)
    q,e=query(rows,"cpu")
    with torch.no_grad():
        base=build("HGNN-SA",d,True).eval()
        if not torch.equal(base(d,q,e),base(d,q,torch.tensor([e1]))):
            raise AssertionError("Unexpected event input on released branch")
    model=build("event",d).eval()
    first=model(d,q,e)
    second=model(d,q,torch.tensor([e1]))
    perm=model(d,q.flip(1),e)
    torch.testing.assert_close(first,perm)
    gradient=torch.autograd.grad(first.sum(),model.event.weight)[0]
    if torch.allclose(first,second) or gradient.abs().sum()==0:
        raise AssertionError("Event feature path failed")
    lengths=set()
    for n in (2,3,4):
        rows=d.pos[d.pos.members.map(len)==n].iloc[:1]
        q,e=query(rows,"cpu")
        if model(d,q,e).numel()==1:
            lengths.add(n)
    train=set(d.pos.parent)
    held=set(d.rows[d.rows.split!="train"].parent)
    assert train.isdisjoint(held) and lengths=={2,3,4}
    write_json(ROOT/"reports/phase8.json",dict(released_event_invariant=True,conditioned_event_sensitive=True,
        order_invariant=True,tested_lengths=sorted(lengths),context_parent_overlap=len(train&held),
        event_parameter_gradient_l1=gradient.abs().sum().item(),kind="architecture checks before benchmark training"))
    print("Event conditioning, ordering, variable size and training provenance verified.")


if __name__=="__main__":
    main()
