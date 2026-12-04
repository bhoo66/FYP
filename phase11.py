import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.predict import Predictor,FINAL
from src.explainability import attention,removal,integrated_gradients
from src.project import ROOT,write_json


def explain(engine,ids,event,folder):
    folder.mkdir(parents=True,exist_ok=True)
    df=removal(engine,ids,event)
    df.to_csv(folder/"drug_removal.csv",index=False)
    attrs,residual=integrated_gradients(engine,ids,event)
    np.savez_compressed(folder/"integrated_gradients.npz",**attrs)
    features=[]
    for branch,values in attrs.items():
        for idx,row in enumerate(values):
            entity=engine.data.event_ids[event] if branch=="event" else engine.data.drug_ids[ids[idx]]
            for col in np.argsort(-np.abs(row))[:15]:
                features.append(dict(branch=branch,entity=entity,coordinate=int(col),attribution=float(row[col])))
    pd.DataFrame(features).to_csv(folder/"top_coordinates.csv",index=False)
    if "morgan" in attrs:
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        from src.project import molecules
        structures=molecules()
        generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
        environments=[]
        for i,node in enumerate(ids):
            drug=engine.data.drug_ids[node]
            mol=Chem.MolFromSmiles(structures[drug])
            info=rdFingerprintGenerator.AdditionalOutput()
            info.AllocateBitInfoMap()
            generator.GetFingerprint(mol,additionalOutput=info)
            for bit in np.argsort(-abs(attrs["morgan"][i]))[:15]:
                for atom,radius in info.GetBitInfoMap().get(int(bit),()):
                    bonds=Chem.FindAtomEnvironmentOfRadiusN(mol,radius,atom)
                    atoms={atom}
                    for bond in bonds:
                        pair=mol.GetBondWithIdx(bond)
                        atoms.update([pair.GetBeginAtomIdx(),pair.GetEndAtomIdx()])
                    environments.append(dict(drug=drug,bit=int(bit),center=atom,radius=radius,
                        substructure=Chem.MolFragmentToSmiles(mol,atomsToUse=sorted(atoms),bondsToUse=list(bonds)),
                        attribution=float(attrs["morgan"][i,bit])))
        pd.DataFrame(environments).to_csv(folder/"morgan_environments.csv",index=False)
    att=attention(engine,ids)
    att.to_csv(folder/"membership_attention.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    if df.change.notna().any():
        axes[0].bar(df.drug,df.change)
    axes[0].set(title="Drug removal",ylabel="Full score minus deletion score")
    axes[1].bar(attrs.keys(),[abs(x).sum() for x in attrs.values()])
    axes[1].set(title="Integrated gradients",ylabel="Absolute attribution sum")
    if len(att):
        att.groupby("drug").mean(numeric_only=True).filter(like="head_").plot.bar(ax=axes[2])
    axes[2].set(title="Training-edge attention",ylabel="Mean membership weight")
    fig.tight_layout()
    fig.savefig(folder/"explanation.png",dpi=170)
    plt.close(fig)
    score=engine.scores(ids,[event])[0]
    report=dict(cui=engine.data.event_ids[event],drugs=[engine.data.drug_ids[i] for i in ids],score=score,
                ig_completeness_residual=residual,order_repeat_difference=score-engine.scores(list(reversed(ids)),[event])[0],
                interpretation="Model response to a feature or membership change. Clinical causation is unestablished.")
    write_json(folder/"explanation.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke-checkpoint",type=str)
    a=p.parse_args()
    engine=Predictor(a.smoke_checkpoint or FINAL,allow_smoke=bool(a.smoke_checkpoint))
    r=engine.data.pos[engine.data.pos.members.map(len)==3].iloc[0]
    print(explain(engine,list(r.members),r.event,ROOT/"outputs/explanations"/("smoke" if a.smoke_checkpoint else "selected")))
