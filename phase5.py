"""Build sparse training context and illustrate an actual positive training hyperedge."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import save_npz

from src.graph_builder import dataset, DD, DE
from src.hypergraph_builder import incidence
from src.project import ROOT, write_json


def main():
    d=dataset()
    out=ROOT/"data/processed/graph"
    out.mkdir(parents=True,exist_ok=True)
    H=incidence(d.pos.members,len(d.drug_ids))
    save_npz(out/"training_incidence.npz",H)
    np.savez_compressed(out/"training_edges.npz",drug_drug=d.graph[DD].numpy(),drug_event=d.graph[DE].numpy())
    d.pos[["row_index","report_id","cui","event","label"]].to_csv(out/"hyperedges.csv",index=False)
    row=d.pos[d.pos.members.map(len)==3].iloc[0]
    names=[d.drug_ids[i] for i in row.members]
    x=d.x[list(row.members),0].numpy()
    fig,axes=plt.subplots(1,4,figsize=(14,3.8))
    coords=np.array([[0,0],[1,0],[.5,.9]])
    for ax,title in zip(axes[:2],("Pairwise clique","One hyperedge"),strict=True):
        for i,(a,b) in enumerate(coords):
            ax.text(a,b,names[i],ha="center",bbox=dict(boxstyle="round",fc="white"))
        if title=="Pairwise clique":
            route=coords[[0,1,2,0]]
            ax.plot(route[:,0],route[:,1],zorder=0)
        else:
            for a,b in coords:
                ax.plot([a,.5],[b,.35],color="teal",zorder=0)
            ax.text(.5,.35,row.cui,ha="center",bbox=dict(fc="lightcyan"))
        ax.set(xlim=(-.3,1.3),ylim=(-.2,1.1),title=title)
        ax.axis("off")
        ax.set_title(title)
    axes[2].imshow(np.ones((3,1)),vmin=0,vmax=1,cmap="Blues")
    axes[2].set(yticks=range(3),yticklabels=names,xticks=[0],xticklabels=[row.cui],title="Incidence")
    axes[3].bar(["A","B","C","edge"],[*x,x.mean()],color=["steelblue"]*3+["teal"])
    axes[3].axhline(x.mean(),color="teal",linestyle=":")
    axes[3].set(title="Node to edge mean",ylabel="Embedding coordinate 0")
    fig.suptitle(f"Training report {row.report_id}")
    fig.tight_layout()
    fig.savefig(out/"graph_example.png",dpi=170)
    plt.close(fig)
    report=dict(nodes=len(d.drug_ids),training_positive_edges=H.shape[1],memberships=H.nnz,
        drug_drug_arcs=d.graph[DD].shape[1],drug_event_arcs=d.graph[DE].shape[1],
        sample_counts=d.rows.groupby(["split","label"]).size().unstack().to_dict(),
        example=dict(report_id=row.report_id,cui=row.cui,drug_ids=names,node_feature=x.tolist(),
                     edge_mean=float(x.mean()),single_edge_return=[float(x.mean())]*3))
    write_json(ROOT/"reports/phase5.json",report)
    print(report)


if __name__=="__main__":
    main()
