"""Render the research report from verified outputs, including pending-result statuses."""
import json
from pathlib import Path
import pandas as pd
from src.project import ROOT


def read(name):
    return json.loads((ROOT/"reports"/name).read_text(encoding="utf8"))


def main():
    d2,d3,d4,d5=[read(f"phase{i}.json") for i in (2,3,4,5)]
    neg=read("negative_sampling_analysis.json")
    results=ROOT/"outputs/results/model_comparison.csv"
    selected=ROOT/"reports/phase12.json"
    report=[
        "# Explainable Higher-Order Drug-Drug Interaction Prediction Using Molecular Feature Fusion and Enhanced Hypergraph Neural Networks",
        "## Abstract",
        f"We studied reported associations between drug combinations and adverse events using {d2['total_rows']:,} released HODDI v1 rows. Rebuilding the published cohort yielded {d3['subset1']['1']:,} positive rows. We evaluated whether a frequency-only validation probe could separate reported positives from artificial negatives. Its ROC-AUC was {neg['frequency_probe_validation']['roc_auc']:.4f}. This result motivates testing negative sampling explicitly before interpreting the scores of a hypergraph model.",
        "## Motivation, problem and objectives",
        "A combination can contain more than two drugs. Collapsing a report into pairs loses which drugs occurred together. The prediction target is a reported drug-set and event association. Objectives are to reproduce the benchmark, measure sampling shortcuts, test event conditioning and molecular fusion, and explain the trained model on held-out reports.",
        "## Literature and research gap",
        "Decagon already modeled specific polypharmacy events as relation types for drug pairs. Saifuddin and colleagues used molecular substructures, attention and hypergraphs for DDI prediction. HyHO-DDI is particularly close prior art: it combines molecular fingerprints, protein-target features and a FAERS-derived higher-order drug hypergraph for myopathy. These works limit any novelty claim based solely on using fingerprints, hypergraphs or attention. [Decagon](https://pmc.ncbi.nlm.nih.gov/articles/PMC6022705/) · [HyGNN](https://arxiv.org/abs/2206.12747) · [HyHO-DDI](https://pubmed.ncbi.nlm.nih.gov/42863777/)",
        "Wang et al. contributed HODDI, its event standardization, cohort construction and five-model comparison. The released hypergraph classifier consumes drug membership without a candidate event input. Our proposed experiment holds the combination fixed and varies its event embedding. Independent tests check that this reaches the classifier. The research question is whether conditioning, molecular fusion and harder training negatives improve generalization to the same held-out examples. The retrieved literature establishes prior work on several components. It does not establish priority for their combination. [HODDI v1](https://arxiv.org/abs/2502.06274v1) · [Released code](https://github.com/TIML-Group/HODDI/tree/700d0dafc74810fae3d06b1871b20a0f1df60646)",
        "## Data and preprocessing",
        f"The release has {d2['counts']['pos']:,} reported positive and {d2['counts']['neg']:,} sampled negative rows. Pair linkage uses original row index, quarter and parent report. Select positives with two to eight list entries, count CUIs within those positives, retain counts five through fifty, and take paired negatives. The local result exceeds the published 21,503 pairs by {d3['subset1']['1']-21503}. Original-commit and current v1 merged file payload hashes agree. Deduplicating IDs before filtering gives {d3['subset1_distinct_length_sensitivity']['1']:,} pairs. The public materials inspected do not resolve the historical cohort discrepancy.",
        "The controlled cohort uses training-only positive event frequencies and deduplicated membership sets. Repeated parents or association keys are excluded from later splits together with their matched pairs. Query rows with unusable molecular features are excluded from the shared modeling cohort. A chronological partition provides a separate future-period experiment.",
        "## Feature extraction and architecture",
        f"The molecular checkpoint uses {d4['architecture']} with a {d4['drug_shape'][1]}-dimensional last hidden layer. We obtained {d4['drug_shape'][0]:,} usable structures and loaded {d4['event_shape'][0]:,} CUI vectors. The HGNN helper's default 32-position fixed padding and unmasked mean give one reproducible cached representation per molecule. Appendix A.4 specifies length 256. The released MLP uses record-dependent padding and pooling. Features stored here are identified by model revision, input content and pooling configuration.",
        "Workflow: DrugBank IDs → molecular features → sparse training-positive incidence → attentive hypergraph convolution → pooled drug-set vector. In parallel, the candidate CUI selects a SapBERT vector. A learned decoder combines both representations and emits an association logit. See the real graph example in data/processed/graph/graph_example.png.",
        f"The common training graph has {d5['training_positive_edges']:,} positive hyperedges and {d5['memberships']:,} memberships. The reference unweighted convolution is X′ = D⁻¹ H B⁻¹ Hᵀ X Θ. In the event-conditioned model, h(S) is the mean node encoding for members of S, and score(S,c) = sigmoid(MLP([h(S), ReLU(W e_c + b)])). The historical drug-only HGNN uses sum readout and two logits; the difference of the logits gives an equivalent binary BCE parameterization.",
        "## Sampling and feature-fusion experiments",
        "Generate a weak negative by retaining the event, quarter, and combination size and replacing one drug with an eligible training drug. Draw up to 96 candidates per position. Chemical hardness sorts that shortlist by Morgan Tanimoto similarity. Frequency matching uses the floor of log2(training occurrence count). The hybrid applies both rules. Reject duplicate candidates and any association already observed as a positive in the training quarters. Audit conflicts with held-out positives after saving. The held-out labels never tune the sampler.",
        f"For hard, frequency and hybrid sampling, the observed post-generation held-out-positive collisions were {neg['hard']['held_positive_conflicts']}, {neg['frequency']['held_positive_conflicts']} and {neg['hybrid']['held_positive_conflicts']}. Candidate absence in a reporting database does not establish clinical safety. Fingerprints use radius 2 and 2,048 bits. The fusion study compares molecular embeddings, fingerprints, learned concatenation and a sigmoid gate against the same held-out records.",
        "## Explainability",
        "For a supported combination of at least three drugs, deletion measures the full score minus the score after removing a member with training context fixed. A two-drug deletion falls outside the cohort. Integrated gradients attributes the logit difference along a zero-feature reference path. The quadrature completeness residual is recorded. Fractional fingerprint paths have mathematical meaning in the network and need not correspond to a physical molecule. The separate attention display shows normalized membership weights. None of these establishes medical causation. [Integrated gradients](https://proceedings.mlr.press/v70/sundararajan17a.html)",
        "## Experimental setup, metrics and results",
        "Experiments use real quarter partitions and CPU training. The common controlled split follows the HGNN quarter list. Specify seed, effective optimizer settings and source versus controlled population for each result. ROC-AUC measures ranking between classes. Average precision weights precision by recall increments, while trapezoidal PR area interpolates between precision-recall points. Specificity, precision, recall, F1 and confusion counts use threshold 0.5. Candidate ranking uses training-positive CUIs, grouped reported positives per drug combination and K=10. Unreported candidates may be relevant.",
        "The published five-model values are stored in configs/paper_table7.csv. Architecture smoke tests cover real forward/backward passes, individual drug features and candidate-event sensitivity. A validation-only frequency probe scored "+str(round(neg["frequency_probe_validation"]["average_precision"],4))+" average precision. Smoke tests measure execution and throughput.",
        "## Model selection and comparative analysis",
        ("Validation-selected configuration: "+str(read("phase12.json")["selected"])) if selected.exists() else "Full feature and sampler selection is pending. No final EF-HGNN checkpoint has been selected.",
        pd.read_csv(results).to_csv(index=False) if results.exists() else "Held-out baseline comparisons, ablation effects, robustness and ranking results await trained checkpoints. No model performance gain has been demonstrated.",
        "## Limitations, future work and conclusion",
        "Spontaneous reporting introduces selection bias, confounding and unknown exposure denominators. Missing structures alter class coverage. The source GNNs and hypergraph branch use different prediction units and graph contexts. Some original hyperparameters and imports are unavailable. Source-quarter sensitivity runs must retain that label. Strong prospective claims require future-period and external evaluation, multiple seeds, and independent calibration. The demonstrated result so far is that a train-fitted frequency shortcut strongly distinguishes the published classes on validation. The scientific value of the proposed enhancements depends on their comparative results."
    ]
    (ROOT/"reports/research_report.md").write_text("\n\n".join(report)+"\n",encoding="utf8")
    print("Wrote research report using available verified results.")


if __name__=="__main__":
    main()
