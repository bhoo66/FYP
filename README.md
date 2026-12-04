# Explainable higher-order drug–drug interaction prediction

Use the pinned HODDI v1 release to score a **drug combination and a candidate adverse event**. A positive is a report association. A sampled negative is a weak label. The scores have no external clinical calibration and must never guide medication decisions.

## Local setup

Work from the `hoddi` directory. The existing `.venv` uses Python 3.11.9 and the installed scientific Python libraries on this machine. From the project folder, use the interpreter directly to avoid PowerShell activation policies. For a fresh environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install jupyterlab ipykernel
.\.venv\Scripts\python.exe -m ipykernel install --user --name hoddi --display-name "Python 3 (hoddi)"
```

In VS Code select this kernel for `phase2.ipynb` through `phase16.ipynb`. Each notebook explains the task and reads the real local artifacts. The scripts perform the computation. CPU is the default. The measured 2 GiB GT 710 was not used. The most expensive operations cache model files, embeddings and optimizer state.

## Current evidence

- All six official CSVs passed published Git LFS size and SHA-256 checks. There are **111,072 rows per class**. The same merged-object hashes appear in the original upload commit. Reapplying the published filter to this release yields **21,648 pairs**. The paper reports 21,503. Counting distinct drugs before filtering yields 22,081. The missing paper-era intermediate prevents attributing the remaining difference to a specific processing change. [Original upload](https://github.com/TIML-Group/HODDI/tree/8d4368902f7258c072b125af1daf818544c82ec2) · [Paper](https://arxiv.org/abs/2502.06274v1)
- In the full data, the two classes share 2,501 drug IDs, 3,950 CUIs and zero identical canonical association keys. Report IDs can still cross quarters. The controlled splits remove later overlapping report pairs. Of 12,298 unique drug tokens, 980 lacked a mapped SMILES string and 9 structures failed RDKit parsing. The feature cache contains 11,309 drug vectors and 7,350 CUI vectors.
- Controlled molecular coverage leaves 29,580 training, 5,436 validation and 5,649 test rows. All six core model variants passed real gradient and optimizer checks. Smoke predictions are kept under separate checkpoint directories.
- A logistic regression trained on frequency and combination-size features achieved validation ROC-AUC 0.9572 and AP 0.9576. Its frequency table and logistic fit use disjoint training-report groups. This measures sampling bias on the original artificial negatives. It is a different validation task and population from the paper’s test table.
- The complete-trial status, including items awaiting training approval, is in [PROGRESS.md](PROGRESS.md). The generated [research report](reports/research_report.md) uses only available outputs.

## Data dictionary

The manifest supplies each file's immutable download URL, expected size and SHA-256. Phase 2 caches verified objects in `data/raw`. Both class files use six fields. `report_id` is the FAERS report identifier (sampled negatives add an n suffix), `row_index` links the released pair, `time` is the quarter, `SE_above_0.9` is a CUI, `DrugBankID` contains a serialized list, and `hyperedge_label` is 1 or −1. The binary training label is 1 or 0. Never feed the report ID, pair index or class into the feature encoder. The first pair is report 11809573 in 2015Q4. Its original list has seven entries and six distinct drugs. [Source manifest](configs/v1_sources.json)

| Dictionary | Fields and use |
|---|---|
| DrugBankID2SMILES | `drugbank_id` is the join key, and `smiles` the molecular string. Nonempty entries supplement the primary structure table. |
| Drugbank_ID_SMILE_all_structure links | `DrugBank ID` joins structures and records. `Name` supplies the display name. `CAS Number` identifies the registered substance, `Drug Groups` lists database classifications, `SMILES`, `InChI` and `InChIKey` represent or identify a structure, and `Formula` gives its composition. KEGG Compound ID, KEGG Drug ID, PubChem Compound ID, PubChem Substance ID, ChEBI ID, ChEMBL ID, HET ID, ChemSpider ID and BindingDB ID are external cross-references. |
| SE_similarity_2014Q3_2024Q3 | Source event text, recommended term, corresponding UMLS CUI and cosine similarity document term normalization. Similarity measures text matching. |
| Side_effects_unique | `umls_cui_from_meddra`, `side_effect_name`, and columns 0–767 carry the stable key, event label and released SapBERT coordinates. |

The Phase 2 notebook displays all columns, inferred storage types, missing counts, exact row duplicates and the first five real records of each file. Git LFS pointers or HTML returned by a proxy fail the hash check. For raw reconstruction, obtain DrugBank XML and UMLS/MedDRA access through the relevant providers. This pipeline uses the published derived tables.

## Commands and outputs

Run from this directory. In the commands below, `$python` points to the project interpreter.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python phase2.py
& $python phase3.py
& $python phase4.py --batch-size 16 --length 32 --threads 6
& $python phase5.py
& $python phase6.py
& $python phase7.py --smoke
& $python phase8.py
& $python phase9.py
& $python phase10.py
& $python -m unittest discover -s tests -v
```

| Phase | Output and verification |
|---|---|
| 2 | `data/raw` and `reports/phase2.json` contain file metadata and actual records. |
| 3 | `data/processed/subset1.csv`, `data/splits`, `outputs/figures/eda` and `reports/phase3.json` record every split and the counts before molecular exclusion. |
| 4 | `data/embeddings` contains ordered IDs and arrays. The verified checkpoint is `seyonec/PubChem10M_SMILES_BPE_450k`, revision `c18fccd09b3326bf2d4633412c256d7db872156d`. It is a six-layer RoBERTa masked LM with hidden width 768. Its pooler weights are unused because the released helper averages final token states, including padding. Block caching permits resuming interrupted runs. The default cache uses 32 positions; the appendix reports 256 and the released MLP pads per report. Different lengths produce different caches. Rerun all dependent modeling phases after a feature change. |
| 5 | `data/processed/graph` holds an incidence CSR matrix, edge array archive, hyperedge IDs and a diagram based on a real report. Node index meanings are the frozen order in the drug and event JSON files. |
| 6–8 | `reports/phase6.json`, `reports/smoke_controlled.json` and `reports/phase8.json` contain parameters, timings, gradient and event-sensitivity checks. |
| 9–10 | Packed radius-2 Morgan fingerprints, three fusion modules, weak negatives, a fixed frequency-matched challenge set and the sampler collision audit. Failed replacements reduce the frequency and hybrid cohorts by eight negatives each. The challenge file retains the audited unknown-label conflict. |
| 11 | `outputs/explanations` contains deletion scores, integrated gradients, membership attention and completeness residual. Only the `selected` directory belongs to a full validation-selected model. |
| 12–14 | Full selection writes `checkpoints/best_enhanced_model.pt`. Phase 13 evaluates frozen checkpoints, and Phase 14 ranks events for names or IDs. |
| 15–16 | Six Streamlit pages and `reports/research_report.md`. |

### Full experiments

The CPU smoke report measured roughly **22 training minutes for 20 epochs each across six controlled models**, excluding validation and I/O. The 16 feature/sampler configurations, alternate protocols and further seeds increase that budget. Full experiments use one seed by default. Each epoch saves optimizer, scheduler, CPU RNG and weights. Repeating the same configuration resumes it. Save separate runs for alternative seeds. The controlled runs support the documented CPU reproducibility settings.

```powershell
& $python phase7.py --protocol controlled --epochs 20 --seed 42
& $python phase7.py --protocol source_quarters --epochs 20 --seed 42
& $python phase7.py --protocol chronological --model event --epochs 20 --seed 42
& $python phase12.py --epochs 20 --seed 42
& $python phase13.py
& $python phase11.py
& $python phase14.py DB00244 DB00331 DB15566 --top 10
& $python phase14.py DB00244 DB00331 DB15566 --event C0221743
& $python phase15.py
& $python phase16.py
& $python -m streamlit run app.py
```

To continue the common baseline, ablations and downstream analysis in one command after budgeting the full runs:

```powershell
& $python run_pipeline.py --phases 7,12,13,11,14-16 --full-training --epochs 20 --resume
```

For preparation and smoke tests, use `run_pipeline.py --phases 2-11 --resume`. Phase 11 uses the event smoke checkpoint when no selected model exists, and writes it to a separate explanation folder. The app rejects smoke checkpoints. If either final checkpoint or a required upstream file is missing, run the generating phase. The runner records errors and artifact hashes in `reports/pipeline_progress.json`. Budgeted protocols and seeds run separately to keep their outputs identifiable.

## Models and protocols

| Model | Representation and readout |
|---|---|
| MLP | Per-report mean molecular vector and candidate CUI vector, each 768→64. Concatenate and apply 128→32→1 with ReLU. Default dropout is zero as in the released MLP. |
| GCN | Three relation types, GraphConv 768→128→128 with leaky ReLU and final normalization. The controlled head pools drug endpoints, joins the candidate node, and produces two logits. |
| GAT | Relation-specific additive attention, 768→128→64. The released heterogeneous GAT uses one head per relation. The controlled head scores complete reports. |
| HyGNN | Quantized XOR of drug features, projected edge features and alternating two-head node/edge attention before the multi-head hypergraph convolution. Controlled message passing uses only training positives. |
| HGNN-SA | Project train-positive incidence and molecular features to 32 channels each, concatenate, then use 3 attentive hypergraph heads of width 32. Sum final drug embeddings and map to two logits. The source-style query branch ignores the candidate CUI. The controlled version uses training-positive context for encoding. |
| Event-conditioned / EF-HGNN | Molecular skip connection, mean drug-set aggregation and a learned event projection feed a nonlinear association decoder. Trainable concatenation or gated Morgan fusion and alternative negative samples are empirical choices. A validation winner may retain the simple event model. |

The HGNN widths and learning rates are assumptions where the original config is missing. Controlled report-level models train with BCE on one logit or the difference of two logits, validation-loss scheduling and early stopping. The score threshold is 0.5. The common maximum of 20 epochs offers a CPU budget comparison. The appendix allows up to 500 epochs for MLP/GCN/GAT. Controlled GNNs use SapBERT CUI-based features; the original graph code encodes rows of CUI strings using general BERT. The original HODDI MLP uses one hidden classifier layer of width 32 following the two separate 64-dimensional projections.

### Historical replay

`source_quarters` is a **sensitivity experiment** using the original quarter lists, common feature cache and supported-report eligibility. It cannot establish the Table 7 reproduction. The historical replay is a separate executable using the pinned scripts, their class-specific feature handling, edge-level GNN evaluation and original transductive context. Its legacy data layout resides entirely under `data/reference_replay`. [Authors’ code](https://github.com/TIML-Group/HODDI/tree/700d0dafc74810fae3d06b1871b20a0f1df60646)

```powershell
& $python prepare_reference.py
foreach ($model in 'MLP','GCN','GAT','HyGNN','HGNN-SA') {
    & $python reference_replay.py $model --check
}
# Example full historical run after budgeting for the original dense implementation
& $python reference_replay.py HGNN-SA --epochs 20
```

The wrapper verifies source blob IDs and adapts paths, optional imports and CPU cleanup. HGNN uses explicit assumptions for the missing config. The source graph runners need the public `bert-base-uncased` weights in addition to the molecular checkpoint. Original MLP feature generation performs report-level pooling and can be expensive. All five source entry points were **compile-checked**. Full-run equivalence and historical test scores remain unverified. Historical logs/output are isolated from model selection. Faithful archived code can consult held-out topology, and its HyGNN branch accesses labeled held-out positives. This branch is exclusively for retrospective comparison. Keep it out of deployment and controlled experiments. The dense original HGNN runner can exceed 16 GiB; monitor peak memory before attempting a full historical run.

## Analysis and interpretation

The negative samplers draw replacements from training drugs, exclude all known positive keys from training quarters and preserve the query event. The shortlist size is 96 and frequency bins are powers of two. Similarity uses Tanimoto distance ordering (highest similarity first). The frequency probe is separate from the deep models. All controlled variants see the same original and matched test cohorts at evaluation. Graphs, thresholds and candidate choices must not be tuned after viewing test outputs.

Ranking uses the CUIs present on supported training positives. Hits@10, recall@10, MRR and NDCG@10 compare to observed test reports grouped by combination. Unknown associations make these incomplete relevance judgments. Two-drug deletions stop at the cohort boundary. Integrated gradients uses a zero-feature reference for the queried molecule(s) and event with fixed training topology. A fingerprint bit can encode more than one environment. See the [research report](reports/research_report.md) for prior work and the distinction between attribution, association and causation.
