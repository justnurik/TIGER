# TIGER: Reproduction & Analysis on Amazon Beauty and Yambda-50M

Independent PyTorch / PyTorch Lightning reproduction of **TIGER** (*Recommender Systems with Generative Retrieval*, Rajput et al., NeurIPS 2023, [arXiv:2305.05065](https://arxiv.org/abs/2305.05065)) against properly trained sequential baselines, with ablations, paired bootstrap significance tests, global temporal split, catalog scaling benchmarks, and a large-scale evaluation on **Yambda-50M** (593k tracks).

- **Full Report:** [`report/report.pdf`](report/report.pdf)
- **Presentation Slides:** [`report/slides.pdf`](report/slides.pdf)
- **Raw Metrics & Ranks:** [`results/`](results/)

---

## Key Results

### 1. Amazon Beauty — Leave-One-Out (22,363 users · 12,101 items · 198,502 interactions)

| Model | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | Head N@10 | Tail N@10 |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | 0.0075 | 0.0041 | 0.0115 | 0.0055 | 0.0160 | 0.0000 |
| Markov Chain | 0.0515 | 0.0390 | 0.0669 | 0.0440 | 0.0852 | 0.0227 |
| **SASRec (`d=64, p=0.5`, full CE)** | **0.0653** | **0.0476** | **0.0901** | **0.0556** | **0.0978** | **0.0338** |
| **SASRec + Text (`d=64, p=0.6`)** | **0.0669** | **0.0473** | **0.0933** | **0.0559** | **0.0978** | **0.0343** |
| TIGER (Random IDs) | 0.0249 | 0.0172 | 0.0366 | 0.0210 | 0.0533 | 0.0044 |
| TIGER (Paper recipe: Adagrad 20k + Adafactor) | 0.0308 | 0.0210 | 0.0459 | 0.0259 | 0.0625 | 0.0070 |
| TIGER Base (RQ-VAE + T5, AdamW) | 0.0389 | 0.0265 | 0.0578 | 0.0326 | 0.0742 | 0.0111 |
| H1: RQ-KMeans tokenizer | 0.0428 | 0.0286 | 0.0645 | 0.0356 | 0.0810 | 0.0122 |
| H5: Decoder-only (4.96M params) | 0.0468 | 0.0319 | 0.0681 | 0.0387 | 0.0871 | 0.0138 |
| H2: Collaborative + Text tokenizer | 0.0496 | 0.0333 | 0.0749 | 0.0415 | 0.0856 | 0.0187 |
| *TIGER (reported in paper)* | *0.0454* | *0.0321* | *0.0648* | *0.0384* | — | — |
| *SASRec (reported in paper, from S3-Rec)* | *0.0387* | *0.0249* | *0.0605* | *0.0318* | — | — |

### 2. Amazon Beauty — Global Temporal Split (80/10/10 · 5,385 test users)

| Model | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | Tail N@10 |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.0052 | 0.0028 | 0.0085 | 0.0039 | 0.0000 |
| TIGER (Adagrad 20k + Adafactor) | 0.0089 | 0.0058 | 0.0136 | 0.0074 | 0.0018 |
| TIGER Base (AdamW) | 0.0171 | 0.0111 | 0.0282 | 0.0146 | 0.0058 |
| Markov Chain | 0.0266 | 0.0203 | 0.0355 | 0.0231 | 0.0182 |
| **SASRec (full CE)** | **0.0366** | **0.0266** | **0.0520** | **0.0315** | **0.0275** |
| **SASRec + Text** | **0.0375** | **0.0270** | **0.0548** | **0.0326** | **0.0282** |

### 3. Large Catalog: Yambda-50M (593,604 tracks · 4,567 test users · multi-target)

| Model | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | Total Params | Non-Emb Params |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | 0.0048 | 0.0207 | 0.0073 | 0.0176 | — | — |
| ItemKNN (cosine) | 0.0186 | 0.0613 | 0.0321 | 0.0597 | — | — |
| **TIGER (RQ-KMeans 3×256)** | **0.0451** | **0.1071** | **0.0615** | **0.0972** | **4.93M** | **4.46M** |
| **SASRec (4,096 negatives)** | **0.0448** | **0.1121** | **0.0663** | **0.1078** | **76.38M** | **0.40M** |
| Personal Popularity | 0.0774 | 0.2089 | 0.1209 | 0.1980 | — | — |

---

## Quick Start

### 1. Environment Setup

Requires Python 3.10+ and PyTorch with CUDA (CPU works for tests and small smoke runs).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify the installation with the test suite (leakage checks, metrics, causal masks, beam search vs. exact enumeration, CLI & Lightning smoke tests):

```bash
python -m pytest -q
```

### 2. Download Data

**Amazon Beauty (2014, 5-core)** — download into `data/raw/`:

```bash
mkdir -p data/raw
curl -L -o data/raw/reviews_Beauty_5.json.gz \
  https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz
curl -L -o data/raw/meta_Beauty.json.gz \
  https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz
```

**Yambda-50M (optional, for Section 3)** — download `flat/50m/listens.parquet` and `embeddings.parquet` from [yandex/yambda](https://huggingface.co/datasets/yandex/yambda) into `data/yambda/`:

```bash
python -c "
from huggingface_hub import hf_hub_download
for f in ['flat/50m/listens.parquet', 'embeddings.parquet']:
    hf_hub_download('yandex/yambda', f, repo_type='dataset', local_dir='data/yambda')
"
```

### 3. Run Experiments

All experiment groups are defined declaratively in `configs/*.yaml` and executed via `run.py`. Pass `--gpus 0` for a single GPU or `--gpus 0 1 --slots 2` for multi-GPU parallelism.

```bash
# 1. Preprocess Amazon Beauty, extract Sentence-T5 embeddings, and run heuristic baselines
python run.py --group beauty_prep --gpus 0 --slots 1

# 2. SASRec and SASRec + Text hyperparameter grids (LOO & Global Temporal)
python run.py --group beauty_sasrec --gpus 0 --slots 2

# 3. TIGER base, random IDs, H1 (RQ-KMeans), H2 (collab+text), H3 (pop collisions)
python run.py --group beauty_tiger --gpus 0 --slots 1

# 4. H5: Decoder-only generative retriever
python run.py --group beauty_h5 --gpus 0 --slots 1

# 5. Optional: literal paper training recipe (RQ-VAE 20k Adagrad + T5 Adafactor)
python run.py --group beauty_paper_exact --gpus 0 --slots 1

# 6. Catalog scaling benchmark (12k / 208k / 934k items)
python run.py --group scale_bench --gpus 0 --slots 1

# 7. Yambda-50M pipeline (prep, baselines, SASRec, TIGER)
python run.py --group yambda_50m --gpus 0 --slots 1
```

Completed outputs (`results/*.json`, `sids/*.npy`) are skipped automatically unless `--force` or `--override` is passed.

### 4. Inspect Tables & Bootstrap Comparisons

```bash
python -m tigerrec.cli table loo
python -m tigerrec.cli table temporal
python -m tigerrec.cli compare loo
```

### 5. Dry-Run & Smoke-Test Examples

```bash
# Print planned commands without running
python run.py --group beauty_tiger --dry-run

# Run a fast 2,000-step smoke test of base TIGER
python run.py --config configs/beauty_tiger.yaml \
  --only loo_tiger_base__lr0.0003 \
  --override steps=2000 eval_every=1000
```

---

## Repository Structure

| Path | Description |
|---|---|
| `configs/` | Declarative YAML experiment configs (`beauty_prep`, `beauty_sasrec`, `beauty_tiger`, `beauty_h5`, `beauty_paper_exact`, `scale_bench`, `yambda_50m`) |
| `run.py` | Multi-GPU experiment runner with grid expansion and CLI override support |
| `tigerrec/cli.py` | Unified CLI entry point (`python -m tigerrec.cli <command>`) |
| `tigerrec/data/` | `amazon.py` (Amazon 5-core LOO/temporal splits, Sentence-T5 embeddings), `yambda.py` (Yambda-50M leak-free temporal split) |
| `tigerrec/models/` | Pure PyTorch models: `baselines.py`, `sasrec.py`, `tokenizer.py` (RQ-VAE, RQ-KMeans, collision tokens), `tiger.py` (T5 + Trie beam search), `tiger_dec.py` (decoder-only) |
| `tigerrec/train/` | PyTorch Lightning training modules and config dataclasses (`sasrec.py`, `tiger.py`, `yambda.py`) |
| `tigerrec/eval/` | Full-catalog `metrics.py`, `table.py`, paired bootstrap `compare.py`, `inspect.py`, `scale_bench.py` |
| `tests/` | 29 unit & integration tests (data leakage, metrics, causal masks, exact vs. beam search, YAML CLI parsing, Lightning smoke) |
| `results/` | Saved JSON metrics, per-user `.npz` ranks, `compare_loo.json`, `scale.json` |
| `report/` | Final PDF report (`report.pdf`) and slides (`slides.pdf`) |
