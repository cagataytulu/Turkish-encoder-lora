# When Does LoRA Pay Off? Data Regime, Gradient Depth, and Placement in Fine-Tuning Turkish Encoders

[![DOI](https://zenodo.org/badge/github/1475915083.svg)](https://doi.org/10.5281/zenodo.24676934)

Code, configurations and results for the paper

> Ç. N. Tülü, "When Does LoRA Pay Off? Data Regime, Gradient Depth, and Placement in Fine-Tuning Turkish Encoders," *manuscript under review*, 2026.

We compare full fine-tuning with four LoRA placements at a matched parameter budget (attention, FFN, all linear layers, top third of layers) on two Turkish encoders — **BERTurk-uncased** (BERT-base) and **TabiBERT** (ModernBERT-base) — across seven Turkish classification tasks and eight data regimes (10 to 250 examples per class, plus full data). In total 1,022 training runs, evaluated with paired bootstrap, Holm correction, TOST equivalence tests and one pre-registered hypothesis test.

Main findings:

- In low-data regimes LoRA is almost never worse than full fine-tuning and often significantly better. With full data it is at least as good when tuned correctly; on BERTurk it is equivalent within ±1 pp on lexical tasks.
- Training time and memory are governed by **gradient depth**, not by the number of trainable parameters. All-linear LoRA is 16–29% *slower* than full fine-tuning; the same budget restricted to the top third of layers is 34–38% faster and uses ≈60% less memory.
- Attention-vs-FFN placement effects are small and do not transfer across architectures.
- About 27% of the BERTurk-uncased vocabulary was never seen in pre-training; the wrong tokenizer setting costs ≈1 pp and can inflate a placement effect up to 4×.

## Citation

The code and results of release v1.0.0, which correspond to the article, are archived at https://doi.org/10.5281/zenodo.24676935. The DOI 10.5281/zenodo.24676934 always resolves to the latest release.

## Repository structure

```
notebooks/
  perfTurk_main_v1.ipynb      main study (all phases, tables, figures)
  perfTurk_pilot_v1.ipynb     pilot study (5-fold CV on news; de-duplication, tokenizer ablation, step-budget control, mechanistic analysis)
configs/
  config_registry.json        LoRA target modules, ranks and budgets per model
  lr_choice.json              selected learning rate per model and configuration
data/
  cv_splits.json              fixed pilot folds (fold 0 test set = news test set in the main study)
  TurkishNewsDataset_dedup.csv  de-duplicated TTC-4900 (see "Data")
results/
  results.csv                 one row per run (1,022 runs): metrics, time, memory, storage
  paper_tables/               tables of the paper (CSV + LaTeX)
  *.csv                       bootstrap statistics, lexicality index, efficiency, tokenizer diagnostics
figures/                      figures of the paper (PDF, 600 dpi)
preregistration/
  preregistration_lexical_relational.md
```

## Installation

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
pip install -r requirements.txt
```

All experiments were run on Google Colab Pro with a single NVIDIA T4 (16 GB). Total compute for the main study is roughly 15–18 GPU hours.

## Data

| Task | Source | Obtained by |
|---|---|---|
| TrSST-2, TrCoLA, TrRTE, TrMRPC, TrQNLI | [TrGLUE](https://huggingface.co/datasets/turkish-nlp-suite/TrGLUE) | downloaded automatically (`load_dataset`) |
| MüşteriYorumları (5-class reviews) | [turkish-nlp-suite/MusteriYorumlari](https://huggingface.co/datasets/turkish-nlp-suite/MusteriYorumlari) | downloaded automatically |
| News (7 classes) | [TTC-4900](https://www.kaggle.com/savasy/ttc4900) | `data/TurkishNewsDataset_dedup.csv` |

TTC-4900 contains 680 duplicate rows (318 groups) and one text with conflicting labels; we removed them (4,900 → 4,537 documents). Results reported on TTC-4900 without de-duplication may be optimistic because of train/test leakage.

The de-duplicated file can be rebuilt from the original Kaggle file: place `TurkishNewsDataset.csv` in `data/` and run cells **1, 2 and 2b** of the pilot notebook (this also restores entity names that the original file joins with underscores). The fixed folds in `data/cv_splits.json` are produced by pilot cell **5** (`StratifiedKFold`, 5 folds, seed 42).

TrGLUE and MüşteriYorumları are released under CC BY-SA 4.0. Our cleaning (removal of training examples that overlap with dev/test, and internal duplicates) is deterministic and performed by cell **M2**.

## Reproducing the results

Open `notebooks/perfTurk_main_v1.ipynb` in Colab and set `BASE_DIR` in cell **M1** to the folder that contains this repository. Then run the cells in this order:

1. **M1 → M2 → M3 → M4 → M5** (setup, data, model builder, training core, job queue). After a disconnect only M1, M3, M4 and M5 need to be re-run.
2. The phase cells below. Every run appends one row to `results/results.csv`; the job queue skips finished runs, so phases can be resumed.

| Cell | Content | Runs | Produces (paper) |
|---|---|---|---|
| P0-2 | Dead-vocabulary diagnostic | – | Table 9, Fig. 7 |
| P0-3 | Module map and equal-budget ranks | – | Table 3, Fig. 2 |
| M5, P1-A, P1-B | Learning-rate selection, BERTurk | 80 | Table 4 |
| P2 | BERTurk data-regime curves | 420 | Fig. 3, Sec. IV-A/C |
| M6-C | BERTurk full data, efficiency, TOST | 60 | Tables 5–6, Fig. 4 |
| P4-LR, P4-LR2 | Learning-rate selection, TabiBERT | 60 | Table 4 |
| P4-RUN, P4-FULL2 | TabiBERT curves, lexicality tasks, full data | 276 | Fig. 3, Table 5b |
| M6-D | TabiBERT analysis, lexicality, stability | – | Table 7, Fig. 5 |
| PF-1 | Paper tables (CSV + LaTeX) | – | Tables 2, 3, 5, 5b, 8 |
| PF-2 | Paper figures (PDF, 600 dpi) | – | Figs. 2–5, 7 |

The pilot notebook (`perfTurk_pilot_v1.ipynb`) reproduces the following:

| Cell | Content | Produces (paper) |
|---|---|---|
| 2, 2b | Data cleaning and de-duplication of TTC-4900 | `data/TurkishNewsDataset_dedup.csv` |
| 3–5, 8 | 8 configurations × 4 regimes × 5 folds | Sec. III-I |
| 7, 7b | Inference-time module and layer ablation of all-linear LoRA | Table 7b, Fig. 6 |
| 9 | Step-budget control (150 vs 600 steps, k = 10) | Sec. V-B |
| 10 | Tokenizer ablation (accents stripped vs kept) | Sec. IV-E |
| 11 | Dead-vocabulary diagnostic (embedding norms, MLM mass) | Sec. IV-E |

Note: the pilot's main runs (cells 5 and 8) used `strip_accents=False`. Cells 10–11 later showed that this setting feeds untrained embeddings to BERTurk-uncased and costs ≈1 pp; the main study therefore uses the default tokenizer. Comparisons between configurations within the pilot are unaffected because all configurations share the same setting.

## Pre-registration

`preregistration/preregistration_lexical_relational.md` states the lexical/relational placement hypothesis, the per-task predictions and the decision rules. It was written before any run on the three confirmatory tasks (TrMRPC, TrQNLI, MüşteriYorumları); the outcome was appended below the original text without changing it. The document was not registered on a formal pre-registration platform.

## Use of AI tools

Claude (Anthropic) was used for writing the experimental code, generating figures, parts of the literature search, and drafting and translating the manuscript. The experiments were designed, executed and verified by the author, who checked all AI-generated output and takes full responsibility for it.

## Citation

See `CITATION.cff`. The citation will be updated after publication.

## License

Code: MIT License (see `LICENSE`). Result files and figures: CC BY 4.0. Datasets keep their original licenses.

## Contact

Çağatay Neftali Tülü — Adana Alparslan Türkeş Science and Technology University, Department of Software Engineering — ctulu@atu.edu.tr
