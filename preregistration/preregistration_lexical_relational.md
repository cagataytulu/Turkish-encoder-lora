# Pre-registration — lexical vs relational tasks and LoRA placement

Written: 2026-11-26 22:3x (Europe/Istanbul), BEFORE any transformer run on the confirmatory tasks.
Inputs available at writing time: Phase 2 results on news / TrSST-2 / TrCoLA / TrRTE (`main_v1_phase1_2_results.md`) and the lexicality index of all seven tasks (below). No BERTurk/TabiBERT run exists yet for TrMRPC, TrQNLI or MusteriYorumlari.

## Hypothesis (generated post hoc from Phase 2, tested here on new tasks)
H_lex: At a matched LoRA budget, the advantage of FFN-placed over attention-placed LoRA increases with how "lexical" a task is. Lexical tasks (solvable from word identities alone) favour FFN LoRA; relational tasks (requiring token-to-token or sentence-to-sentence relations) favour attention LoRA.

## Operational definition of lexicality (fixed)
- Unigram TF-IDF (min_df=2, sublinear tf, Turkish-aware lower-casing) + logistic regression (C=4, class_weight=balanced), word order ignored; train capped at 10k stratified examples; evaluated on the test split.
- Lexicality index = (BoW macro-F1 − 100/C) / (100 − 100/C), C = number of classes.

| Task | Group | Classes | BoW macro-F1 | Lexicality index |
|---|---|---|---|---|
| news | original | 7 | 90.29 | 0.887 |
| TrSST-2 | original | 2 | 77.03 | 0.541 |
| **MusteriYorumlari (reviews)** | confirmatory | 5 | 52.93 | **0.412** |
| TrRTE | original | 2 | 61.04 | 0.221 |
| **TrMRPC** | confirmatory | 2 | 56.18 | **0.124** |
| **TrQNLI** | confirmatory | 2 | 52.34 | **0.047** |
| TrCoLA | original | 2 | 30.57 | −0.389 |

Classification rule fixed in advance: index ≥ 0.40 -> lexical; index ≤ 0.25 -> relational.

## Confirmatory experiment (fixed)
- Model: `dbmdz/bert-base-turkish-uncased`, same preprocessing, budgets, LRs (attn 2e-4, FFN 2e-4) and training protocol as Phase 2 (min 300 steps / 3 epochs, batch 16, fp16).
- Configs: lora_attn_eq (r=18) and lora_ffn_eq (r=14) only.
- Tasks: TrMRPC, TrQNLI, MusteriYorumlari (5-class star rating). Official train/validation/test; validation unused.
- k ∈ {35, 50, 75, 100} samples per class (nested subsets); seeds 0–4 (5 seeds). 120 runs. Phase tag `p5_confirm`.
- Primary outcome per task: Δ = mean over k and seeds of [test macro-F1(FFN) − test macro-F1(attn)], in pp, with a 95% paired Poisson-bootstrap CI over test examples (B = 2000, same resamples for both configs).

## Predictions (fixed)
| Task | Index | Predicted sign of Δ | Expected magnitude |
|---|---|---|---|
| MusteriYorumlari | 0.412 | **> 0 (FFN better)** | small, ~+0.5 to +1 pp |
| TrMRPC | 0.124 | **< 0 (attention better)** | ~−1 to −3 pp |
| TrQNLI | 0.047 | **< 0 (attention better)** | ~−1 to −3 pp |

Secondary prediction: across all seven tasks, the Spearman correlation between the lexicality index and Δ (mean over k ∈ {35, 50, 75, 100}) is positive.

## Decision criteria (fixed)
- Per task: "confirmed" if the sign matches and the 95% CI excludes 0; "consistent" if the sign matches but the CI includes 0; "contradicted" if the sign is opposite and the CI excludes 0.
- Overall: H_lex is supported if all three signs match (chance 1/8) and at least two tasks are "confirmed"; partially supported if signs match for the two relational tasks only; not supported otherwise.
- Reviews sits closest to the threshold (0.412); a null result there would weaken, not falsify, H_lex on its own.
- All outcomes will be reported, including contradictions.

---

## OUTCOME (added 2026-11-27 after all 120 runs; text above unchanged)
| Task | Index | Predicted | Δ (pp) | 95% CI | Seeds in predicted direction | Verdict |
|---|---|---|---|---|---|---|
| TrMRPC | 0.124 | attn > FFN | −0.594 | [−1.249, +0.039] | 4/5 | consistent |
| TrQNLI | 0.047 | attn > FFN | −0.917 | [−1.073, −0.756] | 5/5 | **confirmed** |
| MusteriYorumlari | 0.412 | FFN > attn | +0.111 | [−0.102, +0.320] | 3/5 | consistent (≈ null) |
- Signs correct 3/3 (chance 1/8); confirmed 1/3.
- **Against the fixed criteria: the "supported" bar (3 signs + ≥2 confirmed) was NOT met.** The written criteria do not name the case "3 signs, 1 confirmed"; the analysis code labelled it "partially supported". We report it as **partial support / below the pre-registered threshold**, not as confirmation.
- Magnitudes were smaller than predicted: relational tasks −0.6 / −0.9 pp (predicted −1 to −3); reviews +0.1 (predicted +0.5 to +1).
- Secondary prediction met: Spearman ρ = 0.750 across 7 tasks, exact one-sided permutation p = 0.033. Caveat: 4 of the 7 tasks generated the hypothesis, so this test is not fully independent. Among the 3 new tasks alone the ordering is perfectly monotone (ρ = 1, but n = 3).

| Task | Lexicality | Δ FFN − attn (mean k 35–100) |
|---|---|---|
| news | 0.887 | +0.458 |
| TrSST-2 | 0.541 | +0.872 |
| MusteriYorumlari | 0.412 | +0.111 |
| TrRTE | 0.221 | −1.904 |
| TrMRPC | 0.124 | −0.594 |
| TrQNLI | 0.047 | −0.917 |
| TrCoLA | −0.389 | −1.903 |

### Interpretation for the paper
- The direction of the placement effect generalises to unseen tasks and is predicted by a model-free task property (lexicality), but the effect is small (typically ≤ 1 pp, at most ~2–3.5 pp at single k points on TrCoLA/TrRTE).
- Placement is therefore a second-order choice compared with (a) LoRA vs full FT in low data and (b) the efficiency differences driven by gradient depth.
- Files: `results/confirmatory_results.csv`, `results/lexicality_index.csv`.
