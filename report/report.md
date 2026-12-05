---
title: "Continual Learning on ESPset: Leakage-Free Split Protocols, Class-Imbalance Handling and a Full Benchmark"
subtitle: "Graduation Project: Multi-Paradigm AI Benchmarking for Anomaly Detection and Fault Diagnosis in ESPs (Continual Learning module)"
date: "December 2026"
---

# 1. Executive summary

This report continues the team's continual-learning (CL) work on ESPset and implements every split protocol in the supervisor's *Split Protocol Feasibility & Rules* table (P1 to P7). It adds two proposed protocols (P2R and P8). Every number comes from real training runs: 1,272 tuning runs on validation pumps, then about 5,000 test runs.

**Main findings**

1. **The split decides the score.** The same models lose up to 0.27 macro-F1 when they move from the leaky random split (P1) to splits that keep the test pump unseen (P2, P3, P4). For example, the joint LightGBM falls from 0.912 to 0.661. P1 is reported only as the leakage upper bound, as the rules require.
2. **Our best honest CL results beat the team's earlier CL results.** On leave-one-pump-out (P3), **iCaRL reaches macro-F1 0.679, balanced accuracy 0.838, and Misalignment recall 0.852**. SLDA, which stores no samples, reaches 0.667. The team's earlier best P3 CL score was iCaRL at 0.567. The gain comes from physics-informed spectrum features, per-method tuning on validation pumps only, and correct imbalance handling.
3. **Continual learners catch the rare fault far better than joint training.** Joint LightGBM, the classical reference, is trained on all classes at once and reaches the highest macro-F1 (0.697) and accuracy (89.9%) on P3. It still catches only 46% of Misalignment cases. iCaRL and SLDA catch 85 to 86% while learning the faults one stage at a time.
4. **Per-pump few-shot calibration (P7) is the largest honest gain.** Five labelled samples per class from the new pump raise the joint LightGBM to **macro-F1 0.782, 91.2% accuracy and 75% Misalignment recall**. They raise the Cumulative bound to 0.753 and SLDA, the best bounded-memory CL method, to 0.696.
5. **Parameter regularisation does not work here.** EWC, LwF and plain fine-tuning either never learn the new fault (with the settings chosen on validation pumps) or forget everything else (macro-F1 0.005 when forced to learn). The supervisor's Hard Rule outcome for these methods is the same as in the team's earlier report.

| Headline (P3 LOPO, pooled, mean ± std over 3 seeds) | Accuracy | Macro-F1 | Balanced acc. | Misalignment recall |
|---|---|---|---|---|
| Joint LightGBM, A+H features (non-incremental reference) | 0.899 | 0.697 ± 0.010 | 0.714 | 0.462 |
| **iCaRL, M = 200** (best CL) | 0.843 | **0.679 ± 0.013** | **0.838** | **0.852** |
| SLDA, no replay memory | 0.840 | 0.667 | 0.797 | 0.857 |
| Team's earlier CL best (iCaRL, from the team presentation) | n/a | 0.567 | n/a | 0.76 (GDumb, their best) |
| **P7: Joint LightGBM + 5-shot pump calibration** | **0.912** | **0.782** | 0.835 | 0.750 |
| **P7: SLDA + 5-shot pump calibration** (best CL) | 0.860 | 0.696 | 0.834 | 0.867 |

# 2. Data and problem

ESPset (Pellegrini et al., NINFA-UFES) has 6,032 vibration spectra from 11 electrical submersible pumps. Each spectrum has 12,103 order-normalised bins: bin 3003 is the running speed (1X) and bin 6006 is 2X. Each sample has one of 5 labels.

![ESPset samples per pump and class](../results/figures/fig_dataset.png){width=75%}

Three properties shape every decision in this report:

* **Imbalance (68.6 : 1).** Normal is 79.6% of samples and Misalignment is 1.2% (70 samples).
* **Misalignment exists on only two pumps** (pump 4 with 52 samples, pump 9 with 18). When a test fold holds one of them, the model learns Misalignment from the other pump alone.
* **Pump fingerprints.** Healthy pumps differ from each other, so a random split lets a model recognise the pump instead of the fault. That is the leakage that P1 measures.
* **No timestamps.** Sample order carries no time information (lag-1 autocorrelation is about 0, per the team's audit), so a temporal protocol (P6) cannot be built.

**Continual scenario (S1, kept from the team).** Faults arrive in three stages, and after each stage the model must recognise every class seen so far:

| Stage | New classes | Meaning |
|---|---|---|
| S0 | Normal, Unbalance, Faulty sensor | normal operation and common faults |
| S1 | Rubbing | a new fault type appears |
| S2 | Misalignment | the rarest fault appears last, with very few samples |

# 3. What changed compared with the team's earlier CL work

| Item | Earlier CL module | This work |
|---|---|---|
| Input | 7 provided features (tabular MLP) | 7 provided features **+ 38 physics-informed spectrum features** (harmonic peaks 0.5X to 4X, noise floors, 2X/1X ratios, sub-synchronous energy, spectral shape). Each feature is computed per sample, so feature extraction cannot leak. |
| Hyperparameters | one shared setting; the team found that tuning had found a "shortcut" | **each method tuned on the validation pumps only** (12 configurations × 4 P2 folds). The test pumps were never used for any choice. The frozen settings are in `results/frozen_config.json`. |
| Absent classes | – | recall and F1 of an absent class are **NaN**, never 0 or 1 (P3 rule). Macro scores average only over the classes present. |
| LOPO aggregation | per-fold mean | **pooled** predictions over the 11 folds (every class defined), plus per-fold NaN-masked tables |
| Methods | 22, from a 15-epoch MLP | 16 methods, including 3 new ones: **SLDA** (streaming LDA, no stored samples), **ER-CB-BFT** (class-balanced replay with balanced head fine-tuning, after EEIL) and **Replay-LGBM** (GDumb-style replay with a gradient-boosted tree learner) |
| Protocols | P1–P5, P7 code; P2 only in the leaderboard | P1–P5 and P7 all run, plus the proposed **P2R** and **P8** |
| Seeds | 1 (42) | 3 seeds (0, 1, 2) for every main protocol |

# 4. The split protocols, one by one

The rules below apply to every protocol except P1:

* **Pumps are the unit of splitting.** A pump in the test set never appears in training or validation. Every fold is checked in code by `check_no_leakage`.
* **Scalers are fitted on training rows only.** For CL methods they are fitted on stage S0 training rows, because later data does not exist yet at that point.
* **The validation pump is used only for tuning.** It is never trained on and never reported as a result.
* **Absent classes are masked.** Their metrics are NaN, never imputed.

![Train/validation/test pumps per fold for P2, P3 and P4](../results/figures/fig_split_design.png)

## P1: Stratified random 5-fold (leakage-prone reference only)

* **How:** all 6,032 rows are shuffled into 5 folds stratified by class. 10% of each training fold is held out as validation. Rows of the same pump end up in both train and test.
* **Why keep it:** it is the protocol most papers use, including the original ESPset paper. It measures **how much the pump leak inflates scores**, which is what the supervisor's rule requires.
* **Rule applied:** P1 is labelled as an upper bound in every table and never used to pick a method.
* **Result:** every method looks better on P1. Joint LightGBM gets 0.912 macro-F1 on P1, 0.661 on P2 and 0.697 on P3. The gap (about 0.2 to 0.25 macro-F1) is the size of the leak.

![Macro-F1 under P1 (leaky) versus the pump-isolated protocols](../results/figures/fig_leakage_gap.png)

## P2: Stratified group K-fold by pump (primary benchmark)

* **How:** the 11 pumps go into 4 fixed test groups. We kept the team's grouping for continuity:

| Fold | Test pumps | Validation pump | Test classes |
|---|---|---|---|
| 0 | 0, **4** | 1 | all 5 (Misalignment from pump 4) |
| 1 | 6, 8, **9** | 2 | all 5 (Misalignment from pump 9) |
| 2 | 3, 5 | 1 | 4 (no Misalignment) |
| 3 | 1, 2, 7, 10 | 3 | 4 (no Misalignment) |

* **Hard rule:** pumps 4 and 9 sit in **different** test folds, so two folds test Misalignment and each of those folds trains on Misalignment from the other pump. The validation pump is the non-Misalignment training pump with the most classes, picked deterministically.
* **Result (3 seeds, pooled):** iCaRL 0.665 macro-F1 (Misalignment recall 0.83), Joint LightGBM 0.661 (Misalignment recall 0.47), GDumb 0.620, Replay-LGBM 0.618, SLDA 0.606.

## P2R (proposed): repeated constrained group K-fold

* **Why we added it:** P2 uses one fixed partition, so its result partly reflects that partition. P2R draws **5 random partitions** of the 11 pumps into 4 groups (sizes 3/3/3/2), always with pumps 4 and 9 in different groups. That gives 20 folds and shows how much the partition itself matters.
* **Result:** the spread across partitions is 0.02 to 0.05 macro-F1 (standard deviation). The ranking stays stable: Joint LightGBM 0.689, iCaRL 0.654, Replay-LGBM 0.652, SLDA 0.622. P2 numbers should therefore be read with about ±0.03 uncertainty from the choice of partition.

![P2R spread across random pump partitions](../results/figures/fig_p2r_spread.png)

## P3: Leave-one-pump-out (LOPO), with strict masking

* **How:** 11 folds; each pump is the test set once, one other pump is the validation pump, and the remaining 9 pumps train.
* **Hard rule:** 9 of the 11 pumps have no Misalignment, and several also lack Rubbing or Faulty sensor. Their recall for those classes is 0/0, which is undefined. It is **stored as NaN** and shown as "NaN (absent)" in `lopo_per_pump.md`, never as 0.0 or 1.0. Fold-level macro scores average only over the classes that pump actually has. The headline P3 numbers pool the predictions of all 11 folds, so every class is defined.
* **Result:** see Section 6. Pump 10 is the hardest pump for every method (macro-F1 about 0.30 to 0.35), as the team had already found. Pumps 4 and 9 (P8) come next.

## P4: Leave-K-pumps-out, repeated (K = 3, 10 repeats)

* **How:** 10 random sets of 3 test pumps are drawn. A draw is accepted only if (a) the test set contains at least one Misalignment pump, (b) training keeps at least one Misalignment pump, and (c) the test set has at least 3 classes. That is the supervisor's rule that *every evaluation fold contains minority classes*. The test sets are listed in `results/tables/splits_summary.md`.
* **Why:** less training data (7 training pumps) and harder, more varied test groups than LOPO.
* **Result:** the ranking is the same as P3, with scores about 0.03 lower. Joint LightGBM gets 0.674, SLDA 0.633, Replay-LGBM 0.617 and iCaRL 0.601.

## P5: Low-data fractions (10%, 25%, 50%)

* **How:** the P2 folds are used, but only 10%, 25% or 50% of every (training pump, class) cell is kept, with at least 1 sample per cell. The test pumps are unchanged.
* **Why:** it tests how sensitive each method is to having few examples.
* **Result:** the memory-based CL methods degrade the least. With 10% of the data, **GDumb (0.616), iCaRL (0.604) and Replay-LGBM (0.589) beat the joint MLP (0.444) and match Joint LightGBM (0.575)**. EWC and LwF fall to 0.28–0.34.

![P5 low-data fractions](../results/figures/fig_p5_lowdata.png){width=75%}

## P6: Temporal protocol (dropped)

ESPset has no timestamps and its sample order shows no serial autocorrelation. A "past → future" split would therefore just be another random split, with the same leak as P1. As the rules say, **P6 is invalid and was not run.**

## P7: Per-pump few-shot calibration

* **How:** P7 starts from LOPO. For the held-out pump, K = 5 labelled samples per class present on that pump form a **calibration set**. A class with 10 or fewer samples gives at most half of them. The rest of the pump is the test set. Calibration and test rows never overlap, and all three modes below are scored on the same test rows.
* **Modes:**
  1. *none*: no adaptation (P3 on the reduced test set);
  2. *pbn*: **pump-baseline normalisation** (proposed). Every pump's features are shifted by the median of that pump's own Normal samples: training pumps use their Normal training rows, and the new pump uses only its 5 Normal calibration samples. This removes the pump fingerprint;
  3. *pbn + few-shot*: pbn, then the model is updated with the calibration samples. Prototype and SLDA methods add them to their class statistics, tree and GDumb models refit on memory plus calibration, and neural models fine-tune their head.
* **Why:** in the field, a newly commissioned pump runs healthy first, and a technician can label a handful of events. P7 measures what that small effort buys.
* **Result:** see Section 6.6. It is the largest honest improvement in the study.

## P8 (proposed): Leave-one-Misalignment-pump-out

* **What:** the two LOPO folds that test pump 4 and pump 9, reported on their own.
* **Why:** it answers directly whether Misalignment learned on one pump transfers to the other.
* **Result:** it transfers well for the CL prototype methods (Misalignment recall **SLDA 0.857, iCaRL 0.852, Replay-LGBM 0.795**) and poorly for joint training (Joint LightGBM 0.462, joint MLP 0.210). These two pumps are hard overall, though: macro-F1 is 0.50 to 0.60 because they also contain hard Rubbing and Faulty-sensor samples.

# 5. Methods and class-imbalance handling

All neural methods share one backbone: an MLP with 2 × 128 units, BatchNorm and dropout 0.1, trained with Adam (lr 1e-3). The memory budget is **M = 200 samples in total** for every replay method; a separate sweep tests other budgets. Logits of classes not yet seen are masked.

| Family | Method | Memory | Notes |
|---|---|---|---|
| Bounds | Joint (all classes at once), Cumulative (keeps all past data), Finetune (no protection) | – / all / 0 | references, not CL methods |
| Classical reference | **Joint-LGBM** | all data | LightGBM, class-weighted; corresponds to the team's XGBoost baseline |
| Replay | ER (reservoir), ER-CB (class-balanced memory), ER-ACE (Caccia 2022), ER-ACE-CB, DER++, GDumb | 200 | |
| Replay + balanced head (new) | **ER-CB-BFT** | 200 | balanced fine-tuning of the classifier head after each stage (after EEIL, Castro 2018) |
| Replay + prototypes | **iCaRL** | 200 | herding exemplars, distillation, nearest-mean-of-exemplars |
| Statistics only (new) | **SLDA** (Hayes & Kanan 2020) | 0 samples (means + one covariance) | exact streaming update, equal class priors |
| Replay + trees (new) | **Replay-LGBM** | 200 | GDumb principle with LightGBM |
| Regularisation | EWC (online), LwF | 0 | |

**Imbalance strategies.** The loss choices are plain CE, inverse-frequency weighted CE, focal loss (γ = 2, weighted) and **balanced softmax** (logit adjustment). The data-level choices are class-balanced memory and balanced head fine-tuning. The model-level choices are nearest-class-mean and LDA with equal priors. Trees use class-balanced sample weights. The loss was one of the tuned hyperparameters, chosen on validation pumps only. Section 6.8 then compares all losses on P3 with everything else fixed.

**Metrics.** Accuracy is reported as asked, but never alone: macro-F1 is the primary metric, alongside balanced accuracy, Normal false-alarm rate, per-class recall (NaN when absent), BWT, forgetting and average incremental accuracy from the R matrix (R[i,j] is recall on stage j's classes after training stage i).

**Tuning protocol.** For each method, 12 configurations (min. steps per stage ∈ {0, 300} × epochs ∈ {10, 30} × loss ∈ {CE, WCE, balanced softmax}) were scored by macro-F1 on the P2 **validation pumps**. A/B features were compared the same way, and A+H won for 15 of 16 methods. The best configuration per method was frozen before any test run.

# 6. Results

## 6.1 P3 leave-one-pump-out (headline)

| Method | Acc | Macro-F1 | Bal. acc | Normal FPR | Rubbing rec. | Misalign. rec. | BWT | Forgetting |
|---|---|---|---|---|---|---|---|---|
| Joint-LGBM (ref.) | 0.899 | **0.697** ± 0.010 | 0.714 | 0.066 | 0.471 | 0.462 | n/a | n/a |
| Joint MLP (bound) | 0.904 | 0.662 ± 0.005 | 0.633 | 0.037 | 0.320 | 0.210 | n/a | n/a |
| Cumulative (bound) | 0.893 | 0.636 ± 0.033 | 0.613 | 0.048 | 0.326 | 0.171 | −0.015 | 0.037 |
| **iCaRL** | 0.843 | **0.679** ± 0.013 | **0.838** | 0.161 | 0.667 | 0.852 | +0.012 | **0.022** |
| **SLDA** | 0.840 | 0.667 | 0.797 | 0.149 | **0.807** | **0.857** | −0.039 | 0.040 |
| GDumb | 0.790 | 0.628 ± 0.017 | 0.790 | 0.218 | 0.741 | 0.767 | −0.027 | 0.045 |
| Replay-LGBM | 0.816 | 0.625 ± 0.035 | 0.791 | 0.185 | 0.649 | 0.795 | −0.075 | 0.079 |
| ER-CB-BFT | 0.795 | 0.619 ± 0.015 | 0.765 | 0.201 | 0.769 | 0.648 | −0.035 | 0.080 |
| ER-ACE | 0.825 | 0.499 ± 0.051 | 0.530 | 0.110 | 0.441 | 0.000 | +0.059 | 0.114 |
| DER++ | 0.814 | 0.486 | 0.498 | 0.101 | 0.372 | 0.024 | −0.134 | 0.179 |
| ER (reservoir) | 0.465 | 0.407 | 0.356 | 0.512 | 0.255 | 0.152 | −0.396 | 0.419 |
| EWC | 0.761 | 0.409 | 0.523 | 0.204 | 0.009 | 0.005 | −0.046 | 0.054 |
| LwF | 0.715 | 0.379 | 0.457 | 0.235 | 0.026 | 0.010 | −0.102 | 0.111 |
| Finetune | 0.835 | 0.444 | 0.501 | 0.085 | 0.000 | 0.029 | −0.086 | 0.092 |

![P3: final-stage macro-F1 and rare-fault recall](../results/figures/fig_main_P3.png)

How to read this table: the joint methods have higher accuracy because they almost never raise a false alarm on Normal (FPR 4–7%), but they miss most Rubbing and Misalignment cases. The best CL methods trade about 10 points of Normal false alarms for catching **85% of Misalignment and 67–81% of Rubbing** on a pump they have never seen. Balanced accuracy, the mean recall over classes, captures this: 0.84 for iCaRL against 0.71 for Joint LightGBM.

![Overall quality versus rarest-fault detection (P3)](../results/figures/fig_pareto_P3.png){width=70%}

## 6.2 P2 primary benchmark and P4

The full tables are in `results/tables/leaderboard_P2.md` and `leaderboard_P4.md`. On P2: iCaRL 0.665, Joint LightGBM 0.661, GDumb 0.620, Replay-LGBM 0.618, Cumulative 0.618, SLDA 0.606. On P4: Joint LightGBM 0.674, SLDA 0.633, Replay-LGBM 0.617, iCaRL 0.601.

![R matrices on P2: Finetune forgets nothing because it never learns; ER forgets; iCaRL and Replay-LGBM keep every stage](../results/figures/fig_rmatrix_P2.png)

## 6.3 Per pump (P3, NaN-masked)

`results/tables/lopo_per_pump.md` lists every method × pump × class recall, with **NaN (absent)** wherever a class is missing. iCaRL scores 0.69–0.91 macro-F1 on 8 of 11 pumps. Pumps 4, 9 and 10 are the hard ones. Pump 10 has only 7 Unbalance samples and a healthy spectrum unlike any other pump.

## 6.4 Protocol comparison (leakage)

| Method | P1 (leaky) | P2 | P3 | P4 | P2R |
|---|---|---|---|---|---|
| Joint-LGBM | 0.912 | 0.661 | 0.697 | 0.674 | 0.689 |
| iCaRL | 0.694 | 0.665 | 0.679 | 0.601 | 0.654 |
| SLDA | 0.760 | 0.606 | 0.667 | 0.633 | 0.622 |
| Replay-LGBM | 0.755 | 0.618 | 0.625 | 0.617 | 0.652 |
| GDumb | 0.684 | 0.620 | 0.628 | 0.573 | 0.608 |
| Joint MLP | 0.866 | 0.596 | 0.662 | 0.583 | 0.630 |

Joint learners profit most from the leak: +0.21 to +0.27 for Joint LightGBM and the joint MLP. The CL learners profit less: +0.03 for iCaRL and +0.06 for GDumb, up to +0.15 for SLDA and Replay-LGBM. Small memories and class-balanced decision rules leave less room to memorise pump-specific Normal patterns.

## 6.5 Low data (P5)

See the P5 section and `p5_lowdata_macro_f1.md`. Memory-based CL is the most data-efficient family.

## 6.6 Per-pump calibration (P7)

| Method | none | pbn | pbn + few-shot | Acc (pbn + few-shot) | Misalign. rec. (pbn + few-shot) |
|---|---|---|---|---|---|
| Joint-LGBM | 0.675 | 0.667 | **0.782** | **0.912** | 0.750 |
| Cumulative | 0.614 | 0.638 | 0.753 | 0.868 | 0.783 |
| Joint MLP | 0.648 | 0.636 | 0.741 | 0.856 | 0.783 |
| **SLDA** | 0.653 | 0.693 | **0.696** | 0.860 | **0.867** |
| Replay-LGBM | 0.569 | 0.610 | 0.656 | 0.803 | 0.833 |
| GDumb | 0.619 | 0.554 | 0.645 | 0.783 | 0.800 |
| iCaRL | 0.669 | 0.609 | 0.614 | 0.762 | 0.850 |
| ER-CB-BFT | 0.622 | 0.572 | 0.606 | 0.745 | 0.767 |
| Finetune | 0.444 | 0.495 | 0.621 | 0.782 | 0.600 |

(The P7 test rows exclude the calibration rows, so the *none* column differs slightly from P3. This block ran with seed 0.)

* Few labelled samples from the new pump help almost every method. The joint learners gain about +0.11 macro-F1.
* Pump-baseline normalisation alone helps SLDA (+0.04), Replay-LGBM (+0.04) and Cumulative (+0.02). It **hurts** the nearest-mean methods iCaRL and GDumb, because their stored exemplars were normalised with full-pump medians while the new pump uses only 5 Normal samples. We report this as observed and did not tune it away.

![P7 per-pump calibration](../results/figures/fig_p7_calibration.png)

## 6.7 Memory budget (P3, seed 0)

| M | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|
| iCaRL | 0.671 | 0.674 | 0.679 | 0.681 | **0.700** |
| GDumb | 0.575 | 0.594 | 0.628 | **0.696** | 0.680 |
| Replay-LGBM | 0.583 | 0.596 | 0.625 | 0.665 | 0.667 |
| ER-CB-BFT | 0.532 | 0.609 | 0.619 | 0.662 | 0.656 |
| ER | 0.216 | 0.274 | 0.407 | 0.471 | 0.441 |

iCaRL is almost insensitive to the budget, so even 50 samples work. GDumb and Replay-LGBM need about 500 samples to reach the joint level. Reservoir ER stays poor even at M = 1000 because its memory follows the 80% Normal prior.

![Memory budget sweep](../results/figures/fig_buffer_sweep.png){width=75%}

## 6.8 Class-imbalance ablation (P3, seed 0, macro-F1 / Misalignment recall)

| Method | CE | weighted CE | focal | balanced softmax |
|---|---|---|---|---|
| iCaRL | 0.679 / 0.84 | 0.684 / 0.83 | 0.655 / 0.79 | **0.686 / 0.90** |
| GDumb | 0.632 / 0.76 | 0.632 / 0.81 | 0.640 / 0.76 | 0.621 / 0.80 |
| ER-CB-BFT | 0.651 / 0.56 | 0.633 / 0.61 | 0.652 / 0.67 | 0.639 / 0.63 |
| Joint MLP | 0.659 / 0.23 | 0.686 / 0.60 | 0.693 / 0.63 | 0.676 / 0.73 |
| Cumulative | 0.624 / 0.14 | 0.726 / 0.66 | 0.723 / 0.54 | 0.655 / 0.86 |

LightGBM: class weights on gives 0.693 / 0.47 and off gives 0.704 / 0.43, for the joint model.

* For joint and cumulative training, **every imbalance-aware loss beats plain CE** on rare-fault recall, by 0.3 to 0.7. The validation pumps contain no Misalignment, so tuning picked CE for those two bounds. This is a known blind spot of tuning on those pumps, and we did **not** switch to the better test-time choice afterwards, because that would be tuning on the test set.
* For replay and prototype CL methods the loss matters much less (±0.03). The balanced memory and the nearest-mean or LDA decision rule already handle the imbalance.

## 6.9 Feature ablation (P3, seed 0)

| Method | A (7 provided) | A+H (ours, frozen) | A+H+80 spectrum bins |
|---|---|---|---|
| SLDA | 0.543 | 0.667 | 0.681 |
| iCaRL | 0.590 | **0.684** | 0.610 |
| GDumb | 0.567 | 0.632 | 0.596 |
| Joint-LGBM | 0.728 | 0.693 | **0.752** |
| Joint MLP | 0.683 | 0.659 | 0.631 |

The physics-informed H features are what lift the CL methods: +0.09 for iCaRL and +0.12 for SLDA. Joint LightGBM on A alone reproduces the team's XGBoost number (0.727 in the team presentation), which confirms that the pipeline matches the team's classical results.

## 6.10 Sanity check: the "no-plasticity shortcut"

With the settings chosen on validation pumps, Finetune, EWC and LwF train very few steps on the single-class stages, so they **never learn the new faults** (Rubbing and Misalignment recall about 0). The team had flagged the same shortcut. When they are forced to learn each stage (300+ steps, CE), all three **collapse to macro-F1 0.005** (BWT −0.92): they predict only Misalignment. Either way, parameter regularisation cannot do class-incremental learning on ESPset. Results for the forced setting are in `plastic_lower_bounds.csv`.

# 7. Honest limitations

* Validation pumps contain no Misalignment, because both Misalignment pumps are needed for training or testing. Tuning therefore cannot reward Misalignment recall, which is why some methods (ER-ACE) never predict it.
* There is one class order (S1). Results for other orders may differ.
* P7, the buffer sweep, and the imbalance and feature ablations use 1 seed to keep compute bounded. The main protocols use 3.
* SLDA and the tree learners are deterministic given the split, so their standard deviation over seeds is 0. Their real uncertainty is the partition spread shown by P2R (about ±0.02–0.05).
* The spectrum was stored as float16 (maximum relative error 0.14%) to move it off the laptop. Features were extracted from that copy.

# 8. Recommendations for the defence and for deployment

1. **Report P3 (LOPO, pooled, NaN-masked) and P2 as the honest numbers.** Show P1 only next to them, as the leak.
2. **Best CL method: iCaRL (M ≥ 50) or SLDA (no stored data).** Both match the joint learners on macro-F1 while catching 85% of Misalignment on unseen pumps.
3. **Collect 5 labelled samples per condition when a new pump is commissioned (P7).** This is the cheapest way to raise accuracy above 91% and macro-F1 to 0.78.
4. Do not use EWC, LwF or plain fine-tuning for class-incremental fault diagnosis.

# 9. Reproduction

```
espcl/            package: features.py, splits.py (P1-P8), methods.py (16 strategies), pipeline.py, metrics.py, runner.py
scripts/tune.py   validation-pump tuning (1,272 runs)  -> results/tuning_table_val.csv, frozen_config.json
scripts/run_main.py <main|p2r|p5|p7|buffer|imbalance|features|plastic>
scripts/analyze.py   -> results/tables/*.md|csv, results/figures/*.png
tools/extract_features_device.py  spectrum -> feature cache (run where the spectrum lives)
```

Raw per-run results (with predictions, so any metric can be recomputed) are in `results/raw_*.jsonl`. Environment: Python 3.13, PyTorch 2.15 (CPU), LightGBM 4.7, scikit-learn 1.9.
