# Continual learning: learning new faults without forgetting

**Question.** When new fault types appear over time, can a model learn each new fault from its own data without retraining on everything and without forgetting the faults it already knows?

## Scenario and protocol

- **Scenario S1 (class-incremental).** Stage 0: Normal, Unbalance, Faulty sensor → stage 1: Rubbing → stage 2: Misalignment, the rarest class (70 spectra in pumps 4 and 9).
- Stages are built from the training pumps only. After each stage the model sees only the current stage plus its own replay memory, and it is scored on the held-out pump for every class seen so far.
- Leave-one-pump-out (P3, 11 folds), predictions pooled over the 11 held-out pumps (6,032 spectra) per seed; 5 seeds (42, 66, 2024, 3407, 6546).
- Equal tuning budget for every method: 20 random-search trials on validation pumps, frozen before testing. About 10,000 runs in total.
- Input: the 7 provided features (tabular MLP); replay memory M = 50 spectra for methods that keep one.

## Results: 26 methods (S1, leave-one-pump-out)

| Method | Family | Fidelity | Macro-F1 (± sd over seeds) | Accuracy | Misalignment recall | Rubbing recall | Forgetting | vs ER (Holm) |
|---|---|---|---:|---:|---:|---:|---:|---|
| Joint training | bound | FAITHFUL | 0.671 ± 0.026 | 0.904 | 0.237 | 0.463 | 0.000 | better |
| Cumulative retraining | bound | FAITHFUL | 0.667 ± 0.018 | 0.897 | 0.297 | 0.396 | 0.042 | better |
| iCaRL | replay | FAITHFUL | 0.567 ± 0.024 | 0.789 | 0.671 | 0.483 | 0.099 | n.d. |
| DER (expandable) | architecture | ADAPTED | 0.560 ± 0.024 | 0.844 | 0.260 | 0.700 | 0.098 | better |
| GDumb | replay | FAITHFUL | 0.548 ± 0.025 | 0.754 | 0.763 | 0.541 | 0.065 | n.d. |
| MEMO | architecture | ADAPTED | 0.540 ± 0.030 | 0.884 | 0.000 | 0.312 | 0.038 | better |
| Expert Gate | architecture | ADAPTED | 0.488 ± 0.049 | 0.774 | 0.357 | 0.422 | 0.102 | n.d. |
| LUCIR | regularisation | FAITHFUL | 0.471 ± 0.045 | 0.672 | 0.711 | 0.505 | 0.268 | n.d. |
| ER | replay | FAITHFUL | 0.464 ± 0.031 | 0.809 | 0.280 | 0.316 | 0.289 | reference |
| Balanced ER | replay | FAITHFUL | 0.434 ± 0.032 | 0.698 | 0.000 | 0.709 | 0.191 | n.d. |
| FOSTER | architecture | ADAPTED | 0.408 ± 0.029 | 0.800 | 0.949 | 0.291 | 0.391 | n.d. |
| DER++ | replay | FAITHFUL | 0.395 ± 0.045 | 0.721 | 0.000 | 0.196 | 0.167 | n.d. |
| ASBR-CL | paper | ADAPTED | 0.378 ± 0.008 | 0.675 | 0.000 | 0.257 | 0.184 | n.d. |
| SCIL | paper | INSPIRED-BY | 0.374 ± 0.049 | 0.790 | 0.000 | 0.034 | 0.144 | n.d. |
| DGGN | paper | INSPIRED-BY | 0.351 ± 0.027 | 0.269 | 0.291 | 0.383 | 0.443 | n.d. |
| UCILN | paper | INSPIRED-BY | 0.301 ± 0.023 | 0.713 | 0.000 | 0.001 | 0.192 | n.d. |
| A-GEM | replay | FAITHFUL | 0.282 ± 0.029 | 0.565 | 0.000 | 0.347 | 0.280 | worse |
| LwF | regularisation | FAITHFUL | 0.257 ± 0.011 | 0.798 | 0.000 | 0.000 | 0.282 | worse |
| SI | regularisation | FAITHFUL | 0.254 ± 0.037 | 0.595 | 0.000 | 0.000 | 0.242 | worse |
| Fine-tuning | bound | FAITHFUL | 0.253 ± 0.032 | 0.592 | 0.000 | 0.000 | 0.242 | worse |
| Online EWC | regularisation | FAITHFUL | 0.253 ± 0.038 | 0.590 | 0.000 | 0.000 | 0.248 | worse |
| DER (Dark ER) | replay | FAITHFUL | 0.250 ± 0.028 | 0.579 | 0.223 | 0.006 | 0.425 | worse |
| Risca replay | paper | INSPIRED-BY | 0.235 ± 0.031 | 0.140 | 0.214 | 0.056 | 0.651 | n.d. |
| CIR buffer | paper | ADAPTED | 0.174 ± 0.043 | 0.264 | 0.000 | 0.002 | 0.408 | worse |
| MAS | regularisation | FAITHFUL | 0.091 ± 0.038 | 0.121 | 0.406 | 0.052 | 0.788 | worse |
| EWC | regularisation | FAITHFUL | 0.007 ± 0.001 | 0.005 | 0.034 | 0.088 | 0.824 | worse |

Fidelity: FAITHFUL = published algorithm; ADAPTED = same core idea fitted to ESPset; INSPIRED-BY = only the idea is borrowed. Joint training, cumulative retraining and fine-tuning are reference bounds, not continual methods.

**Statistics.** The pump is the unit of evidence. A Friedman test over 26 methods × 11 pump blocks gives χ² = 214.82, p = 4.2 × 10⁻³²; paired Wilcoxon signed-rank tests against Experience Replay (ER) with Holm correction label a method "better" or "worse" only if the corrected p < 0.05 ("n.d." = no significant difference).

**Reading.** The best continual methods (iCaRL 0.567, dynamic expansion 0.560, GDumb 0.548) sit about 0.1 macro-F1 below the joint upper bound (0.671); plain fine-tuning reaches 0.253. Several replay and architecture methods recover most Misalignment spectra (FOSTER 0.949, GDumb 0.763, LUCIR 0.711, iCaRL 0.671), while SI, online EWC, LwF and fine-tuning never predict it.

The study also covers other class orders and split protocols, replay-memory size, input representation, class-imbalance strategies and an audit of every paper-derived method; see the source report.

## Integrated benchmark: a second implementation of S1

The integrated benchmark in this repository runs the same scenario on **45 spectral features** (the 7 provided plus 38 computed from the spectrum, [`espcl/features.py`](../../espcl/features.py)), with a replay memory of M = 200 and 3 seeds, and adds SLDA (streaming linear discriminant analysis), Replay-LGBM and ER with class-balanced memory and balanced fine-tuning (ER-CB-BFT).

| Method (P3, 3 seeds) | Macro-F1 | Balanced accuracy | Misalignment recall | Forgetting |
|---|---:|---:|---:|---:|
| Joint LightGBM (non-incremental reference) | 0.697 ± 0.010 | 0.714 | 0.462 | n/a |
| **iCaRL** | **0.679 ± 0.013** | **0.838** | 0.852 | 0.022 |
| SLDA (no stored spectra) | 0.667 | 0.797 | **0.857** | 0.040 |
| GDumb | 0.628 ± 0.017 | 0.790 | 0.767 | 0.045 |
| Replay-LGBM | 0.625 ± 0.035 | 0.791 | 0.795 | 0.079 |
| ER-CB-BFT | 0.619 ± 0.015 | 0.765 | 0.648 | 0.080 |

Full leaderboards: [`results/tables/leaderboard_P3.md`](../../results/tables/leaderboard_P3.md) (also P2, P4, P8), per pump: [`results/tables/lopo_per_pump.md`](../../results/tables/lopo_per_pump.md). Absolute scores differ from the 26-method study because inputs, memory size and tuning differ.

## Source and code

- Report: *ESPset Continual-Learning Benchmark: Work Done* (continual-learning workstream, 6 December 2026).
- Code of the 26-method study: [Abdelrahman-288/esp-multiparadigm-benchmark](https://github.com/Abdelrahman-288/esp-multiparadigm-benchmark) (protocol in `docs/PROTOCOL.md`).
- Code of the integrated benchmark: this repository ([`espcl/`](../../espcl), [`scripts/`](../../scripts)).

## Original documents

- [ESPset Continual-Learning Benchmark: Work Done](ESPset_Continual_Learning_Benchmark_Work_Done.pdf) (report, 15 pages)
- [Continual-learning benchmark slides](ESPset_CL_Work_Done_2026-12-06.pptx)
- [Team presentation](../documents/Team_Presentation_ESP_Fault_Diagnosis.pdf), continual-learning section

Besides the pump-held-out results summarised above, the original documents also report development-stage results on a random split, in which spectra of the same pump appear in training and test. Those numbers are kept only as the record of the work; they are not part of the benchmark and are not compared with the results in this repository.

## References

1. S.-A. Rebuffi, A. Kolesnikov, G. Sperl, C. H. Lampert, "iCaRL: Incremental classifier and representation learning," CVPR, 5533–5542 (2017). [doi:10.1109/CVPR.2017.587](https://doi.org/10.1109/CVPR.2017.587)
2. T. L. Hayes, C. Kanan, "Lifelong machine learning with deep streaming linear discriminant analysis," CVPR Workshops, 887–896 (2020). [doi:10.1109/CVPRW50498.2020.00118](https://doi.org/10.1109/CVPRW50498.2020.00118)
3. J. Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks," PNAS 114(13), 3521–3526 (2017). [doi:10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114)
4. Z. Li, D. Hoiem, "Learning without forgetting," IEEE TPAMI 40(12), 2935–2947 (2018). [doi:10.1109/TPAMI.2017.2773081](https://doi.org/10.1109/TPAMI.2017.2773081)
