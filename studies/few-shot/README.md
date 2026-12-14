# Few-shot adaptation to a new pump

**Question.** When a pump is commissioned and an engineer labels K spectra per condition (K = 1 or 5), how much of the performance lost on an unseen pump is recovered?

## Protocol

- Leave-one-pump-out. Training episodes are drawn only from the 10 training pumps; the held-out pump supplies only the support set and the queries.
- For the held-out pump, K spectra per class form the support set (10 random draws per pump); all its other spectra are the queries. Results are pooled over 11 pumps × 10 draws.
- Reference: a Random Forest given exactly the same support spectra.

## Model

- Encoder 7 → 64 → 64 → 32 on the 7 provided ESPset features, trained episodically with the prototypical loss [1] on single-pump episodes; ensemble of 3 seeds.
- Prototypical classification: c<sub>k</sub> = (1/|S<sub>k</sub>|) Σ<sub>x<sub>i</sub>∈S<sub>k</sub></sub> f<sub>φ</sub>(x<sub>i</sub>), p(y = k | x) ∝ exp(−‖f<sub>φ</sub>(x) − c<sub>k</sub>‖²).
- Final classifier: logistic regression (LR) on the 32-d embedding, trained on the 10 training pumps plus the K support spectra (support weight 3), with a prior correction τ = 0.5 towards the Normal-heavy class prior.

## Results (leave-one-pump-out, pooled)

| Setting | Model | Macro-F1 | Accuracy | Balanced accuracy | False-alarm rate | Misalignment recall |
|---|---|---:|---:|---:|---:|---:|
| No support spectra | Random Forest | 0.723 | 0.909 | 0.762 | 0.071 | 0.493 |
| 1-shot | Random Forest + 1 spectrum per class | 0.797 | 0.928 | 0.812 | 0.056 | 0.538 |
| 1-shot | Few-shot model | 0.788 | 0.930 | 0.805 | 0.048 | 0.550 |
| 5-shot | Random Forest + 5 spectra per class | 0.812 | 0.929 | 0.859 | 0.065 | 0.660 |
| 5-shot | **Few-shot model** | 0.805 | 0.927 | **0.861** | **0.063** | **0.717** |

At 5-shot the few-shot model and the Random Forest with the same spectra differ by 0.007 macro-F1, which this study treats as a tie; the few-shot model is ahead on balanced accuracy and Misalignment recall.

### Where the gain comes from (Random Forest, 5-shot)

| Step | Macro-F1 | Balanced accuracy | Misalignment recall |
|---|---:|---:|---:|
| No support spectra, all 5 classes | 0.723 | 0.762 | 0.493 |
| + classes present in the pump known | 0.784 | 0.788 | 0.493 |
| + 5 labelled spectra of the pump | 0.812 | 0.859 | 0.660 |

Knowing which conditions the pump can have adds +0.061 macro-F1; the 5 labelled spectra add +0.028, mainly through balanced accuracy and Misalignment recall.

### Ablation: how the final model was reached

| Version | Macro-F1 | Balanced accuracy | False-alarm rate | Misalignment recall |
|---|---:|---:|---:|---:|
| Global prototypes, 5-shot (first version) | 0.755 | 0.832 | 0.088 | 0.58 |
| Embedding + LR, 0-shot | 0.768 | 0.821 | 0.069 | 0.55 |
| Embedding + LR, 5-shot, support weight 10, no prior shift | 0.746 | 0.894 | 0.136 | 0.80 |
| **Final, 5-shot: support weight 3, prior shift τ = 0.5** | **0.805** | 0.861 | 0.063 | 0.71 |

Logistic regression on the embedding replaced the nearest-prototype rule because it scored higher: with no support spectra it reached 0.768, above the 5-shot global prototypes (0.755).

### Per class (Random Forest + 5 spectra; separate run with 3 support draws, macro-F1 0.816)

| Class | Share of spectra | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Normal | 81 % | 0.98 | 0.94 | 0.96 |
| Unbalance | 9 % | 0.86 | 0.97 | 0.91 |
| Faulty sensor | 4.5 % | 0.96 | 0.95 | 0.95 |
| Rubbing | 4.4 % | 0.47 | 0.76 | 0.58 |
| Misalignment | 1 % | 0.68 | 0.68 | 0.68 |

## Limitations

- τ was chosen from a small set of values on the same 11 pumps.
- Rubbing remains the weakest class (F1 0.58): about 630 healthy spectra are predicted as Rubbing.

## Meta-learning in the integrated benchmark

The integrated benchmark re-implements TEML [2] (Transformer-enhanced meta-learning) on the spectrum; see [`espcl/teml.py`](../../espcl/teml.py) and [`results/tables/fewshot_test.md`](../../results/tables/fewshot_test.md). On a new pump with 5 labelled spectra per class (FS2, 3 seeds), LightGBM on 45 features reaches macro-F1 0.825, the prototypical network on the TEML encoder 0.487 and TEML with the IIO loss 0.330.

## Source

Few-shot workstream report *Few-Shot Fault Diagnosis of Electrical Submersible Pumps* (December 2026) and the few-shot section of the team presentation.

## Original documents

- [Few-Shot Fault Diagnosis of Electrical Submersible Pumps](FewShot_Fault_Diagnosis_ESP.pdf) (report)
- [Team presentation](../documents/Team_Presentation_ESP_Fault_Diagnosis.pdf), few-shot section

Besides the pump-held-out results summarised above, the original documents also report development-stage results on a random split, in which spectra of the same pump appear in training and test. Those numbers are kept only as the record of the work; they are not part of the benchmark and are not compared with the results in this repository.

## References

1. J. Snell, K. Swersky, R. Zemel, "Prototypical networks for few-shot learning," NeurIPS 30 (2017). [proceedings](https://proceedings.neurips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html)
2. K. Li, L. Wang, X. Gao, L. Zhang, Expert Systems with Applications 284, 127851 (2025). [doi:10.1016/j.eswa.2025.127851](https://doi.org/10.1016/j.eswa.2025.127851)
