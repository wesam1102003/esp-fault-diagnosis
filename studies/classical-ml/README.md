# Classical machine learning on engineered features

**Question.** How well do tree ensembles on a few physically meaningful spectral indicators diagnose a pump they were never trained on?

## Inputs

All feature sets are computed from the published ESPset spectrum. X denotes the running frequency (1X).

| Set | Features | Size |
|---|---|---:|
| **A** | The 7 indicators provided with ESPset [1]: median amplitude over 0.08–0.13X; RMS and median over 0.98–1.02X; amplitudes at 1X and 2X; coefficients *a*, *b* of the exponential fit e<sup>aA+b</sup> to the amplitudes up to 0.4X | 7 |
| **B** | Peak amplitudes at 0.5X, 1X, 1.5X, 2X, 3X and 4X, following Rodrigues et al. [2] | 6 |
| **A+B** | Both sets | 13 |

## Models and protocol

- Random Forest [3] and XGBoost [4], both class-weighted.
- Leave-one-pump-out: 11 folds, each fold trains on 10 pumps and tests on the held-out pump; predictions of the 11 folds are pooled (6,032 spectra, each tested once).
- Model selection uses the training pumps only.

## Results (leave-one-pump-out, pooled)

| Model | Feature set | Accuracy | Macro-F1 | Balanced accuracy | Normal FPR |
|---|---|---:|---:|---:|---:|
| Random Forest | A (7) | 0.9143 | 0.7147 | 0.6839 | 0.0381 |
| Random Forest | B (6) | 0.8006 | 0.4657 | 0.4591 | 0.1239 |
| Random Forest | A+B (13) | 0.9004 | 0.6377 | 0.6056 | 0.0392 |
| **XGBoost** | **A (7)** | 0.9077 | **0.7269** | **0.7483** | 0.0608 |
| XGBoost | B (6) | 0.7752 | 0.5185 | 0.5410 | 0.1781 |
| XGBoost | A+B (13) | 0.8937 | 0.7149 | 0.7464 | 0.0810 |

Normal FPR is the share of healthy spectra flagged as a fault. XGBoost on set A reaches a Misalignment recall of 0.54.

**Reading.** The 7 provided indicators carry most of the information; adding the six peak amplitudes does not improve either model on unseen pumps.

## Feature importance

![XGBoost on set A: gain importance (training folds) and permutation importance (held-out pumps)](../../docs/fig/classical_importance.png)

Left: gain importance on the training folds. Right: permutation importance on the held-out pumps, i.e. the drop in macro-F1 when one feature is shuffled. The 1X amplitude dominates on unseen pumps, followed by the RMS over 0.98–1.02X, the 2X amplitude and the fitted coefficients *b* and *a*. Each input is a measurable spectral property, so the model's behaviour can be attributed to it.

## Reference paper

Rodrigues et al. [2] report 91.47 % accuracy, 90.20 % balanced accuracy and about 20 % Normal false-positive rate on a random split, in which spectra of the same pump appear in training and test (values as quoted in this study). No pump-held-out result is reported there, so these values are not directly comparable with the table above.

## Source

Classical-ML section of the team presentation *ESP fault diagnosis: classical ML, transformers, few-shot and continual learning* (December 2026). The integrated benchmark re-implements XGBoost on set A independently: macro-F1 0.733, accuracy 0.903 (seed 0, [`results/tables/mlops_benchmark.md`](../../results/tables/mlops_benchmark.md)).

## Original documents

- [Team presentation](../documents/Team_Presentation_ESP_Fault_Diagnosis.pdf), classical-ML section

Besides the pump-held-out results summarised above, the original documents also report development-stage results on a random split, in which spectra of the same pump appear in training and test. Those numbers are kept only as the record of the work; they are not part of the benchmark and are not compared with the results in this repository.

## References

1. F. M. Varejão et al., Knowledge-Based Systems 288, 111452 (2024). [doi:10.1016/j.knosys.2024.111452](https://doi.org/10.1016/j.knosys.2024.111452)
2. D. A. Rodrigues et al., J. Braz. Soc. Mech. Sci. Eng. 45, 445 (2023). [doi:10.1007/s40430-023-04370-z](https://doi.org/10.1007/s40430-023-04370-z)
3. L. Breiman, Machine Learning 45, 5–32 (2001). [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
4. T. Chen, C. Guestrin, Proc. ACM SIGKDD, 785–794 (2016). [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
