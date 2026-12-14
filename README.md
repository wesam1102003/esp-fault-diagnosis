<div align="center">

# ESP Fault Diagnosis: Multi-Paradigm AI Benchmark on ESPset

**Fault diagnosis of Electrical Submersible Pumps (ESPs) from the published vibration spectra of the ESPset dataset, benchmarked across classical machine learning, Transformers, few-shot learning and continual learning under leakage-aware K-fold cross-validation: every model is tested on pumps it never saw in training.**

### 🌐 Live website: **[wesam1102003.github.io/esp-fault-diagnosis](https://wesam1102003.github.io/esp-fault-diagnosis/)**

[Team studies](studies/) ·
[Integrated benchmark report](report/integrated_benchmark_report.md) ·
[Result tables](results/tables/)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-serving-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

*Graduation project, Department of Computer Engineering, 2026–2027 · Supervisor: Dr. Rami Zewail*

<a href="https://wesam1102003.github.io/esp-fault-diagnosis/"><img src="docs/shots/hero.jpg" width="49%" alt="Website: introduction with a 3D model of an electrical submersible pump"></a>
<a href="https://wesam1102003.github.io/esp-fault-diagnosis/#control"><img src="docs/shots/control_room.jpg" width="49%" alt="Website: monitoring control room replaying leave-one-pump-out predictions"></a>

</div>

---

## Contents

[Website](#website) · [Dataset](#dataset) · [Validation protocol](#validation-protocol) · [Metrics](#metrics) · [Workstreams](#workstreams) · [Results](#results) · [Integrated benchmark](#integrated-benchmark) · [Repository layout](#repository-layout) · [Reproduction](#reproduction) · [References](#references)

## Website

The [project website](https://wesam1102003.github.io/esp-fault-diagnosis/) presents the whole project as one interactive report: dataset, validation protocol, metrics, the four team studies, the cross-paradigm comparison, the deployment profile and a monitoring control room. Every chart and table is generated from the result files of this repository; model names open a card with the model's definition and scores, and every citation links to its reference. The site is static ([`docs/`](docs/)) and can also be opened locally.

| | |
|:---:|:---:|
| <img src="docs/shots/dataset.jpg" alt="Spectral signatures of the five classes and spectra per pump and class"> **Dataset:** class spectra with harmonic bands, spectra per pump and class | <img src="docs/shots/validation.jpg" alt="Leakage-aware K-fold cross-validation explorer"> **Validation:** pump-held-out folds, step by step |
| <img src="docs/shots/classical_ml.jpg" alt="Classical machine learning study"> **Classical ML:** feature sets, leave-one-pump-out results, feature importance | <img src="docs/shots/transformers.jpg" alt="Transformers study"> **Transformers:** architectures, equations, confusion matrices |
| <img src="docs/shots/few_shot.jpg" alt="Few-shot study"> **Few-shot:** prototypical model and the gain from labelled spectra of a new pump | <img src="docs/shots/continual_learning.jpg" alt="Continual-learning study"> **Continual learning:** 26 methods, statistical verdicts, robustness |
| <img src="docs/shots/comparison.jpg" alt="Cross-paradigm comparison"> **Comparison:** macro-F1 of all paradigms on unseen pumps | <img src="docs/shots/deployment.jpg" alt="Deployment profile"> **Deployment:** ONNX size, latency and quality per model |

## Dataset

ESPset [1] is a public dataset of vibration measurements from accelerometers on **11 electrical submersible pumps** used in offshore oil exploration. It publishes, for each measurement, the **frequency spectrum** and 7 derived features; the raw time-domain signals are not public, so every model here works from the published spectrum.

- **6,032 spectra**, each with **12,103 bins**, order-normalised to the running frequency X: bin 3003 = 1X, 6006 = 2X; amplitudes are vibration velocities in inches per second.
- **5 classes**, highly imbalanced (largest : smallest = 68.6 : 1):

| Class | Spectra | Share | Pumps containing it |
|---|---:|---:|---:|
| Normal | 4,801 | 79.59 % | 11 / 11 |
| Unbalance | 576 | 9.55 % | 11 / 11 |
| Faulty sensor | 295 | 4.89 % | 7 / 11 |
| Rubbing | 290 | 4.81 % | 7 / 11 |
| Misalignment | 70 | 1.16 % | 2 / 11 (pumps 4 and 9) |

- **7 provided features:** median amplitude over 0.08–0.13X; RMS and median over 0.98–1.02X; amplitudes at 1X and 2X; coefficients *a*, *b* of an exponential fit e<sup>aA+b</sup> to the amplitudes up to 0.4X.

Per-pump composition: [`results/tables/dataset_pump_by_class.md`](results/tables/dataset_pump_by_class.md). The data are not redistributed here; download ESPset from its [Mendeley Data page](https://data.mendeley.com/datasets/m268jsw339/3).

## Validation protocol

Spectra from one pump are strongly correlated, so a model that has seen a pump in training scores optimistically on the remaining spectra of that pump [2]. **Every split is therefore made at pump level first**: whole pumps are assigned to training, validation or test, and only then are spectra drawn. No spectrum of a test pump is used for training, scaling or model selection, and every fold is checked in code for pump overlap ([`espcl/splits.py`](espcl/splits.py)).

| Protocol | Rule | Role |
|---|---|---|
| **P3** | Leave-one-pump-out, 11 folds; predictions of the 11 held-out pumps pooled (each spectrum tested once) | **Primary** |
| **P2** | Group 4-fold by pump; pumps 4 and 9 in different folds, so Misalignment is always present in training | Model selection, robustness |
| **P2R** | P2 repeated over 5 different pump partitions | Sensitivity to the partition |
| **P4** | Leave-3-pumps-out, 10 draws, minority classes present in every test set | Robustness |
| **P5** | 10 / 25 / 50 % of the training data, same test pumps | Low-data regime |
| **P7** | 5 labelled spectra per class of the test pump added to training | Commissioning a new pump |
| **P8** | Misalignment learned on one of pumps 4 / 9 and tested on the other | Rare-fault transfer |

A temporal protocol is not applicable: ESPset has no timestamps. Training and test data of each paradigm are summarised in [Workstreams](#workstreams).

## Metrics

Normal is 79.6 % of the spectra, so a classifier that always answers "Normal" reaches 79.6 % accuracy. Models are therefore ranked by **macro-F1**, which weights the five classes equally:

F1<sub>macro</sub> = (1/K) Σ<sub>k</sub> 2 P<sub>k</sub> R<sub>k</sub> / (P<sub>k</sub> + R<sub>k</sub>), with precision P<sub>k</sub> = TP<sub>k</sub> / (TP<sub>k</sub> + FP<sub>k</sub>), recall R<sub>k</sub> = TP<sub>k</sub> / (TP<sub>k</sub> + FN<sub>k</sub>) and K = 5.

Also reported: balanced accuracy (mean recall over classes), Normal false-alarm rate (1 − R<sub>Normal</sub>), Misalignment recall, and for continual learning the average forgetting and backward transfer. Classes absent from a held-out pump are masked (NaN), never scored 0 or 1. Methods are compared with a Friedman test over pump blocks followed by Holm-corrected Wilcoxon signed-rank tests.

## Workstreams

| Paradigm | Study | Input | Training data | Test data | Details |
|---|---|---|---|---|---|
| Classical ML | Random Forest, XGBoost on three feature sets; feature importance | 7 provided features; 6 harmonic peak amplitudes; both | All spectra of 10 pumps | Held-out pump, 11 folds | [studies/classical-ml](studies/classical-ml/) |
| Transformers | Pure Transformer, CNN–Transformer hybrid, Ding-TF and SAP-TF recipes; attention analysis | Full spectrum, patch tokens | 85 % of the spectra of 10 pumps (15 % validation) | Held-out pump, 11 folds | [studies/transformers](studies/transformers/) |
| Few-shot learning | Episodic embedding with prior-corrected logistic regression; 1- and 5-shot | 7 provided features | Episodes from the 10 training pumps | Held-out pump: K = 1 or 5 labelled spectra per class as support, the rest as queries | [studies/few-shot](studies/few-shot/) |
| Continual learning | 26-method class-incremental benchmark with statistical testing | 7 provided features, memory M = 50 | 10 pumps in 3 stages (classes arrive over time) | Held-out pump after every stage | [studies/continual-learning](studies/continual-learning/) |
| Integrated benchmark | One pipeline across the paradigms; TEML meta-learning; ONNX deployment; streaming service | 45 spectral features or 20 spectrum tokens | As in each paradigm | Held-out pump | [Integrated benchmark](#integrated-benchmark) |

## Results

Macro-F1 on the held-out pump (P3, leave-one-pump-out). Each value links to the study that produced it; compare values only within one block, since the blocks differ in how many labelled spectra of the test pump a model may use.

**No labelled spectra of the test pump**

| Paradigm | Model | Macro-F1 | Misalignment recall | Study |
|---|---|---:|---:|---|
| Classical ML | XGBoost, 7 provided features | 0.733 | 0.643 | Integrated benchmark (seed 0) |
| Classical ML | XGBoost, 7 provided features | 0.727 | 0.54 | [Classical ML](studies/classical-ml/) |
| Classical ML | Random Forest, 7 provided features | 0.715 | – | [Classical ML](studies/classical-ml/) |
| Continual learning | iCaRL, 45 features, M = 200 | 0.679 | 0.852 | [Integrated benchmark](studies/continual-learning/#integrated-benchmark-a-second-implementation-of-s1) (3 seeds) |
| Continual learning | Joint training (upper bound) | 0.671 | 0.237 | [Continual learning](studies/continual-learning/) |
| Continual learning | SLDA, 45 features, no memory | 0.667 | 0.857 | [Integrated benchmark](studies/continual-learning/#integrated-benchmark-a-second-implementation-of-s1) (3 seeds) |
| Transformers | SAP-TF, no pre-training | 0.578 | – | [Transformers](studies/transformers/) |
| Continual learning | iCaRL, 7 features, M = 50 | 0.567 | 0.671 | [Continual learning](studies/continual-learning/) |
| Transformers | Ding-TF | 0.564 | – | [Transformers](studies/transformers/) |
| Transformers | Pure Transformer | 0.493 | 0.014 | [Transformers](studies/transformers/) |
| Transformers | Hybrid CNN–Transformer v2 | 0.464 | 0.000 | [Transformers](studies/transformers/) |
| Sequence model | Transformer on 20 spectrum tokens | 0.435 | 0.000 | Integrated benchmark (seed 0) |

**5 labelled spectra per class of the test pump**

| Paradigm | Model | Macro-F1 | Misalignment recall | Study |
|---|---|---:|---:|---|
| Classical ML | LightGBM, 45 features + 5 spectra | 0.825 | 0.75 | Integrated benchmark, FS2 (3 seeds) |
| Classical ML | Random Forest + 5 spectra, classes of the pump known | 0.812 | 0.660 | [Few-shot](studies/few-shot/) |
| Few-shot learning | Few-shot model, 5-shot, classes of the pump known | 0.805 | 0.717 | [Few-shot](studies/few-shot/) |
| Few-shot learning | Prototypical network on the TEML encoder | 0.487 | 0.433 | Integrated benchmark, FS2 (3 seeds) |
| Few-shot learning | TEML with the IIO loss | 0.330 | 0.439 | Integrated benchmark, FS2 (3 seeds) |

**Main observations**

1. Every score is measured on pumps the model never saw, so it estimates performance on a new installation.
2. Classical trees on the 7 provided features lead without adaptation: XGBoost reaches macro-F1 0.727–0.733 in two independent implementations.
3. Transformers locate the 1X region without hand-made features but over-fit the 10 training pumps; the best reaches 0.578.
4. A few labelled spectra of the new pump help more than a new architecture: 0.805–0.825 with 5 spectra per class.
5. Continual learning adds faults without retraining: iCaRL reaches 0.679 after three stages and finds 85 % of Misalignment.
6. With 11 pumps, Rubbing and Misalignment keep macro-F1 at or below 0.83 in every setting; data from more pumps is the most promising next step.

## Integrated benchmark

A single pipeline (this repository's code) that re-runs the paradigms on common splits and adds deployment. Full technical report: [`report/integrated_benchmark_report.md`](report/integrated_benchmark_report.md).

- **Features.** 45 per spectrum: the 7 provided plus 38 computed from the spectrum: log peak and band RMS at 0.5X, 1X, 1.5X, 2X, 2.5X, 3X and 4X; 8 noise floors between harmonics; 6 harmonic-to-1X ratios; 2 signal-to-floor ratios at 1X and 2X; total and sub-synchronous RMS; harmonic energy share; spectral centroid, spread, entropy, skewness and kurtosis ([`espcl/features.py`](espcl/features.py)). Each feature is computed from one spectrum alone; scalers are fitted on training rows only.
- **Continual learning.** 16 strategies under scenario S1 with M = 200 and 3 seeds, including SLDA [3], iCaRL [4], Replay-LGBM and ER-CB-BFT; tuning on validation pumps only (1,272 runs), frozen in [`results/frozen_config.json`](results/frozen_config.json).
- **Few-shot meta-learning.** TEML [5]: spectrum resampled to 400 bins and cut into 20 tokens, Transformer embedding, IIO metric loss, nearest-prototype classification; settings FS1 (fleet prototypes), FS2 (new pump, 5-shot), FS3 (novel fault, 5-shot) ([`espcl/teml.py`](espcl/teml.py)).
- **Deployment.** 10 models exported to ONNX with a registry ([`results/models/`](results/models/)); quality, training cost, memory and latency in [`results/tables/mlops_benchmark.md`](results/tables/mlops_benchmark.md).
- **Service.** FastAPI + ONNX Runtime with an asynchronous inference queue, REST and WebSocket streaming ([`service/`](service/)). End-to-end on localhost: REST p50 2.4–3.3 ms per request ([`results/tables/e2e_latency.md`](results/tables/e2e_latency.md)).

```mermaid
flowchart LR
  A[ESPset spectra] --> B[Feature cache<br/>45 features · 20 spectrum tokens]
  B --> C[Benchmarks<br/>pump-held-out splits · 4 paradigms]
  C --> D[results/ tables and figures]
  C --> E[ONNX export + registry]
  E --> F[FastAPI service<br/>async queue · 4 workers]
  F -->|REST /predict| G[Clients]
  F -->|WebSocket /ws/stream| H[Website control room]
  D --> H
```

## Repository layout

```
studies/      the four team studies: method, protocol, results, sources and original documents
espcl/        integrated-benchmark package: features, splits, continual-learning strategies, TEML, pipeline, metrics
scripts/      tuning, benchmark runs, analysis, few-shot, deployment profiling, latency test, website data export
service/      FastAPI + ONNX Runtime inference service
tools/        feature-cache builders for the ESPset spectrum
results/      tables/ (Markdown + CSV), figures/, models/ (ONNX + registry), frozen configuration
report/       technical report of the integrated benchmark
docs/         project website (GitHub Pages)
```

## Reproduction

```bash
git clone https://github.com/wesam1102003/esp-fault-diagnosis.git
cd esp-fault-diagnosis
pip install -r requirements.txt
python tools/build_feature_cache.py path/to/ESPset      # folder with features.csv and spectrum.csv

python scripts/tune.py                       # tuning on validation pumps -> results/frozen_config.json
python scripts/run_main.py main              # also: p2r p5 p7 buffer imbalance features plastic
python scripts/analyze.py                    # tables and figures
python scripts/run_fewshot.py test           # TEML few-shot (FS1–FS3)
python scripts/mlops_benchmark.py            # quality, cost, ONNX export, registry

uvicorn service.app:app --port 8000          # API documentation at http://localhost:8000/docs
python scripts/e2e_latency.py                # end-to-end latency
python scripts/export_web_data.py docs/data.js
```

The website is static: open [`docs/index.html`](docs/index.html) locally or visit the [project website](https://wesam1102003.github.io/esp-fault-diagnosis/). Raw per-run logs (about 70 MB, with every prediction) are kept out of git and are regenerated by the scripts above. The code of the 26-method continual-learning study is in [Abdelrahman-288/esp-multiparadigm-benchmark](https://github.com/Abdelrahman-288/esp-multiparadigm-benchmark).

## References

1. F. M. Varejão, L. H. S. Mello, M. P. Ribeiro, T. Oliveira-Santos, A. L. Rodrigues, "An open source experimental framework and public dataset for vibration-based fault diagnosis of electrical submersible pumps used on offshore oil exploration," *Knowledge-Based Systems* 288, 111452 (2024). [doi:10.1016/j.knosys.2024.111452](https://doi.org/10.1016/j.knosys.2024.111452)
2. S. Kapoor, A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns* 4(9), 100804 (2023). [doi:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804)
3. T. L. Hayes, C. Kanan, "Lifelong machine learning with deep streaming linear discriminant analysis," CVPR Workshops, 887–896 (2020). [doi:10.1109/CVPRW50498.2020.00118](https://doi.org/10.1109/CVPRW50498.2020.00118)
4. S.-A. Rebuffi, A. Kolesnikov, G. Sperl, C. H. Lampert, "iCaRL: Incremental classifier and representation learning," CVPR, 5533–5542 (2017). [doi:10.1109/CVPR.2017.587](https://doi.org/10.1109/CVPR.2017.587)
5. K. Li, L. Wang, X. Gao, L. Zhang, "Transformer-enhanced meta-learning for few-shot fault diagnosis of electric submersible pump," *Expert Systems with Applications* 284, 127851 (2025). [doi:10.1016/j.eswa.2025.127851](https://doi.org/10.1016/j.eswa.2025.127851)

Method-specific references are listed in each study and in the report's literature matrix.

## License

Code released under the [MIT License](LICENSE). ESPset belongs to its authors and is used under its own licence.
