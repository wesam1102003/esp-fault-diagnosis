<div align="center">

# ESP Fault Diagnosis: Multi-Paradigm AI Benchmark

**Anomaly detection and fault diagnosis for Electrical Submersible Pumps (ESPs), benchmarked across classical ML, sequence deep learning, few-shot meta-learning (TEML) and continual learning, on splits that never let a model see the pump it is tested on.**

[**Live website and control room**](https://wesam1102003.github.io/esp-fault-diagnosis/) ·
[Final report (PDF)](report/ESP_MultiParadigm_Final_Report.pdf) ·
[Defense deck (PPTX)](report/ESP_MultiParadigm_Final_Defense.pptx)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-serving-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![three.js](https://img.shields.io/badge/three.js-3D-000000?logo=threedotjs&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

<a href="https://wesam1102003.github.io/esp-fault-diagnosis/"><img src="docs/shots/hero.png" width="49%" alt="Website hero: 3D ESP pump"></a>
<a href="https://wesam1102003.github.io/esp-fault-diagnosis/#control"><img src="docs/shots/control.png" width="49%" alt="SCADA-style control room"></a>

*Graduation project, Department of Computer Engineering, 2026–2027 · Advisor: Dr. Rami Zewail*

</div>

---

## Highlights

| | Result (unseen pumps, leave-one-pump-out) |
|---|---|
| Best overall model | **XGBoost (7 features): macro-F1 0.733, AUC 0.963** |
| Best on the rarest fault | **iCaRL (continual learning): Misalignment recall 0.90**, learning faults one stage at a time |
| New pump, 5 labelled samples per class | **LightGBM: macro-F1 0.825, accuracy 93.8%** (3 seeds) |
| The leak, measured | Random splits (P1) inflate macro-F1 from 0.70 to **0.91** for the same model |
| Serving | 10 models exported to ONNX; FastAPI end to end **2.4–3.3 ms per request** (p50) |

Every choice (hyper-parameters, losses, buffer sizes) was made on **validation pumps only**; test pumps were never used for tuning. Negative results are reported as found (see [Findings](#findings)).

## Contents

- [Dataset](#dataset) · [Evaluation protocols](#evaluation-protocols-splits) · [Paradigms and methods](#paradigms-and-methods)
- [Results](#results) · [Findings](#findings) · [System architecture](#system-architecture)
- [Quick start](#quick-start) · [Repository layout](#repository-layout) · [References](#references) · [Credits](#credits)

## Dataset

[ESPset](https://data.mendeley.com/datasets/m268jsw339/3) (NINFA-UFES): 6,032 order-normalised vibration spectra (12,103 bins, bin 3003 = 1X running speed) from **11 pumps** and **5 conditions**.

| Normal | Unbalance | Faulty sensor | Rubbing | Misalignment |
|---:|---:|---:|---:|---:|
| 4,801 | 576 | 295 | 290 | **70 (pumps 4 and 9 only)** |

The data are not redistributed here. Download ESPset, then build the feature cache (7 given features, 38 harmonic features, 0.05X and 0.01X spectral bins):

```bash
python tools/build_feature_cache.py path/to/ESPset      # folder with features.csv and spectrum.csv -> data/feature_cache.npz
```

## Evaluation protocols (splits)

The pump, not the sample, is the unit of generalisation. All protocols live in [`espcl/splits.py`](espcl/splits.py) and are checked for leakage.

| Protocol | Rule | Role |
|---|---|---|
| **P1** Stratified random 5-fold | Samples shuffled regardless of pump | Leakage reference only |
| **P2** Stratified group 4-fold | Whole pumps held out; pumps 4 and 9 in different folds | **Primary benchmark** |
| **P2R** Repeated group partitions | 5 different pump partitions | Partition sensitivity (proposed) |
| **P3** Leave-one-pump-out | 11 folds; absent classes masked (NaN), never scored 0 or 1 | **Headline numbers** |
| **P4** Leave-3-pumps-out ×10 | Minority classes present in every test set | Robustness |
| **P5** 10 / 25 / 50 % training data | Same test pumps | Low-data regime |
| **P6** Temporal | Dropped: ESPset has no timestamps | – |
| **P7** Per-pump calibration | 5 labelled samples per class from the new pump | Commissioning a new pump |
| **P8** Leave-one-Misalignment-pump-out | Train Misalignment on pump 4, test on 9, and back | Rare-fault transfer (proposed) |

## Paradigms and methods

| Paradigm | Methods | Input |
|---|---|---|
| Classical ML | Random Forest, XGBoost, LightGBM | 7 given + 38 harmonic features |
| Sequence deep learning | Transformer on MTST tokens, GRU, LSTM, 1D-CNN | 0–4X spectrum, 400 bins → 20 tokens |
| Few-shot meta-learning | **TEML** (MTST + Transformer embedding + IIO loss), ProtoNet (TEE), MLP-IIO | 400-bin spectrum, 5-way 5-shot episodes |
| Continual learning (scenario S1: [Normal, Unbalance, Sensor] → [Rubbing] → [Misalignment]) | iCaRL, SLDA, GDumb, ER (+ class-balanced, ACE, BFT), DER++, LwF, EWC, Replay-LGBM, Finetune / Joint / Cumulative bounds | Harmonic features |

Class imbalance is handled with class-balanced memory, weighted / focal / balanced-softmax losses, and NaN-masked metrics (ablation in the report, §6.8).

## Results

### Four paradigms on the same test (P3, seed 0, pooled over 11 folds)

| Paradigm | Model | Accuracy | macro-F1 | macro AUC | Misalignment recall |
|---|---|---:|---:|---:|---:|
| Classical | XGBoost (A) | 0.903 | **0.733** | 0.963 | 0.643 |
| Classical | Random Forest (A) | 0.903 | 0.732 | 0.965 | 0.571 |
| Classical | LightGBM (A+H) | 0.902 | 0.700 | 0.959 | 0.443 |
| Continual | SLDA (no memory) | 0.839 | 0.665 | 0.955 | 0.857 |
| Continual | iCaRL (M = 200) | 0.821 | 0.659 | **0.968** | **0.900** |
| Continual | Replay-LGBM (M = 200) | 0.777 | 0.579 | 0.952 | 0.714 |
| Few-shot | TEML encoder + ProtoNet | 0.710 | 0.439 | 0.778 | 0.000 |
| Sequence DL | Transformer (MTST, CE) | 0.708 | 0.435 | 0.792 | 0.000 |
| Sequence DL | GRU / LSTM (MTST tokens) | 0.56 / 0.50 | 0.335 / 0.294 | 0.772 / 0.728 | ≈ 0 |
| Sequence DL | 1D-CNN (spectrum) | 0.526 | 0.309 | 0.658 | 0.000 |

Full table with latency, memory, parameters and ONNX size: [`results/tables/mlops_benchmark.md`](results/tables/mlops_benchmark.md).

### Continual learning leaderboard (P3, 3 seeds)

| Method | macro-F1 | Balanced acc. | Misalignment recall | Forgetting |
|---|---:|---:|---:|---:|
| Joint-LGBM (offline reference) | 0.697 ± 0.010 | 0.714 | 0.462 | n/a |
| **iCaRL** | **0.679 ± 0.013** | **0.838** | 0.852 | 0.022 |
| **SLDA** | 0.667 | 0.797 | **0.857** | 0.040 |
| GDumb | 0.628 ± 0.017 | 0.790 | 0.767 | 0.045 |
| Replay-LGBM | 0.625 ± 0.035 | 0.791 | 0.795 | 0.079 |
| ER-CB-BFT | 0.619 ± 0.015 | 0.765 | 0.648 | 0.080 |
| ER | 0.407 ± 0.021 | 0.356 | 0.152 | 0.419 |
| EWC / LwF | 0.409 / 0.379 | 0.52 / 0.46 | ≈ 0 | – |

All protocols: [`results/tables/`](results/tables) (`leaderboard_P1..P4/P8.md`, `p7_calibration.md`, `p5_lowdata_macro_f1.md`, `imbalance_ablation_*.md`, …).

### Few-shot (TEML), 3 seeds

| Setting | LightGBM (A+H) | MLP-IIO | ProtoNet (TEE) | TEML (IIO) | TEML (IIO+CE) |
|---|---:|---:|---:|---:|---:|
| FS1 fleet prototypes | 0.691 | 0.432 | 0.449 | 0.280 | 0.318 |
| FS2 new pump, 5-shot | **0.825** | 0.501 | 0.487 | 0.330 | 0.316 |
| FS3 novel fault, 5-shot | 0.477 | 0.435 | 0.468 | 0.234 | 0.221 |

macro-F1. Details: [`results/tables/fewshot_test.md`](results/tables/fewshot_test.md).

<p align="center">
<img src="results/figures/fig_leakage_gap.png" width="48%" alt="Leakage gap between random and pump-grouped splits">
<img src="results/figures/fig_pareto_P3.png" width="48%" alt="macro-F1 vs Misalignment recall">
</p>

## Findings

1. **The split decides the score.** Random splits (P1) let the model memorise the pump; the same LightGBM drops from 0.91 to 0.70 macro-F1 on unseen pumps.
2. **Trees lead overall, continual learners catch the rare fault.** iCaRL and SLDA learn faults one stage at a time and still find 85–90% of Misalignment on unseen pumps, against 44–64% for the trees.
3. **Five labelled samples from a new pump are the biggest practical gain** (macro-F1 0.83, accuracy 94%).
4. **Raw-spectrum deep models do not transfer across 11 pumps** (macro-F1 0.29–0.44): they learn pump identity as easily as the fault.
5. **Negative result, reported as found:** the paper's IIO loss trained less stably than the plain prototypical loss on ESPset (0.28 vs 0.45, FS1), across λ ∈ [0.02, 0.5] and α ∈ [1, 5] tried on validation pumps.
6. EWC, LwF and fine-tuning fail in class-incremental fault diagnosis; use replay with prototypes (iCaRL) or SLDA.

## System architecture

```mermaid
flowchart LR
  A[ESPset spectra] --> B[Feature cache<br/>harmonics + MTST bins]
  B --> C[Benchmarks<br/>P1–P8 splits · 4 paradigms]
  C --> D[results/ tables, figures]
  C --> E[ONNX export + registry.json]
  E --> F[FastAPI service<br/>asyncio queue · 4 workers]
  F -->|REST /predict| G[Clients]
  F -->|WebSocket /ws/stream| H[Control room<br/>three.js · GSAP · Chart.js]
  D --> H
```

| Service endpoint | Purpose |
|---|---|
| `POST /predict` | features → labels + class probabilities |
| `GET /models` · `/metrics` · `/health` | registry, rolling p50/p95/p99 latency, status |
| `WS /ws/stream?pump=4&model=...&hz=10` | live telemetry replay with prediction, alert flag and latency |

End-to-end (localhost, ONNX Runtime, 1 thread): REST p50 2.4–3.3 ms; batch-256 0.05–0.34 ms per sample; WebSocket keeps a 5 ms interval. See [`results/tables/e2e_latency.md`](results/tables/e2e_latency.md).

## Quick start

```bash
git clone https://github.com/wesam1102003/esp-fault-diagnosis.git
cd esp-fault-diagnosis
pip install -r requirements.txt
python tools/build_feature_cache.py path/to/ESPset        # once

# continual-learning benchmark
python scripts/tune.py                       # tuning on validation pumps -> results/frozen_config.json
python scripts/run_main.py main              # also: p2r p5 p7 buffer imbalance features plastic
python scripts/analyze.py                    # tables + figures

# other paradigms
python scripts/run_fewshot.py test           # TEML few-shot (FS1–FS3)
python scripts/mlops_benchmark.py            # 11 models: quality, cost, ONNX export, registry

# serving + website
uvicorn service.app:app --port 8000          # API docs at http://localhost:8000/docs
python scripts/e2e_latency.py                # end-to-end latency test
python scripts/export_web_data.py docs/data.js
```

The website is static: open [`docs/index.html`](docs/index.html) locally, or visit the [live page](https://wesam1102003.github.io/esp-fault-diagnosis/). With the service running, the control room's **Live API** button streams from `ws://localhost:8000`.

## Repository layout

```
espcl/        core package: features, splits (P1–P8), 16 CL strategies, TEML (teml.py), pipeline, metrics
scripts/      tune, run_main, analyze, run_fewshot, mlops_benchmark, e2e_latency, tsne_maps, export_web_data
service/      FastAPI + ONNX Runtime service (README inside)
tools/        build_feature_cache.py and the scripts used to extract features from the raw spectrum
results/      tables/ (md + csv), figures/, models/ (*.onnx + registry.json), frozen configs, t-SNE
report/       final report (PDF + Markdown source), defense deck (PPTX), literature matrix, build scripts
docs/         the website (GitHub Pages)
```

Raw per-run logs (`results/raw_*.jsonl`, about 70 MB, with every prediction) are kept out of git and can be regenerated with the scripts above.

## References

- ESPset: NINFA-UFES, *ESPset: vibration dataset of electrical submersible pumps*, Mendeley Data, [doi:10.17632/m268jsw339](https://data.mendeley.com/datasets/m268jsw339/3).
- K. Li, L. Wang, X. Gao, L. Zhang, *Transformer-enhanced meta-learning for few-shot fault diagnosis of electric submersible pump*, Expert Systems with Applications 284 (2025) 127851.
- Rebuffi et al., *iCaRL*, CVPR 2017 · Hayes & Kanan, *Deep Streaming LDA*, CVPR-W 2020 · Snell et al., *Prototypical Networks*, NeurIPS 2017.
- Full literature matrix: [`report/literature_matrix.md`](report/literature_matrix.md).

## Credits

Graduation project *Multi-Paradigm AI Benchmarking for Anomaly Detection and Fault Diagnosis in Electrical Submersible Pumps*, Department of Computer Engineering, academic year 2026–2027, supervised by **Dr. Rami Zewail**. Earlier team continual-learning work: [Abdelrahman-288/esp-multiparadigm-benchmark](https://github.com/Abdelrahman-288/esp-multiparadigm-benchmark).

Code released under the [MIT License](LICENSE). ESPset belongs to its authors and is used under its own licence.
