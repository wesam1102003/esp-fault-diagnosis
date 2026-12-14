# Team studies

Each study answers one question about diagnosing faults on a pump that the model never saw in training. All four use leave-one-pump-out on the published ESPset spectrum and its 7 provided features.

| Study | Question | Best macro-F1 (held-out pump) |
|---|---|---:|
| [Classical ML](classical-ml/) | How far do tree ensembles on a few physical indicators go? | 0.727 (XGBoost, 7 features) |
| [Transformers](transformers/) | Can a Transformer learn its own representation from the whole spectrum? | 0.578 (SAP-TF, no pre-training) |
| [Few-shot learning](few-shot/) | How much do K labelled spectra of a new pump recover? | 0.805 (5-shot) |
| [Continual learning](continual-learning/) | Can new faults be added without forgetting the old ones? | 0.567 (iCaRL, 26-method study) |

The integrated benchmark in the repository root re-implements these paradigms on a common pipeline; see the [main README](../README.md#integrated-benchmark).
