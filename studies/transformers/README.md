# Transformers on the full spectrum

**Question.** Can an encoder-only Transformer [1] learn its own representation from the whole published spectrum and generalise to a pump it has never seen, without hand-crafted features?

## Input and architecture

- Input: the 12,103-bin ESPset spectrum, `log1p`, standardised with a scaler fitted on training data only.
- The spectrum is cut into patches that act as tokens; a learnable [CLS] token and positional embeddings are added, and the [CLS] output feeds a 5-class head.
- Protocol: leave-one-pump-out (11 folds). In each fold, 85 % of the training-pump spectra train the model and 15 % (stratified) select the checkpoint by validation macro-F1; the held-out pump is the test set.

| Model | Tokenisation | Encoder | Trainable parameters | Training |
|---|---|---|---:|---|
| Pure Transformer | 757 patches of 16 bins | 2 layers, 4 heads, width 64, feed-forward 128, dropout 0.2 | 121,221 | cross-entropy, AdamW (lr 1e-4), batch 8, ≤ 40 epochs, early stopping (patience 8), gradient clipping 1.0 |
| Hybrid CNN-Transformer v2 | Conv1D 1→16→32 with 3 poolings, 1×1 convolution to 64 → 756 steps | 2 layers, 4 heads, width 64 | 124,997 | cross-entropy with a class-balanced `WeightedRandomSampler`, same optimiser and stopping rule |
| Ding-TF | 0–4X spectrum, pooled and log-scaled, 94 patches of 16 | 6 layers, 8 heads, size 64, trained on labels (recipe of Ding et al. [2]) | – | as in [2] |
| SAP-TF | same 94 patches | 3 + 3 layers (size 512); self-supervised pre-training on folded (aliased) spectra of the training pumps, then fine-tuning (recipe of Gialis et al. [3]) | – | as in [3] |

Earlier encoder and hybrid versions were development steps on a stratified split of all spectra; they are superseded by the two pump-held-out models above and are not reported.

## Results (leave-one-pump-out, 6,032 spectra pooled)

| Model | Accuracy | Macro-F1 | Balanced accuracy | Normal FPR | Misalignment found |
|---|---:|---:|---:|---:|---:|
| Pure Transformer | 0.786 | 0.493 | 0.561 | 0.176 | 1 of 70 |
| Hybrid CNN-Transformer v2 | 0.827 | 0.464 | 0.468 | 0.090 | 0 of 70 |
| Ding-TF | 0.816 | 0.564 | 0.640 | 0.157 | – |
| Ding-TF, paper settings, 100 epochs | 0.792 | 0.504 | 0.604 | 0.171 | – |
| SAP-TF, pre-trained and fine-tuned | 0.713 | 0.474 | 0.615 | 0.290 | – |
| SAP-TF, linear probe | 0.678 | 0.434 | 0.514 | 0.295 | – |
| **SAP-TF, no pre-training** | **0.822** | **0.578** | **0.648** | **0.143** | – |

The metrics of the pure and hybrid models are computed from their pooled confusion matrices. For the pure Transformer, accuracy per held-out pump ranges from 64.13 % (pump 4) to 90.67 % (pump 2).

## Where the models look

![Class-token attention over the 0–4X order axis for Ding-TF and SAP-TF, per true class](../../docs/fig/transformer_attention.png)

Attention of the [CLS] token over the order axis, averaged per true class on the held-out pumps. Without hand-crafted features, both recipes concentrate on 1X; Ding-TF also attends to 0.5X and the sub-synchronous region.

## Interpretation

With about 121,000–125,000 trainable parameters and only 10 training pumps per fold, the encoders fit pump-specific patterns that do not transfer to the held-out pump (over-fitting). Pre-training on the same pumps lowered macro-F1 from 0.578 to 0.474, which suggests that the number of pumps, rather than the architecture, limits performance.

## Source

Transformer workstream decks [*Pure Transformer for ESP Fault Classification*](Pure_Transformer_ESP_Fault_Classification.pptx) and [*CNN-Transformer Hybrid Deep Learning Model*](CNN_Transformer_Hybrid_Model.pptx) (pure and hybrid models), and the transformer section of the team presentation (Ding-TF, SAP-TF, attention analysis), December 2026.

## Original documents

- [Pure Transformer for ESP Fault Classification](Pure_Transformer_ESP_Fault_Classification.pptx) (slides)
- [CNN-Transformer Hybrid Deep Learning Model](CNN_Transformer_Hybrid_Model.pptx) (slides)
- [Transformer encoder and hybrid: development](Transformer_Encoder_and_Hybrid_Development.pptx) (slides; first versions on a random split)
- [Team presentation](../documents/Team_Presentation_ESP_Fault_Diagnosis.pdf), transformer section (Ding-TF, SAP-TF, attention)

Besides the pump-held-out results summarised above, the original documents also report development-stage results on a random split, in which spectra of the same pump appear in training and test. Those numbers are kept only as the record of the work; they are not part of the benchmark and are not compared with the results in this repository.

## References

1. A. Vaswani et al., "Attention is all you need," NeurIPS 30 (2017). [proceedings](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
2. Y. Ding, M. Jia, Q. Miao, Y. Cao, Mechanical Systems and Signal Processing 168, 108616 (2022). [doi:10.1016/j.ymssp.2021.108616](https://doi.org/10.1016/j.ymssp.2021.108616)
3. V. Gialis, M. Metz, D. Esteve, A. Soualhi, "Spectral Aliasing Pretext," arXiv:2608.05705 (2026). [arXiv](https://arxiv.org/abs/2608.05705)
