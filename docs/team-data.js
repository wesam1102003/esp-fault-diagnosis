/* Team results. Every number is copied from the team's own result files in new_data/
   (slides and reports dated 23 Nov - 10 Dec 2026); confusion matrices were re-checked:
   accuracy, macro-F1 and per-class scores recomputed from the matrices match the slides. */
window.TEAM = {
  classes: ["Faulty sensor", "Misalignment", "Normal", "Rubbing", "Unbalance"],

  /* ---------------- Transformers (spectrum input, 12,103 bins) ---------------- */
  transformers: {
    models: [
      { id: "encoder", name: "Encoder-only Transformer", split: "random 70/15/15", tokens: "379 patches of 32 (+25 padding)", layers: 3, heads: 4, d: 64, ff: 128, dropout: 0.1, params: null,
        train: "weighted cross-entropy, AdamW lr 1e-4, wd 1e-4, ≤50 epochs, patience 10, best val macro-F1" },
      { id: "hybrid1", name: "Hybrid CNN-Transformer v1", split: "random 70/15/15", tokens: "2 Conv1D blocks (1→32→64, stride 2) → 3,026 steps", layers: 2, heads: 4, d: 64, ff: 128, dropout: 0.2, params: null,
        train: "cross-entropy + WeightedRandomSampler, AdamW lr 1e-4, batch 16, ≤40 epochs, patience 8" },
      { id: "pure", name: "Pure Transformer", split: "leave-one-pump-out (11 folds)", tokens: "757 patches of 16", layers: 2, heads: 4, d: 64, ff: 128, dropout: 0.2, params: 121221,
        train: "cross-entropy, AdamW lr 1e-4, batch 8, ≤40 epochs, patience 8, clip 1.0, best val macro-F1" },
      { id: "hybrid2", name: "Hybrid CNN-Transformer v2", split: "leave-one-pump-out (11 folds)", tokens: "Conv1D 1→16→32 + 3 poolings, 1×1 conv to 64 → 756 steps", layers: 2, heads: 4, d: 64, ff: 128, dropout: 0.2, params: 124997,
        train: "cross-entropy + WeightedRandomSampler, AdamW lr 1e-4, batch 8, ≤40 epochs, patience 8, clip 1.0" }
    ],
    // rows = true class, cols = predicted, order = classes above
    cm: {
      encoder: [[1,0,43,0,0],[1,0,10,0,0],[21,0,699,0,0],[2,0,42,0,0],[3,0,83,0,0]],
      hybrid1: [[31,0,4,8,1],[0,1,1,1,8],[0,8,573,38,101],[0,0,13,30,1],[0,0,28,3,55]],
      pure:    [[232,2,26,34,1],[5,1,30,11,23],[128,16,3956,208,493],[60,3,89,130,8],[2,3,124,25,422]],
      hybrid2: [[65,8,90,97,35],[4,0,41,9,16],[23,48,4371,106,253],[12,7,117,148,6],[0,25,147,1,403]]
    },
    // Pure Transformer, per held-out pump
    pureFolds: [
      { pump: 0, n: 252, acc: 0.8413, f1all: 0.3039, f1present: 0.7598, val: 0.7544, epoch: 20 },
      { pump: 1, n: 747, acc: 0.8581, f1all: 0.5230, f1present: 0.6537, val: 0.7503, epoch: 33 },
      { pump: 2, n: 300, acc: 0.9067, f1all: 0.4665, f1present: 0.5831, val: 0.7067, epoch: 17 },
      { pump: 3, n: 420, acc: 0.8857, f1all: 0.5047, f1present: 0.6308, val: 0.6628, epoch: 20 },
      { pump: 4, n: 800, acc: 0.6413, f1all: 0.4410, f1present: 0.4410, val: 0.7021, epoch: 15 },
      { pump: 5, n: 830, acc: 0.8386, f1all: 0.4937, f1present: 0.6172, val: 0.6928, epoch: 31 },
      { pump: 6, n: 378, acc: 0.6799, f1all: 0.3956, f1present: 0.6594, val: 0.7261, epoch: 20 },
      { pump: 7, n: 684, acc: 0.7895, f1all: 0.2816, f1present: 0.7041, val: 0.6906, epoch: 19 },
      { pump: 8, n: 486, acc: 0.8580, f1all: 0.5088, f1present: 0.8479, val: 0.6947, epoch: 15 },
      { pump: 9, n: 421, acc: 0.6675, f1all: 0.2570, f1present: 0.3212, val: 0.7293, epoch: 16 },
      { pump: 10, n: 714, acc: 0.7563, f1all: 0.2613, f1present: 0.4354, val: 0.7436, epoch: 17 }
    ],
    // Paper-recipe transformers on 0-4X spectrum, 94 patches of 16, leave-one-pump-out
    recipes: [
      { name: "Ding-TF (after Ding et al. 2022)", acc: 0.816, f1: 0.564, bacc: 0.640, fpr: 0.157 },
      { name: "Ding-TF, paper settings, 100 epochs", acc: 0.792, f1: 0.504, bacc: 0.604, fpr: 0.171 },
      { name: "SAP-TF (after Gialis et al. 2026), pre-trained", acc: 0.713, f1: 0.474, bacc: 0.615, fpr: 0.290 },
      { name: "SAP-TF, linear probe", acc: 0.678, f1: 0.434, bacc: 0.514, fpr: 0.295 },
      { name: "SAP-TF, no pre-training", acc: 0.822, f1: 0.578, bacc: 0.648, fpr: 0.143 }
    ]
  },

  /* ---------------- Classical ML, leave-one-pump-out ---------------- */
  classical: [
    { model: "RF", set: "A (7 features)", acc: 0.9143, f1: 0.7147, bacc: 0.6839, fpr: 0.0381 },
    { model: "RF", set: "B (6 harmonic peaks)", acc: 0.8006, f1: 0.4657, bacc: 0.4591, fpr: 0.1239 },
    { model: "RF", set: "A+B", acc: 0.9004, f1: 0.6377, bacc: 0.6056, fpr: 0.0392 },
    { model: "XGB", set: "A (7 features)", acc: 0.9077, f1: 0.7269, bacc: 0.7483, fpr: 0.0608 },
    { model: "XGB", set: "B (6 harmonic peaks)", acc: 0.7752, f1: 0.5185, bacc: 0.5410, fpr: 0.1781 },
    { model: "XGB", set: "A+B", acc: 0.8937, f1: 0.7149, bacc: 0.7464, fpr: 0.0810 }
  ],
  paperCompare: [
    { metric: "Accuracy", paper: "91.47%", random: "94.56%", lopo: "90.77%" },
    { metric: "Balanced accuracy", paper: "90.20%", random: "88.14%", lopo: "74.83%" },
    { metric: "Macro-F1", paper: "not reported", random: "85.48%", lopo: "72.69%" },
    { metric: "Normal false-positive rate", paper: "~20%", random: "4.33%", lopo: "6.08%" }
  ],

  /* ---------------- Few-shot (new pump, K labelled samples per class) ---------------- */
  fewshot: {
    ladder: [ // Random Forest, 5-shot
      { step: "No samples, all 5 classes", f1: 0.723, bacc: 0.762, mis: 0.493 },
      { step: "+ classes present in the pump known", f1: 0.784, bacc: 0.788, mis: 0.493 },
      { step: "+ 5 labelled samples of the pump", f1: 0.812, bacc: 0.859, mis: 0.660 }
    ],
    main: [
      { name: "Random Forest, no samples", f1: 0.723, acc: 0.909, bacc: 0.762, fa: 0.071, mis: 0.493 },
      { name: "1-shot: Random Forest + 1 sample", f1: 0.797, acc: 0.928, bacc: 0.812, fa: 0.056, mis: 0.538 },
      { name: "1-shot: few-shot model", f1: 0.788, acc: 0.930, bacc: 0.805, fa: 0.048, mis: 0.550 },
      { name: "5-shot: Random Forest + 5 samples", f1: 0.812, acc: 0.929, bacc: 0.859, fa: 0.065, mis: 0.660 },
      { name: "5-shot: few-shot model", f1: 0.805, acc: 0.927, bacc: 0.861, fa: 0.063, mis: 0.717 }
    ],
    versions: [ // 5-shot
      { name: "Global prototypes, 5-shot (first version)", f1: 0.755, bacc: 0.832, fa: 0.088, mis: 0.58 },
      { name: "Embedding + LR, 0-shot", f1: 0.768, bacc: 0.821, fa: 0.069, mis: 0.55 },
      { name: "Embedding + LR, 5-shot, support weight 10, no prior shift", f1: 0.746, bacc: 0.894, fa: 0.136, mis: 0.80 },
      { name: "Final, 5-shot: support weight 3, prior shift τ = 0.5", f1: 0.805, bacc: 0.861, fa: 0.063, mis: 0.71 }
    ],
    random: [ // 10 stratified 75/25 splits
      { name: "Random forest", f1: 0.879, sd: 0.009, acc: 0.949, fa: 0.048, mis: 0.822 },
      { name: "Boosted trees", f1: 0.878, sd: 0.014, acc: 0.955, fa: 0.034, mis: 0.787 },
      { name: "Few-shot: embedding + LR + prior", f1: 0.858, sd: 0.010, acc: 0.947, fa: 0.037, mis: 0.822 },
      { name: "Few-shot: global prototypes + prior", f1: 0.855, sd: 0.015, acc: 0.947, fa: 0.036, mis: 0.822 },
      { name: "kNN", f1: 0.845, sd: 0.012, acc: 0.944, fa: 0.026, mis: 0.684 },
      { name: "Few-shot: embedding + LR, no prior", f1: 0.813, sd: 0.011, acc: 0.917, fa: 0.089, mis: 0.902 },
      { name: "Few-shot: global prototypes, no prior", f1: 0.779, sd: 0.017, acc: 0.898, fa: 0.112, mis: 0.914 },
      { name: "Logistic regression (features)", f1: 0.722, sd: 0.014, acc: 0.866, fa: 0.145, mis: 0.930 }
    ],
    perClassRF5: [ // RF + 5 samples, 3 support draws, macro-F1 0.816
      { cls: "Normal", share: "81%", p: 0.98, r: 0.94, f1: 0.96 },
      { cls: "Unbalance", share: "9%", p: 0.86, r: 0.97, f1: 0.91 },
      { cls: "Faulty sensor", share: "4.5%", p: 0.96, r: 0.95, f1: 0.95 },
      { cls: "Rubbing", share: "4.4%", p: 0.47, r: 0.76, f1: 0.58 },
      { cls: "Misalignment", share: "1%", p: 0.68, r: 0.68, f1: 0.68 }
    ]
  },


  /* ---------------- Cross-paradigm comparison (leave-one-pump-out macro-F1) ---------------- */
  compare: {
    zero: [ // no labelled spectra of the test pump
      ["XGBoost, 7 features", "classical", 0.727], ["Random Forest, 7 features", "classical", 0.715],
      ["iCaRL, integrated benchmark", "continual", 0.679], ["CL joint training (upper bound)", "continual", 0.671], ["SLDA, integrated benchmark", "continual", 0.667], ["SAP-TF, no pre-training", "transformer", 0.578],
      ["iCaRL, 26-method benchmark", "continual", 0.567], ["Ding-TF", "transformer", 0.564], ["Dynamic expansion (CL)", "continual", 0.560],
      ["GDumb (CL)", "continual", 0.548], ["Pure Transformer", "transformer", 0.4934], ["SAP-TF, pre-trained", "transformer", 0.474],
      ["Hybrid CNN-Transformer v2", "transformer", 0.4639], ["CL fine-tune (lower bound)", "continual", 0.253]
    ],
    five: [ // 5 labelled spectra per class of the test pump
      ["LightGBM, 45 features + 5 samples (integrated benchmark)", "classical", 0.825], ["Random Forest + 5 samples (classes of the pump known)", "classical", 0.812], ["Few-shot model, 5-shot (classes of the pump known)", "fewshot", 0.805],
      ["CL joint + P7 adaptation", "continual", 0.764], ["Dynamic expansion + P7", "continual", 0.745], ["MEMO + P7", "continual", 0.736],
      ["DER++ + P7", "continual", 0.693], ["CL fine-tune + P7", "continual", 0.650], ["ER + P7", "continual", 0.569]
    ],
    one: [
      ["Random Forest + 1 sample (classes of the pump known)", "classical", 0.797], ["Few-shot model, 1-shot (classes of the pump known)", "fewshot", 0.788]
    ],
    mis: [ // Misalignment recall, leave-one-pump-out; star = used labelled spectra of the test pump
      ["FOSTER (CL)", 0.949, false], ["SLDA, integrated benchmark", 0.857, false], ["iCaRL, integrated benchmark", 0.852, false], ["GDumb (CL)", 0.763, false], ["Few-shot model, 5-shot", 0.717, true], ["LUCIR (CL)", 0.711, false],
      ["iCaRL (CL)", 0.671, false], ["Random Forest + 5 samples", 0.660, true], ["XGBoost, 7 features", 0.54, false],
      ["CL joint training", 0.237, false], ["Ding-TF", 0.04, false], ["Pure Transformer", 0.0143, false], ["Hybrid CNN-Transformer v2", 0.0, false]
    ],
    drop: [ // macro-F1 random split vs leave-one-pump-out
      ["Random Forest, 7 features", 0.875, 0.715], ["XGBoost, 7 features", 0.855, 0.727], ["CL joint training", 0.819, 0.671],
      ["SAP-TF, pre-trained", 0.758, 0.474], ["Ding-TF", 0.720, 0.564]
    ]
  },
  /* ---------------- Continual learning benchmark (26 methods) ---------------- */
  cl: {
    // S1, P3 (leave-one-pump-out), 5 seeds; sd = std over seeds; vs = Holm-corrected Wilcoxon vs ER on 11 pump blocks
    board: [
      ["joint","bound","FAITHFUL",0.671,0.026,0.904,0.660,0.237,0.463,0.000,7.6,0.05,"better"],
      ["cumulative","bound","FAITHFUL",0.667,0.018,0.897,0.687,0.297,0.396,0.042,22.3,0.05,"better"],
      ["icarl","replay","FAITHFUL",0.567,0.024,0.789,0.576,0.671,0.483,0.099,11.8,0.05,"n.d."],
      ["dyn_expand","architecture","ADAPTED",0.560,0.024,0.844,0.606,0.260,0.700,0.098,18.2,0.16,"better"],
      ["gdumb","replay","FAITHFUL",0.548,0.025,0.754,0.551,0.763,0.541,0.065,0.8,0.05,"n.d."],
      ["memo","architecture","ADAPTED",0.540,0.030,0.884,0.560,0.000,0.312,0.038,21.1,0.11,"better"],
      ["expert_gate","architecture","ADAPTED",0.488,0.049,0.774,0.525,0.357,0.422,0.102,13.7,0.30,"n.d."],
      ["lucir","regularisation","FAITHFUL",0.471,0.045,0.672,0.484,0.711,0.505,0.268,13.0,0.07,"n.d."],
      ["er","replay","FAITHFUL",0.464,0.031,0.809,0.438,0.280,0.316,0.289,22.7,0.05,"reference"],
      ["balanced_er","replay","FAITHFUL",0.434,0.032,0.698,0.465,0.000,0.709,0.191,7.5,0.04,"n.d."],
      ["foster","architecture","ADAPTED",0.408,0.029,0.800,0.401,0.949,0.291,0.391,38.7,0.06,"n.d."],
      ["der_plus","replay","FAITHFUL",0.395,0.045,0.721,0.373,0.000,0.196,0.167,21.1,0.05,"n.d."],
      ["asbr_cl","paper","ADAPTED",0.378,0.008,0.675,0.440,0.000,0.257,0.184,16.1,0.04,"n.d."],
      ["scil","paper","INSPIRED-BY",0.374,0.049,0.790,0.375,0.000,0.034,0.144,25.7,0.05,"n.d."],
      ["dggn_fscfd","paper","INSPIRED-BY",0.351,0.027,0.269,0.340,0.291,0.383,0.443,9.4,0.04,"n.d."],
      ["uciln","paper","INSPIRED-BY",0.301,0.023,0.713,0.313,0.000,0.001,0.192,35.0,0.04,"n.d."],
      ["agem","replay","FAITHFUL",0.282,0.029,0.565,0.336,0.000,0.347,0.280,48.0,0.05,"worse"],
      ["lwf","regularisation","FAITHFUL",0.257,0.011,0.798,0.278,0.000,0.000,0.282,10.0,0.04,"worse"],
      ["si","regularisation","FAITHFUL",0.254,0.037,0.595,0.303,0.000,0.000,0.242,7.6,0.04,"worse"],
      ["finetune","bound","FAITHFUL",0.253,0.032,0.592,0.303,0.000,0.000,0.242,5.4,0.05,"worse"],
      ["online_ewc","regularisation","FAITHFUL",0.253,0.038,0.590,0.300,0.000,0.000,0.248,6.2,0.05,"worse"],
      ["der","replay","FAITHFUL",0.250,0.028,0.579,0.242,0.223,0.006,0.425,38.9,0.05,"worse"],
      ["risca_replay","paper","INSPIRED-BY",0.235,0.031,0.140,0.237,0.214,0.056,0.651,19.2,0.04,"n.d."],
      ["cir_buffer","paper","ADAPTED",0.174,0.043,0.264,0.217,0.000,0.002,0.408,11.2,0.04,"worse"],
      ["mas","regularisation","FAITHFUL",0.091,0.038,0.121,0.087,0.406,0.052,0.788,11.0,0.05,"worse"],
      ["ewc","regularisation","FAITHFUL",0.007,0.001,0.005,0.004,0.034,0.088,0.824,7.4,0.04,"worse"]
    ],
    names: {
      joint: ["Joint training", "Upper bound: one model trained on all classes at once"],
      cumulative: ["Cumulative retraining", "Upper bound: retrains on all data seen so far at every stage"],
      icarl: ["iCaRL", "Incremental Classifier and Representation Learning: herding memory, distillation and a nearest-class-mean classifier"],
      dyn_expand: ["DER (expandable)", "Dynamically Expandable Representation (Yan et al., 2021): a new feature extractor per stage, old ones frozen"],
      gdumb: ["GDumb", "Greedy sampler and Dumb learner: class-balanced memory, retrained from scratch on the memory only"],
      memo: ["MEMO", "Memory-efficient Expandable Model (Zhou et al., 2023): only the deep layers are added per stage"],
      expert_gate: ["Expert Gate", "Expert Gate (Aljundi et al., 2017): one expert per stage, an autoencoder per stage selects the expert; no memory"],
      lucir: ["LUCIR", "Learning a Unified Classifier Incrementally via Rebalancing: cosine classifier, feature distillation, margin loss, memory"],
      er: ["ER", "Experience Replay: reservoir memory, old samples mixed into each batch (reference method)"],
      balanced_er: ["Balanced ER", "Experience Replay with a class-balanced memory (equal slots per class)"],
      foster: ["FOSTER", "Feature Boosting and Compression: expands with a new branch, then compresses back into one model"],
      der_plus: ["DER++", "Dark Experience Replay++: replays stored logits plus the true labels of memory samples"],
      asbr_cl: ["ASBR-CL", "ASBR-CL (Li & Zhu, 2026): class-balanced memory with an old/new balance"],
      scil: ["SCIL", "SCIL (Li, Malialis, Polycarpou, 2026): replay with an entropy-based memory filter"],
      dggn_fscfd: ["DGGN", "DGGN (Yang et al., 2025): replay plus a pull towards old class means"],
      uciln: ["UCILN", "UCILN (Zhan et al., IEEE TIM 2025): replay plus a contrastive term"],
      agem: ["A-GEM", "Averaged Gradient Episodic Memory: projects the gradient so the loss on memory samples does not increase"],
      lwf: ["LwF", "Learning without Forgetting: distils the old model's outputs on new data"],
      si: ["SI", "Synaptic Intelligence: weight importance measured along the training path"],
      finetune: ["Fine-tuning", "Lower bound: trains on each stage in turn, nothing kept"],
      online_ewc: ["Online EWC", "Elastic Weight Consolidation with one running importance estimate"],
      der: ["DER (Dark ER)", "Dark Experience Replay: replays memory samples with their stored logits"],
      risca_replay: ["Risca replay", "Risca et al. (2025): replay plus an MMD term"],
      cir_buffer: ["CIR buffer", "Class-Incremental Learning with Repetition (Hemati et al., 2023): memory that favours rare classes"],
      mas: ["MAS", "Memory Aware Synapses: importance from the output's sensitivity to each weight"],
      ewc: ["EWC", "Elastic Weight Consolidation: penalises changes to weights important for old stages (Fisher information)"]
    },
    boardCols: ["method","family","label","f1P3","sd","accP3","f1P2","misRec","rubRec","forget","time","latency","vsER"],
    friedman: { chi2: 214.82, p: "4.2e-32" },
    // Macro-F1 across protocols/scenarios; null = not reported
    robust: {
      cols: ["P4", "P5 (25 % data)", "S3 domain, P3", "S5 stream, P3", "P7 5-shot, P3"],
      rows: [
        ["joint",[0.732,0.672,0.678,0.685,0.764]],
        ["dyn_expand",[0.679,0.648,0.609,0.510,0.745]],
        ["icarl",[0.648,0.570,0.569,0.565,0.615]],
        ["gdumb",[0.608,0.567,0.502,0.569,0.627]],
        ["memo",[0.633,0.561,0.579,0.472,0.736]],
        ["expert_gate",[0.578,0.519,0.640,0.341,null]],
        ["lucir",[0.557,0.483,0.657,0.368,0.638]],
        ["er",[0.534,0.510,0.557,0.390,0.569]],
        ["balanced_er",[0.554,0.446,0.614,0.464,0.578]],
        ["der_plus",[0.479,0.365,0.519,0.341,0.693]],
        ["foster",[0.407,0.361,0.550,0.299,0.603]],
        ["asbr_cl",[0.540,0.350,0.573,0.301,0.665]],
        ["scil",[0.496,0.393,0.588,0.450,0.659]],
        ["dggn_fscfd",[0.481,0.369,0.639,0.314,0.542]],
        ["finetune",[0.417,0.309,0.450,0.361,0.650]]
      ]
    },
    memory: { sizes: [20,50,100,200,500], rows: [
      ["gdumb",[0.450,0.548,0.580,0.622,0.649]],
      ["icarl",[0.548,0.567,0.566,0.567,0.586]],
      ["er",[0.350,0.464,0.416,0.498,0.506]],
      ["balanced_er",[0.397,0.434,0.457,0.475,0.465]],
      ["dggn_fscfd",[0.218,0.351,0.300,0.349,0.360]]
    ]},
    inputs: { cols: ["Tabular (MLP)", "Spectrum band (1-D CNN)", "Harmonic patches (transformer)"], rows: [
      ["joint",[0.671,0.398,0.361]],
      ["icarl",[0.567,0.325,0.387]],
      ["gdumb",[0.548,0.256,0.231]],
      ["er",[0.464,0.259,0.219]],
      ["dggn_fscfd",[0.351,0.160,0.080]],
      ["finetune",[0.253,0.197,0.260]]
    ]},
    imbalance: [
      { method: "er", best: "balanced_both", bestF1: 0.586, none: 0.446, verdict: "not distinguishable" },
      { method: "gdumb", best: "focal loss", bestF1: 0.590, none: 0.562, verdict: "better" },
      { method: "cumulative", best: "effective_number", bestF1: 0.689, none: 0.661, verdict: "not distinguishable" }
    ],
    audit: [
      { method: "asbr_cl", paper: "Class-balanced memory, fixed 0.5 old/new replay ratio", gap: "Ratio done by a loss weight (0.67 at stage 2)", label: "ADAPTED" },
      { method: "cir_buffer", paper: "ER-FA: memory share inverse to class frequency over stages", gap: "Different rule; on S1 the paper's rule equals a balanced memory", label: "ADAPTED" },
      { method: "dggn_fscfd", paper: "Two ResNet-18 branches, cross-attention, balanced random forest", gap: "None of these parts", label: "INSPIRED-BY" },
      { method: "risca_replay", paper: "Per-domain classifiers, boosting-style domain choice, 10 % replay", gap: "An MMD term not in the paper", label: "INSPIRED-BY" },
      { method: "scil", paper: "Autoencoder + MLP, novelty detection, SMOTE", gap: "An entropy filter not in the paper", label: "INSPIRED-BY" },
      { method: "uciln", paper: "Domain alignment, semi-frozen incremental part (abstract only)", gap: "Neither part", label: "INSPIRED-BY" }
    ]
  }
};
