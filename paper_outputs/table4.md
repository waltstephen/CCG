| Setting | Value | mAP | Rare-F1@20 |
|---|---|:-:|:-:|
| γ (prior mix of co-occurrence and label semantics in w̃) | 0.2 | 95.77 | 91.86 |
|  | **0.5** | 95.49 | **92.70** |
|  | 0.8 | 95.89 | 90.71 |
| η (rare-edge factor in L_causal) | 1.0 | 95.77 | 92.28 |
|  | **1.5** | 95.49 | 92.70 |
|  | 2.0 | 95.58 | **92.80** |
|  | 2.5 | 95.24 | 92.41 |
| γ_R (final counterfactual-reward weight) | 0.5 | 95.88 | 91.59 |
|  | **1.0** | 95.49 | **92.70** |
|  | 1.5 | 95.89 | 92.13 |
| M (CIL views per document) | 1 | 95.34 | 91.71 |
|  | **3** | 95.49 | **92.70** |
|  | 5 | 95.65 | 92.29 |
