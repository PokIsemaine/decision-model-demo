# Runpod AI reply fold-1 smoke; corrected F1

| metric | value |
|---|---:|
| n | 48 |
| positives | 12 |
| all-human accuracy | 0.7500 |
| all-human PR-AUC / AP | 0.2500 |
| all-human Brier | 0.2500 |
| Accuracy @0.5 | 0.5417 |
| Alerts @0.65 | 3 |
| Alert rate @0.65 | 0.0625 |
| Precision @0.65 | 0.0000 |
| Recall @0.65 | 0.0000 |
| F1 @0.65 | 0.0000 |
| Miss rate @0.65 | 1.0000 |
| FP / FN @0.65 | 3 / 12 |
| PR-AUC / AP | 0.1797 |
| ROC-AUC | 0.2269 |
| Brier | 0.2755 |
| ECE | 0.2896 |

## Per-fold

| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 12 | 3 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.1797 | 0.2755 |

## Cluster bootstrap

| metric | 95% interval |
|---|---:|
| f1 | [0.0000, 0.0000] |
| pr_auc | [0.0589, 0.5061] |
| roc_auc | [0.0623, 0.7778] |
| brier | [0.1691, 0.3788] |
| ece | [0.1952, 0.4925] |
