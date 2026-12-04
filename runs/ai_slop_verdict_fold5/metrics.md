# Verdict-MQ ai_slop fold 5

| metric | value |
|---|---:|
| n | 48 |
| positives | 11 |
| all-human accuracy | 0.7708 |
| all-human PR-AUC / AP | 0.2292 |
| all-human Brier | 0.2292 |
| Accuracy @0.5 | 0.7917 |
| Alerts @0.65 | 2 |
| Alert rate @0.65 | 0.0417 |
| Precision @0.65 | 1.0000 |
| Recall @0.65 | 0.1818 |
| F1 @0.65 | 0.3077 |
| Miss rate @0.65 | 0.8182 |
| FP / FN @0.65 | 0 / 9 |
| PR-AUC / AP | 0.5476 |
| ROC-AUC | 0.6658 |
| Brier | 0.1569 |
| ECE | 0.1482 |

## Per-fold

| fold | n | positives | alerts | precision | recall | miss rate | F1 | PR-AUC / AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 48 | 11 | 2 | 1.0000 | 0.1818 | 0.8182 | 0.3077 | 0.5476 | 0.1569 |

## Cluster bootstrap

| metric | 95% interval |
|---|---:|
| f1 | [0.3077, 0.6316] |
| pr_auc | [0.2530, 0.8393] |
| roc_auc | [0.4333, 0.8684] |
| brier | [0.1037, 0.3652] |
| ece | [0.0808, 0.4089] |
