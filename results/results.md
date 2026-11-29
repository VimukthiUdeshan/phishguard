### URL (test set)

| Model | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---|---|---|---|---|
| LogReg (char 3-5gram TF-IDF) | 0.9014 | 0.9452 | 0.9228 | 0.9925 | 0.0240 |
| RandomForest (handcrafted) | 0.8836 | 0.7982 | 0.8387 | 0.9709 | 0.0244 |
| XGBoost (handcrafted) | 0.7166 | 0.8977 | 0.7970 | 0.9697 | 0.0823 |
| DistilBERT (fine-tuned) | 0.9401 | 0.9292 | 0.9346 | 0.9925 | 0.0137 |

### SMS (test set)

| Model | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---|---|---|---|---|
| LogReg (TF-IDF) | 0.9783 | 0.9184 | 0.9474 | 0.9930 | 0.0029 |
| RandomForest (TF-IDF) | 1.0000 | 0.7551 | 0.8605 | 0.9866 | 0.0000 |
| XGBoost (TF-IDF) | 0.9762 | 0.8367 | 0.9011 | 0.9600 | 0.0029 |
| DistilBERT (fine-tuned) | 1.0000 | 0.9286 | 0.9630 | 0.9941 | 0.0000 |
