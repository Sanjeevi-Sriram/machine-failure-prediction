# Machine Failure Prediction

Predicts whether a machine will fail from its sensor readings, comparing logistic regression with random forest in scikit-learn.

## Results
Tested on 2,000 unseen rows containing 68 failures:

| Model | Accuracy | Failures found | Precision (failure) | Recall (failure) |
|---|---|---|---|---|
| Logistic regression, `max_iter=10` | 96.6% | 0 of 68 | 0.00 | 0.00 |
| Logistic regression, `max_iter=200` | 96.9% | 10 of 68 | 0.67 | 0.15 |
| **Random forest, 100 trees** | **98.4%** | **42 of 68** | **0.88** | **0.62** |

Only 3.4% of rows are failures, so a model can score 96.6% accuracy without finding any. Recall shows the real difference.

![Confusion matrices](images/confusion_matrices.png)

![Feature importance](images/feature_importance.png)

## Steps
1. Checked for missing values and duplicates, and removed ID columns
2. Removed the failure-type columns, which would leak the answer
3. Encoded product type (L, M, H) as 0, 1, 2
4. Split the data 80/20 with stratification
5. Trained logistic regression and chose `max_iter` with 5-fold cross-validation
6. Trained a random forest and compared both models

## Run it
```
pip install -r requirements.txt
```
Open `machine_failure_prediction.ipynb` in VS Code or Jupyter and run all cells.

## Limitations
The data is synthetic, the best model still misses 26 of 68 failures, and the results come from one train-test split.

## Data source
AI4I 2020 Predictive Maintenance Dataset (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C. Licensed under CC BY 4.0.
