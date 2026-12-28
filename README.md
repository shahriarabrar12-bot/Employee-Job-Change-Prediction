# Employee Job Change Prediction
MIS444 - Predictive Analytics in Business

## Problem
Classification: predict whether an enrollee is looking for a job change (1) or not (0).

## Data
From Kaggle: `aug_train.csv` (19,158 rows), `aug_test.csv` (2,129 rows), `sample_submission.csv`.

## Method
1. **Preprocessing:** missing values kept as "Unknown" or median imputed with a flag, 49 repeated profiles removed, `10/49` fixed to `10-49`, `training_hours` capped by IQR, ordinal / one-hot / target encoding, scaling.
2. **EDA:** target balance, distributions, job change rate by category, correlation.
3. **Feature selection:** mutual information, chi-square, random forest importance and CV by number of features.
4. **Models:** Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting (80/20 stratified split, 5-fold CV).
5. **Optimization:** randomized search and threshold tuning.

## Results (test split)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.767 | 0.523 | 0.749 | 0.616 | 0.798 |
| KNN | 0.792 | 0.596 | 0.508 | 0.548 | 0.792 |
| Decision Tree | 0.731 | 0.461 | 0.461 | 0.461 | 0.641 |
| Random Forest | 0.793 | 0.573 | 0.663 | 0.615 | 0.795 |
| Gradient Boosting | 0.801 | 0.605 | 0.586 | 0.595 | 0.804 |
| **Random Forest (tuned, threshold 0.53)** | 0.796 | 0.571 | 0.734 | 0.642 | 0.807 |

Strongest predictors: city development index, company size, city and company type.

## Business Insights and Recommendations
*To be written.*

## Files
- `Employee_Job_Change_Prediction.ipynb` - full project
- `data/` - dataset
- `outputs/submission.csv` - predictions for the test file

## How to run
```
pip install -r requirements.txt
jupyter notebook Employee_Job_Change_Prediction.ipynb
```
