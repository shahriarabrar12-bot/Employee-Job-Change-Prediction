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
**Key predictors and their impact**
- **City development index** was the strongest predictor. People from less developed cities (index 0.65 or below) showed a much higher job change rate, about 58%.
- **Company size** was second. People with no company size recorded had a higher rate (about 41%) than those with one (about 18%).
- **City** and **company type** also mattered. Missing company type went with a higher rate too.
- Training hours and gender added very little to the prediction.

**How businesses can use the model**
- Find people who may be looking for a new job and talk with them early.
- Offer them training, career growth and better opportunities.
- Plan hiring ahead for places where more people may leave.
- Use the result only as a guide. No one should be rejected or punished because of it.

**Limitations and possible improvements**
- Precision is about 57%, so many flagged people are not actually looking.
- Company size and type have many missing values.
- The data does not show salary or job satisfaction.
- These are patterns in the data, not proof of cause.
- The model can be improved with more complete data, more features, testing other models and checking fairness across groups such as gender.

## Files
- `Employee_Job_Change_Prediction.ipynb` - full project
- `data/` - dataset
- `outputs/submission.csv` - predictions for the test file

## How to run
```
pip install -r requirements.txt
jupyter notebook Employee_Job_Change_Prediction.ipynb
```
