# Customer Churn Prediction

Logistic regression implemented from scratch (sigmoid, regularized
cross-entropy cost and gradient, gradient descent) to predict which
telecom customers will churn, compared against scikit-learn.

## Data
IBM Telco Customer Churn dataset: 7,043 customers, target `Churn`
(26.5% Yes). 11 rows with blank `TotalCharges` dropped, `customerID`
removed, text columns one-hot encoded into 30 numeric features.

## Method
- 60/20/20 train/validation/test split with stratification, so every
  set keeps the same 26.6% churn rate
- Z-score scaling with mean and std from the training set only
- Regularization strength chosen on the validation set
  (lambda 0-10 nearly identical; large lambda hurts recall)
- Decision threshold chosen as a business decision: at 0.3 the model
  catches about 80% of churners, accepting more false alarms, because
  losing a customer costs more than a retention offer

## Results (test set, threshold 0.3)
| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| From scratch | 0.759 | 0.531 | 0.802 |
| scikit-learn LogisticRegression | 0.758 | 0.529 | 0.802 |

Baseline "nobody churns": 73.4% accuracy, 0% recall.

Strongest signals: longer tenure and one/two-year contracts reduce
churn risk; fiber optic service and electronic check payment are
associated with higher churn (association, not causation).
