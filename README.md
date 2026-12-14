# E-Commerce Insights Analyzer

Data mining on a scraped e-commerce product catalogue: cleaning, exploratory analysis, anomaly detection, then classification and a small prediction function.

Course project for Data Mining Analytics. The notebook header in this copy lists the two students who worked on it.

## Dataset

617 products and 23 columns: `price`, `old_price`, `discount_percent`, `rating`, `reviews_count`, `category_main`, `category_sub`, `availability`, `seller_name`, `return_policy`, `date_scraped`, and text fields such as description and specifications. The CSV is not included in this repository.

## What the notebook does

1. **Data understanding**: shape, dtypes, summary statistics, missing values, distributions of the numeric columns, price by main category.
2. **Cleaning**: no duplicate rows; three columns dropped for being more than 50% empty (`brand`, `review_snippet`, `warranty`); numeric gaps filled with the median and categorical gaps with the mode; price outliers removed with the IQR rule.
3. **Feature preparation**: date features (year, month, day, weekday) from `date_scraped`, label encoding of the categorical columns, standardization of the numeric features, and min-max scaling of `price`.
4. **Anomaly detection**: One-Class SVM (`nu=0.05`) and Local Outlier Factor (`n_neighbors=20`, `contamination=0.05`), both trained on the numeric features.
5. **Classification**: target `has_discount` (`discount_percent > 0`). Random Forest, Logistic Regression and XGBoost, then GridSearchCV for each.
6. **Evaluation**: confusion matrices, ROC curves, comparison on accuracy and ROC-AUC, error analysis on the misclassified rows.
7. **Deployment**: a `predict_product_category` style function that takes one product's fields and returns a prediction.

## Results (from the notebook outputs)

Anomaly detection on the training set: One-Class SVM flagged **215** rows, LOF flagged **20**.

Classification of `has_discount`, before tuning:

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.60 |
| Random Forest | 0.78 |
| XGBoost | 0.85 |

After GridSearchCV, on the 124-row test set:

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.621 | 0.724 |
| Random Forest | 0.790 | 0.892 |
| XGBoost | 0.839 | 0.920 |

XGBoost was picked as the best model by ROC-AUC. It misclassified 20 of the 124 test rows.

## Limits worth knowing

- The dataset is small. After outlier removal there are 617 rows in total, split into 493 for training and 124 for testing, so a single percentage point of accuracy is one or two products. Treat the ranking of the models as a signal, not a settled result.
- The anomaly models are unsupervised and unlabelled, so their output is a count of flagged rows, not a validated hit rate.
- The notebook also contains a "model selection" markdown block written for a generic regression task; the actual work in the cells is the classification described above.

## Tools

Python, pandas, NumPy, scikit-learn (OneClassSVM, LocalOutlierFactor, RandomForest, LogisticRegression, GridSearchCV, metrics), XGBoost, Matplotlib, Seaborn.

## How to run

```
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
```

Put `ecommerce_bigdata_augmented_shuffled.csv` next to the notebook, then open `ecommerce_data_mining.ipynb` and run all cells.
