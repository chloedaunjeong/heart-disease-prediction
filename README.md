# Heart Disease Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chloedaunjeong/heart-disease-prediction/blob/main/heart_disease_prediction.ipynb)

A binary classifier that predicts heart disease from 13 clinical features. I compared five tree-based ensemble models, tuned each one two ways, and used SHAP to explain the final model's predictions.

## Data

- 1,025 patient records, 13 features (age, sex, chest pain type, resting blood pressure, cholesterol, max heart rate, ST depression, number of major vessels, thalassemia and others)
- Target: heart disease (55%) vs no heart disease (45%), so the classes are roughly balanced
- No missing values
- Stratified 80/20 split: 820 training and 205 test records

## Approach

1. **EDA.** Target balance, feature distributions and relationships with the target.
2. **Baseline models.** Random Forest, Extra Trees, XGBoost, LightGBM and CatBoost, compared with 5-fold stratified cross-validation (CV accuracy 0.852 to 0.862).
3. **Hyperparameter tuning.** Tuned every model with GridSearchCV and with Optuna (TPE sampler), and kept the base, GridSearch and Optuna versions side by side.
4. **Before and after comparison.** Compared test accuracy at each stage before choosing a model.
5. **Explainability.** Feature importance, then SHAP summary, waterfall, force and decision plots for individual patients.

## Results

Test accuracy at each stage:

| Model | Base | GridSearch | Optuna | Best |
|---|---|---|---|---|
| Random Forest | 0.902 | 0.898 | 0.893 | 0.902 |
| Extra Trees | 0.873 | 0.898 | 0.849 | 0.898 |
| XGBoost | 0.868 | 0.888 | 0.898 | 0.898 |
| LightGBM | 0.898 | 0.883 | 0.893 | 0.898 |
| **CatBoost** | 0.893 | 0.898 | **0.907** | **0.907** |

**Final model:** CatBoost tuned with Optuna. Test accuracy 0.907, **F1 0.917**, **ROC-AUC 0.959**.

**What I learned:** tuning did not always help. Random Forest and LightGBM scored lower after tuning than with default settings, so I compared every stage instead of assuming the tuned model was better.

## Limitations and next steps

- The 1,025-row public version of this dataset is known to contain many duplicate patient records. I did not remove duplicates, so the same record may appear in both training and test data and the scores are likely optimistic.
- Next step: remove duplicates before splitting and re-run the comparison to get a more realistic estimate.
- This is a learning project, not a clinical tool.

## Tools

Python, Pandas, NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, Matplotlib, Seaborn, Google Colab
