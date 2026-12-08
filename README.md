# Predicting Hospital Length of Stay with Machine Learning

**BA810 Supervised Machine Learning · Boston University Questrom · Team 2**

**[Slides →](BA810-Predicting-Hospital-Length-of-Stay-Slides.pdf)** · **[Notebook →](BA810-Predicting-Hospital-Length-of-Stay.ipynb)**

---

## The problem

Hospitals have to deliver high-quality care while staying efficient, and **length of stay (LOS)** drives both patient outcomes and costs. Today, most planning uses averages: a typical stay is about 3 days (median) or 5.8 days (mean), and staffing changes reactively. We built a regression model that predicts LOS **for each patient**, so hospitals can plan beds, staff and budgets ahead of time.

## Data

**NY SPARCS Hospital Inpatient Discharges** (New York State Department of Health): **2.19 million** inpatient records, 33 columns. It covers demographics, diagnosis and procedure codes, severity of illness, risk of mortality, payer, and charges and costs.

**Cleaning:**
- Removed non-numeric LOS values like "120+" and converted LOS to integers
- Dropped columns not useful for prediction and converted text fields to categories
- Built a preprocessing pipeline: median imputation and scaling for numeric features, one-hot encoding for categorical features
- 75 / 25 train-test split

## Models

We trained 5 models, tuned the 4 strongest with RandomizedSearchCV, then combined them.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Ridge Regression | 3.24 | 6.47 | 0.44 |
| Decision Tree (tuned) | 3.22 | 6.68 | 0.40 |
| Linear SVR (tuned) | 2.94 | 6.79 | 0.38 |
| LightGBM (tuned) | 2.88 | 6.06 | 0.51 |
| **Stacked model** | **2.88** | **6.09** | **0.50** |

The **stacking regressor** blends Ridge, Decision Tree, Linear SVR and LightGBM, with a linear regression combining their predictions.

## Key findings

- **The model predicts LOS within about 2.9 days on average** (MAE 2.88). Errors are larger for unusual, very long stays (RMSE 6.1).
- **Clinical severity is the strongest driver.** Severity of illness and risk of mortality dominate the top predictors.
- **Discharge needs matter.** Patients going to skilled nursing, home health or other complex discharges stay longer.
- **Demographics and payer add signal.** Age, gender, race/ethnicity, location and Medicare/Medicaid status all contribute.

## Recommendations for hospitals

- **Acuity-driven planning:** screen severity early and staff according to predicted acuity
- **Discharge coordination:** start discharge planning early and secure post-acute care for complex cases
- **Emergency flow:** keep buffer capacity and forecast ED cases separately from elective admissions
- **Reimbursement strategy:** plan capacity and budgets using payer-specific LOS patterns

## Limitations

- **Limited clinical detail:** no lab results or vitals, so the model can't capture full patient complexity
- **Skewed target:** many short stays and few very long ones make extreme cases harder to predict
- **Scale:** with about 2M rows, some tuning took around 55 minutes, so feature selection used a 10% sample and 3-fold CV

## Team

Anna Baldzikowski · Allison Kramer · Parisha Patel · Samuel Buelvas

## Tools and AI disclosure

Python, pandas, scikit-learn, LightGBM, Google Colab. We used ChatGPT to help with code debugging, as described in the AI disclosure section of the notebook.
