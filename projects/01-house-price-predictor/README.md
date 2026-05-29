# Project 01 — House Price Predictor

## What You Build
An end-to-end ML pipeline for predicting house prices, from raw data to evaluated model.

## Skills Applied
Lessons 05 (training loop), 06 (linear regression), 07 (random forests), 08 (XGBoost), 10 (evaluation), 11 (feature engineering), 30 (MLflow tracking)

## The Task
Predict sale price of houses given features: size, rooms, location, age, condition, etc.
Uses the Ames Housing Dataset (~80 features, 1460 samples).

## What You Build Step by Step

### Step 1: Exploratory Data Analysis
- Load the Ames Housing dataset
- Visualize feature distributions
- Find correlations with sale price
- Identify missing values and outliers

### Step 2: Feature Engineering
- Handle 19 missing-value columns
- Encode 43 categorical features (OHE, ordinal, target encoding)
- Create new features: total_sqft, house_age, has_garage
- Log-transform skewed features (SalePrice, lot area)

### Step 3: Build the Pipeline
- Train/validation/test split (70/15/15)
- sklearn Pipeline with ColumnTransformer
- Preprocessing: imputation → encoding → scaling

### Step 4: Train Multiple Models
Using MLflow to track all experiments:
- Linear Regression (baseline)
- Ridge / Lasso
- Random Forest
- XGBoost with early stopping

### Step 5: Evaluate and Select Best Model
- RMSE and R² on validation set
- Learning curves
- Feature importance plot
- Error analysis: which houses did the model get wrong?

## Expected Results
- Linear Regression: RMSE ≈ $29,000
- Random Forest:     RMSE ≈ $21,000
- XGBoost:           RMSE ≈ $18,000 (best)

## Setup

```bash
pip install pandas numpy scikit-learn xgboost mlflow matplotlib seaborn
```

## Dataset
Download from Kaggle: "House Prices - Advanced Regression Techniques"
Or: `kaggle competitions download -c house-prices-advanced-regression-techniques`

## Files to Create
- `eda.ipynb` — exploratory data analysis
- `pipeline.py` — preprocessing pipeline
- `train.py` — training + MLflow logging
- `evaluate.py` — final evaluation + visualizations
