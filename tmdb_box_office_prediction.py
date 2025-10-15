# ============================================
# TMDB Box Office Prediction
# Author: [Chanda Akhil]
# Description: This script predicts worldwide box office revenue using TMDB dataset with Polynomial Regression.
# It includes data loading, preprocessing, model training, RMSLE evaluation, visualizations, and submission generation.
# Dependencies: pandas, numpy, scikit-learn, seaborn, matplotlib
# ============================================

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_log_error
import warnings
warnings.filterwarnings("ignore")

# ============================================
# 1. Load the Data
# ============================================
# Load datasets from CSV files.
# Note: Download datasets from https://www.kaggle.com/c/tmdb-box-office-prediction/data

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

print("Data Loaded Successfully!")
print("Train shape:", train.shape)
print("Test shape:", test.shape)

# ============================================
# 2. Prepare Data
# ============================================
# Select relevant features for prediction
features = ['budget', 'popularity', 'runtime', 'original_language']
X = train[features]
y = train['revenue']
test_X = test[features]

# Handle missing values
for col in ['runtime', 'budget', 'popularity']:
    X[col] = X[col].fillna(X[col].median())
    test_X[col] = test_X[col].fillna(X[col].median())
X['original_language'] = X['original_language'].fillna('en')
test_X['original_language'] = test_X['original_language'].fillna('en')

# Log-transform skewed features to reduce impact of outliers
for col in ['budget', 'revenue']:
    if col in X.columns:
        X[col] = np.log1p(X[col])  # log1p handles zero values
y = np.log1p(y)  # Transform target for better model fit

# ============================================
# 3. Preprocessing
# ============================================
numeric_features = ['budget', 'popularity', 'runtime']
categorical_features = ['original_language']

numeric_transformer = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2, include_bias=False))
])

categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# ============================================
# 4. Model Pipeline
# ============================================
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# ============================================
# 5. Train/Validation Split and Training
# ============================================
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)

# ============================================
# 6. Evaluation
# ============================================
y_pred_val = model.predict(X_val)
y_pred_val = np.expm1(np.maximum(y_pred_val, 0))  # Reverse log transform and avoid negatives
y_val_exp = np.expm1(y_val)  # Reverse log transform for true values
rmsle = np.sqrt(mean_squared_log_error(y_val_exp, y_pred_val))
print(f'Validation RMSLE: {rmsle:.4f}')

# ============================================
# 7. Predict on Test Set
# ============================================
y_pred_test = model.predict(test_X)
y_pred_test = np.expm1(np.maximum(y_pred_test, 0))  # Reverse log transform

# ============================================
# 8. Create Submission File
# ============================================
submission = pd.DataFrame({
    'id': test['id'],
    'revenue': y_pred_test
})
submission.to_csv('submission.csv', index=False)
print("Submission file created!")

# ============================================
# 9. Visualizations
# ============================================
# Compute correlation matrix
numeric_cols = ['budget', 'popularity', 'runtime', 'revenue']
correlation_matrix = train[numeric_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, linewidths=0.5, fmt=".2f")
plt.title("Correlation Heatmap of TMDB Train Dataset", fontsize=16)
plt.savefig('visualizations/correlation_heatmap.png')
plt.show()

# Actual vs Predicted Plot
plt.figure(figsize=(8, 6))
plt.scatter(y_val_exp, y_pred_val, alpha=0.5, color='green')
plt.plot([0, max(y_val_exp)], [0, max(y_val_exp)], 'r--', lw=2)
plt.xlabel("Actual Revenue (Log Scale Reversed)")
plt.ylabel("Predicted Revenue (Log Scale Reversed)")
plt.title("Actual vs Predicted Revenue (Validation)")
plt.savefig('visualizations/actual_vs_predicted.png')
plt.show()