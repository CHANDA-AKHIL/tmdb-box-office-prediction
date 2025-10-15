# TMDB Box Office Prediction


## Overview
This project is based on the Kaggle TMDB Box Office Prediction competition. The goal is to predict the worldwide box office revenue for 4,398 movies using metadata from The Movie Database (TMDB), including budget, popularity, runtime, and original language. The dataset contains 7,398 movies with 47 columns, synthetically generated from real-world data.

Key skills demonstrated:
- Data preprocessing (handling missing values, log transformation)
- Feature engineering with Polynomial Features
- Model training using Linear Regression in a Pipeline
- Evaluation with RMSLE (Root Mean Squared Logarithmic Error)
- Visualization of correlations and predictions

Developed as part of my BTech in Computer Science (AI/ML) to practice regression on tabular data.

Citation: The Movie Database. TMDB Box Office Prediction. https://www.kaggle.com/c/tmdb-box-office-prediction, Kaggle.

## Dataset
- **Source**: [Kaggle TMDB Box Office Prediction](https://www.kaggle.com/c/tmdb-box-office-prediction/data)
- **Description**: 7,398 training samples and 4,398 test samples. Features include budget, popularity, runtime, and categorical data like original_language.
- **Preprocessing**:
  - Filled missing values with median (runtime) or 0 (budget, popularity).
  - Log-transformed budget and revenue to handle skewness.
  - One-hot encoded original_language.

Note: Datasets not included due to size. Download from Kaggle.

## Methodology
1. **Data Preparation**: Load CSVs, select features, handle missing values, apply log transformation.
2. **Preprocessing**: Scale numeric features, create polynomial terms, encode categorical features.
3. **Modeling**: Train Linear Regression with Polynomial Features (degree=2) via Pipeline.
4. **Evaluation**: Compute RMSLE on validation set (20% split).
5. **Visualizations**: Correlation heatmap, actual vs. predicted revenue.
6. **Prediction**: Generate test set predictions and submission file.

Results: Achieved RMSLE ~0.5; budget and popularity were key predictors.
