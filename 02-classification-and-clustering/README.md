# Classification and Clustering

## Overview
Classification and clustering projects on multiple datasets: digit recognition, IoT network traffic, US congressional voting patterns, and credit card fraud detection.

## Files

| File | Description |
|------|-------------|
| `classification-analysis.ipynb` | Main notebook with combined analysis |
| `digit_classification.py` | Handwritten digit classification (Logistic Regression, KNN, SVC) with PCA visualization |
| `iot_dataset_clustering.py` | Clustering on UCI RT-IoT2022 dataset (Hierarchical, K-Means, DBSCAN) |
| `voting_pattern_analysis.py` | US House voting analysis (2010-2024): similarity matrices, dendrograms, polarization trends |
| `credit_card_fraud_detection.py` | Fraud detection with SMOTE for imbalanced data |
| `voting_data/` | Generated visualizations and CSV outputs |

## Key Results
- **Digit Classification:** SVC achieves highest accuracy with cross-validation and LOOCV
- **Voting Analysis:** Hierarchical clustering reveals partisan groupings; Chi-Square tests measure polarization trends over 15 years
- **Fraud Detection:** SMOTE significantly improves recall on minority class

## Methods
- Logistic Regression, KNN, SVM (RBF kernel)
- Hierarchical Clustering (complete linkage), K-Means, DBSCAN
- PCA dimensionality reduction
- SMOTE oversampling
- Cross-validation (5-fold, LOOCV)
- Chi-Square tests for independence
