import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo
from scipy import stats

# Fetch dataset
connectionist_bench_sonar_mines_vs_rocks = fetch_ucirepo(id=151)

# Data (as pandas dataframes)
X = connectionist_bench_sonar_mines_vs_rocks.data.features
y = connectionist_bench_sonar_mines_vs_rocks.data.targets

# Display basic information
print("Dataset shape:", X.shape)
print("Target distribution:\n", y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)
cv_results = {}

for k in [1, 3, 5, 7, 9, 11]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn_model = knn.fit(X_train, y_train.values.ravel())

    # Cross-validation scores
    cv_scores = cross_val_score(knn_model, X_train, y_train.values.ravel(), cv=12, scoring='accuracy')

    # Mean and standard deviation
    mean_acc = np.mean(cv_scores)
    std_acc = np.std(cv_scores)

    # Calculate the t-distribution critical value for a 99% confidence level
    n = len(cv_scores)
    alpha = 0.01  # For a 99% confidence interval
    t_value = stats.t.ppf(1 - alpha / 2, df=n - 1)

    # Calculate the margin of error
    margin_of_error = t_value * (std_acc / np.sqrt(n))

    # Calculate the confidence interval
    ci_lower = mean_acc - margin_of_error
    ci_upper = mean_acc + margin_of_error

    # Store the results
    cv_results[k] = (mean_acc, std_acc, ci_lower, ci_upper)
    y_pred = knn_model.predict(X_test)

    # Print the results
    print(f"k={k}: Mean Accuracy = {mean_acc:.4f}, Std Dev = {std_acc:.4f}")
    print(f"99% Confidence Interval: ({ci_lower:.4f}, {ci_upper:.4f})\n")
    print(f"y_pred: {y_pred}")




