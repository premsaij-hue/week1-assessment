import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Binary Logistic Regression
data = load_breast_cancer()

X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2,
    random_state=42, stratify=data.target
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000)
)

model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)

print("\nBinary Classification Accuracy:")
print(round(accuracy_score(y_test, pred), 4))

# 2. First 5 Probability Predictions
print("\nFirst 5 Test Probabilities:")

table = pd.DataFrame({
    "Malignant": prob[:5, 0],
    "Benign": prob[:5, 1],
    "Predicted": pred[:5]
})
print(table.round(4))

# 3. Compare Thresholds
print("\nThreshold Comparison:")

for threshold in [0.5, 0.3]:
    new_pred = (prob[:, 1] >= threshold).astype(int)
    print("Threshold:", threshold)
    print("Positive Predictions:", sum(new_pred))

# 4. Multi-class Logistic Regression
iris = load_iris()

X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2,
    random_state=42, stratify=iris.target
)

iris_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000)
)

iris_model.fit(X_train, y_train)

iris_prob = iris_model.predict_proba(X_test)

print("\nIris Probability Table:")

iris_table = pd.DataFrame(
    iris_prob[:5],
    columns=iris.target_names
)

print(iris_table.round(4))

# 5. Probability Explanation
print("\nWhy Probabilities Are Useful:")
print("1. Probabilities show the confidence of a prediction.")
print("2. They help compare different possible classes.")
print("3. They allow us to adjust decision thresholds.")

# 6. Bonus Challenge
thresholds = np.arange(0.1, 1.0, 0.1)

positive_counts = [
    sum(prob[:, 1] >= t) for t in thresholds
]

plt.plot(thresholds, positive_counts, marker="o")
plt.xlabel("Decision Threshold")
plt.ylabel("Positive Predictions")
plt.title("Threshold vs Positive Predictions")
plt.grid(True)
plt.savefig("threshold_graph.png")
plt.show()