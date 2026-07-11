import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------
# Load Dataset
# ---------------------------------------

data = pd.read_csv("dataset.csv")

print("=" * 50)
print("DATASET")
print("=" * 50)

print(data.head())

# ---------------------------------------
# Remove rows having missing temperature
# ---------------------------------------

data = data.dropna()

# ---------------------------------------
# Features and Target
# ---------------------------------------

X = data[
    [
        "cpu_usage",
        "ram_usage",
        "cpu_temp"
    ]
]

y = data["workload"]

# ---------------------------------------
# Split Dataset
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------
# Train Model
# ---------------------------------------

model = DecisionTreeClassifier(
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Trained Successfully")

# ---------------------------------------
# Prediction
# ---------------------------------------

prediction = model.predict(X_test)

# ---------------------------------------
# Accuracy
# ---------------------------------------

accuracy = accuracy_score(
    y_test,
    prediction
)

print("\nAccuracy :", round(accuracy * 100, 2), "%")

# ---------------------------------------
# Confusion Matrix
# ---------------------------------------

print("\nConfusion Matrix\n")

print(
    confusion_matrix(
        y_test,
        prediction
    )
)

# ---------------------------------------
# Classification Report
# ---------------------------------------

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        prediction
    )
)

# ---------------------------------------
# Feature Importance
# ---------------------------------------

print("\nFeature Importance")

importance = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }
)

print(importance)

# ---------------------------------------
# Save Model
# ---------------------------------------

joblib.dump(
    model,
    "model.pkl"
)

print("\nModel Saved Successfully")

print("\nFile Created : model.pkl")