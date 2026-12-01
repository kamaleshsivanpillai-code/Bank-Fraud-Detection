import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
np.random.seed(42)
n = 6000
data = pd.DataFrame({
    "amount": np.random.randint(100, 100001, n),
    "hour": np.random.randint(0, 24, n),
    "international": np.random.randint(0, 2, n),
    "online": np.random.randint(0, 2, n),
    "merchant_risk": np.random.randint(0, 11, n),
    "device_risk": np.random.randint(0, 11, n),
    "ip_risk": np.random.randint(0, 11, n),
    "failed_attempts": np.random.randint(0, 6, n)
})
score = (
    -6
    + (data["amount"] > 50000) * 1.1
    + ((data["hour"] < 5) | (data["hour"] > 23)) * 1.2
    + data["international"] * 0.9
    + data["online"] * 0.35
    + data["merchant_risk"] * 0.11
    + data["device_risk"] * 0.12
    + data["ip_risk"] * 0.11
    + data["failed_attempts"] * 0.55
)
probability = 1 / (1 + np.exp(-score))
data["is_fraud"] = (
    np.random.random(n) < probability
).astype(int)
data.to_csv("transactions.csv", index=False)
X = data.drop("is_fraud", axis=1)
y = data["is_fraud"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Model Training Completed!")
print("Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))
joblib.dump(model, "fraud_model.pkl")
print("\nModel saved successfully!")
print("Dataset saved successfully!")