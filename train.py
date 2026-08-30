import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


# ==========================================
# STEP 1: CREATE FACTORY DATASET
# ==========================================

np.random.seed(42)

data_size = 1000

data = {
    "temperature": np.random.uniform(60, 110, data_size),
    "vibration": np.random.uniform(1, 8, data_size),
    "pressure": np.random.uniform(20, 100, data_size),
    "machine_age": np.random.randint(1, 15, data_size),
}

df = pd.DataFrame(data)


# ==========================================
# STEP 2: CREATE FAILURE LABEL
# ==========================================

df["failure"] = (
    (df["temperature"] > 90)
    | (df["vibration"] > 5.0)
    | (df["pressure"] > 85)
    | (df["machine_age"] > 10)
).astype(int)


# ==========================================
# STEP 3: DEFINE FEATURES AND TARGET
# ==========================================

X = df[
    [
        "temperature",
        "vibration",
        "pressure",
        "machine_age",
    ]
]

y = df["failure"]


# ==========================================
# STEP 4: SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# STEP 5: TRAIN MACHINE LEARNING MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)

model.fit(X_train, y_train)


# ==========================================
# STEP 6: TEST MODEL
# ==========================================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===================================")
print("AI FACTORY PREDICTIVE MODEL")
print("===================================")

print(f"Model Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))


# ==========================================
# STEP 7: SAVE MODEL
# ==========================================

joblib.dump(model, "factory_failure_model.pkl")

print("\nModel saved successfully!")
print("File: factory_failure_model.pkl")


# ==========================================
# STEP 8: SAVE DATASET
# ==========================================

df.to_csv("factory_dataset.csv", index=False)

print("Dataset saved successfully!")
print("File: factory_dataset.csv")