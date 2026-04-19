import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pickle
import json

# Load dataset
df = pd.read_csv("sample_data.csv")

# Drop unnecessary columns
df = df.drop("ID", axis=1)

# Encode target
df["Diagnosis"] = df["Diagnosis"].map({"M": 1, "B": 0})

# Split
X = df.drop("Diagnosis", axis=1)
y = df["Diagnosis"]

# ✅ SAVE FEATURE NAMES (VERY IMPORTANT)
features = list(X.columns)
with open("features.json", "w") as f:
    json.dump(features, f)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)

# Save model + scaler
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model, scaler, and features saved!")