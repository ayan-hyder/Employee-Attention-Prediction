import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import joblib
import os

# Load Dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Encode categorical columns
encoders = {}

for column in df.columns:
    if df[column].dtype == "object":
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        encoders[column] = le

# Features and Target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

accuracy_percent = round(
    accuracy * 100,
    2
)

print(f"Model Accuracy: {accuracy_percent}%")

# Create folders
os.makedirs("model", exist_ok=True)
os.makedirs("static", exist_ok=True)

# Save model files
joblib.dump(model, "model/model.pkl")
joblib.dump(encoders, "model/encoder.pkl")
joblib.dump(list(X.columns), "model/columns.pkl")

with open("model/accuracy.txt", "w") as f:
    f.write(str(accuracy_percent))

# Feature Importance Chart
importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Top 10 Factors Affecting Employee Attrition")

plt.tight_layout()

plt.savefig("static/importance.png")

print("Feature Importance Chart Saved!")

print("Model Saved Successfully!")