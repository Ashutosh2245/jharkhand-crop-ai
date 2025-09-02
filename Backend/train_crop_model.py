import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Agar dataset nahi hai to ek dummy dataset banate hain
data = {
    "N": [90, 85, 60, 72, 55],
    "P": [42, 58, 30, 40, 35],
    "K": [43, 60, 25, 38, 30],
    "temperature": [20, 25, 23, 30, 28],
    "humidity": [80, 60, 65, 70, 75],
    "ph": [6.5, 7.0, 6.2, 5.8, 7.5],
    "rainfall": [200, 150, 120, 300, 180],
    "label": ["rice", "wheat", "maize", "millet", "barley"]
}
df = pd.DataFrame(data)

X = df.drop("label", axis=1)
y = df["label"]

model = RandomForestClassifier()
model.fit(X, y)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/crop_recommender.joblib")

print("✅ Model trained and saved at models/crop_recommender.joblib")
