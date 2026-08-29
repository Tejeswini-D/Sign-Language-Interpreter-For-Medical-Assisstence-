import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("sign_data_hands_pose.csv")

# Split features and labels
X = df.drop("label", axis=1)
y = df["label"]

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

# Save model
joblib.dump(model, "asl_model_hands_pose.pkl")

print("Model trained and saved as asl_model_hands_pose.pkl")
print("Classes learned:", model.classes_)