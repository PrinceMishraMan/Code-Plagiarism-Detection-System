import joblib
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

df = pd.read_csv("plagiarism_features.csv")
X = df.drop(columns=["file1", "file2", "label"])
y = df["label"]

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, "plagiarism_model.joblib")
