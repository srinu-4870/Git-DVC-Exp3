import pandas as pd
import yaml
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

with open("params.yaml") as f:
    params = yaml.safe_load(f)

df = pd.read_csv("data/iris.csv")
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=params["train"]["test_size"], random_state=params["train"]["random_state"], stratify=y)

for version in ["v1", "v2"]:
    cfg = params["models"][version]
    model = RandomForestClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"], random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"accuracy": round(accuracy_score(y_test, pred), 5), "precision": round(precision_score(y_test, pred, average="weighted"), 5), "recall": round(recall_score(y_test, pred, average="weighted"), 5), "f1_score": round(f1_score(y_test, pred, average="weighted"), 5)}
    joblib.dump(model, f"pipeline_models/random_forest_{version}.pkl")
    with open(f"metrics_{version}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Model {version}: pipeline_models/random_forest_{version}.pkl")
    print(f"Metrics {version}: {metrics}")

print("Pipeline training completed successfully.")
