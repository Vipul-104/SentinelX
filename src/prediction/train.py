from urllib.request import urlretrieve

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.preprocessing.features import features
from src.utils.paths import DATA, MODEL

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"


def train():
    if not DATA.exists():
        urlretrieve(URL, DATA)
    rows = pd.read_csv(DATA)
    y = rows["Machine failure"]
    print("Shape", rows.shape, "Missing", rows.isna().sum().sum())
    print(y.value_counts(), rows.describe().T)
    x_train, x_test, y_train, y_test = train_test_split(
        features(rows), y, stratify=y, test_size=0.2, random_state=42)
    # Weight training positives only. Scores are uncalibrated.
    weight = (len(y_train) - y_train.sum()) / y_train.sum()
    model = XGBClassifier(n_estimators=180, max_depth=4, learning_rate=0.08,
                          n_jobs=2, random_state=42, scale_pos_weight=weight)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    print(classification_report(y_test, pred, digits=4, zero_division=0))
    print(confusion_matrix(y_test, pred))
    joblib.dump(model, MODEL)


if __name__ == "__main__":
    train()
