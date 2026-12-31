from functools import lru_cache

import joblib
import pandas as pd

from src.preprocessing.features import features
from src.utils.paths import MODEL


@lru_cache(maxsize=1)
def load_model(modified):
    return joblib.load(MODEL)


def diagnose(sensors):
    if not MODEL.exists():
        raise ValueError("Train first with python -m src.prediction.train")
    model = load_model(MODEL.stat().st_mtime_ns)
    x = features(pd.DataFrame([sensors]))
    probability = float(model.predict_proba(x)[0, 1])
    import shap
    values = shap.TreeExplainer(model).shap_values(x)[0]
    impacts = dict(zip(x.columns, map(float, values)))
    return {"failure": probability > 0.5, "probability": probability,
            "shap_log_odds": dict(sorted(impacts.items(),
                                        key=lambda pair: -abs(pair[1])))}
