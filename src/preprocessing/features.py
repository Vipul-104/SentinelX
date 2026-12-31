import numpy as np
import pandas as pd

FIELDS = ["Air temperature [K]", "Process temperature [K]",
          "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]


def features(rows):
    # Explicit allowlist excludes IDs, target and all five failure flags.
    x = rows[FIELDS].astype(float).copy()
    if not rows["Type"].isin(["L", "M", "H"]).all():
        raise ValueError("Expected product type L, M or H")
    if not np.isfinite(x).all().all() or (x < 0).any().any():
        raise ValueError("Enter finite, non-negative sensor values")
    x.columns = ["Air K", "Process K", "RPM", "Torque Nm", "Wear min"]
    x["Temperature gap K"] = x["Process K"] - x["Air K"]
    x["Power W"] = x["RPM"] * x["Torque Nm"] * np.pi / 30
    x["Wear x torque"] = x["Wear min"] * x["Torque Nm"]
    return pd.get_dummies(x.assign(Type=rows["Type"].astype(
        pd.CategoricalDtype(["L", "M", "H"]))), dtype=int)
