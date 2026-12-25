"""Load paired exercise records without starting the Streamlit UI."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "best_model.pkl"
FEATURES = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]


def load_data(directory=None):
    folder = Path(directory or os.getenv("CALORIES_DATA_DIR") or ROOT / "data")
    tables = []
    for name, fields in [("exercise.csv", FEATURES), ("calories.csv", ["Calories"])]:
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {name}. Put both CSVs in data/ beside the app or set CALORIES_DATA_DIR."
            )
        frame = pd.read_csv(path, dtype={"User_ID": "string"})
        required = ["User_ID", *fields]
        missing = sorted(set(required) - set(frame))
        if missing:
            raise ValueError(f"{name}: missing columns: {', '.join(missing)}")
        if (
            frame.empty
            or frame[required].isna().any().any()
            or frame["User_ID"].duplicated().any()
        ):
            raise ValueError(f"{name}: require complete rows and unique User_ID values")
        tables.append(frame[required])
    data = tables[0].merge(tables[1], how="outer", on="User_ID", validate="one_to_one")
    if data.isna().any().any():
        raise ValueError("User_ID sets must match across files")
    data = data.drop(columns="User_ID")
    data["Gender"] = (
        data["Gender"].astype(str).str.strip().str.lower().map({"male": 0, "female": 1})
    )
    data = data.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError(
            "Expected male/female Gender labels and finite numeric measurements"
        )
    return data
