"""Input validation and feature engineering shared by training and the API."""

import numpy as np
import pandas as pd


RAW_FEATURE_COLUMNS = (
    "Amount",
    "time_value",
    *(f"V{i}" for i in range(1, 29)),
)

FEATURE_COLUMNS = (
    *RAW_FEATURE_COLUMNS,
    "log_amount",
    "is_zero_amount",
    "v_l2_norm",
    "v_l1_norm",
    "v_mean",
    "v_std",
    "v_max_abs",
    "v_pos_sum",
    "v_neg_sum",
    "amount_x_v_norm",
    "V1_x_V2",
    "V3_x_V4",
)

API_INPUT_COLUMNS = (
    "amount",
    "time_value",
    *(f"v{i}" for i in range(1, 29)),
)


def build_features(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Validate raw transaction columns and return model features in fixed order."""
    if not isinstance(raw_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    rename_map = {}
    for column in raw_data.columns:
        normalized = str(column).strip().lower()
        if normalized == "amount":
            canonical = "Amount"
        elif normalized == "time_value":
            canonical = "time_value"
        elif normalized.startswith("v") and normalized[1:].isdigit():
            component = int(normalized[1:])
            canonical = f"V{component}" if 1 <= component <= 28 else None
        elif normalized in {"is_fraud", "isfraud", "class", "target"}:
            canonical = "is_fraud"
        else:
            canonical = None

        if canonical is not None:
            if canonical in rename_map.values():
                raise ValueError(
                    f"Input contains more than one column for '{canonical}'."
                )
            rename_map[column] = canonical

    renamed = raw_data.rename(columns=rename_map)
    missing = [column for column in RAW_FEATURE_COLUMNS if column not in renamed.columns]
    if missing:
        raise ValueError("Missing required model inputs: " + ", ".join(missing))

    features = renamed.loc[:, list(RAW_FEATURE_COLUMNS)].copy()
    for column in RAW_FEATURE_COLUMNS:
        features[column] = pd.to_numeric(
            features[column], errors="coerce"
        ).fillna(0.0)

    values = features.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("All model inputs must be finite numeric values.")

    features["log_amount"] = np.log1p(
        np.clip(features["Amount"], a_min=0, a_max=None)
    )
    features["is_zero_amount"] = (features["Amount"] == 0).astype(int)

    v_columns = [f"V{i}" for i in range(1, 29)]
    v_matrix = features[v_columns].to_numpy(dtype=np.float64)
    features["v_l2_norm"] = np.sqrt(np.sum(v_matrix**2, axis=1))
    features["v_l1_norm"] = np.sum(np.abs(v_matrix), axis=1)
    features["v_mean"] = np.mean(v_matrix, axis=1)
    features["v_std"] = np.std(v_matrix, axis=1)
    features["v_max_abs"] = np.max(np.abs(v_matrix), axis=1)
    features["v_pos_sum"] = np.sum(np.clip(v_matrix, a_min=0, a_max=None), axis=1)
    features["v_neg_sum"] = np.sum(np.clip(v_matrix, a_min=None, a_max=0), axis=1)
    features["amount_x_v_norm"] = features["log_amount"] * features["v_l2_norm"]
    features["V1_x_V2"] = features["V1"] * features["V2"]
    features["V3_x_V4"] = features["V3"] * features["V4"]

    result = features.loc[:, list(FEATURE_COLUMNS)]
    if not np.isfinite(result.to_numpy(dtype=np.float64)).all():
        raise ValueError("Feature engineering produced a non-finite value.")
    if "is_fraud" in renamed.columns:
        target = pd.to_numeric(renamed["is_fraud"], errors="coerce")
        if target.isna().any() or not target.isin([0, 1]).all():
            raise ValueError("'is_fraud' must contain only numeric 0 or 1 labels.")
        result["is_fraud"] = target.astype(int)
    return result
