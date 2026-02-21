import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import yaml
from docx import Document
from docx.shared import Inches
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
CATEGORY_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
BASE_NUMERIC_COLS = ["LIMIT_BAL", "AGE"] + PAY_COLS + BILL_COLS + PAY_AMT_COLS
DERIVED_COLS = ["util_1", "pay_ratio_1", "bill_amt1_nonpos", "delin_cnt", "delin_max"]


@dataclass
class Artifacts:
    model: Any
    baseline_model: Optional[Any]
    encoder: OneHotEncoder
    calibrator: Optional[Any]
    feature_list: List[str]
    train_percentiles: Dict[str, List[float]]
    global_importance: Dict[str, float]
    metadata: Dict[str, Any]


class ProbabilityCalibrator:
    def __init__(self, base_model: Any, method: str):
        self.base_model = base_model
        self.method = method
        self.model: Optional[Any] = None

    def fit(self, X_valid: np.ndarray, y_valid: np.ndarray) -> "ProbabilityCalibrator":
        raw = self.base_model.predict_proba(X_valid)[:, 1]
        if self.method == "sigmoid":
            lr = LogisticRegression(max_iter=200)
            lr.fit(raw.reshape(-1, 1), y_valid)
            self.model = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(raw, y_valid)
            self.model = iso
        else:
            raise ValueError(f"unsupported calibration method: {self.method}")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.base_model.predict_proba(X)[:, 1]
        if self.method == "sigmoid":
            calibrated = self.model.predict_proba(raw.reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            calibrated = self.model.predict(raw)
        else:
            calibrated = raw
        calibrated = np.clip(calibrated, 0.0, 1.0)
        return np.vstack([1.0 - calibrated, calibrated]).T


def ensure_dirs(config: Dict[str, Any], root: Path) -> None:
    out = config["output_paths"]
    for key in [
        "artifacts",
        "predictions",
        "reports_flagged",
        "reports_reasons",
        "reports_figures",
        "knowledge_base",
    ]:
        (root / out[key]).mkdir(parents=True, exist_ok=True)
    (root / "reports").mkdir(parents=True, exist_ok=True)


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _safe_series_quantiles(series: pd.Series) -> Dict[str, float]:
    s = pd.to_numeric(series, errors="coerce")
    return {
        "min": float(np.nanmin(s)) if s.notna().any() else np.nan,
        "q25": float(np.nanpercentile(s.dropna(), 25)) if s.notna().any() else np.nan,
        "median": float(np.nanmedian(s)) if s.notna().any() else np.nan,
        "mean": float(np.nanmean(s)) if s.notna().any() else np.nan,
        "q75": float(np.nanpercentile(s.dropna(), 75)) if s.notna().any() else np.nan,
        "max": float(np.nanmax(s)) if s.notna().any() else np.nan,
    }


def build_data_profile(df: pd.DataFrame) -> Dict[str, Any]:
    profile: Dict[str, Any] = {"columns": {}, "pay_distribution": {}, "pay_compatibility_notes": {}}
    for col in df.columns:
        entry: Dict[str, Any] = {
            "dtype": str(df[col].dtype),
            "missing_rate": float(df[col].isna().mean()),
        }
        if pd.api.types.is_numeric_dtype(df[col]):
            entry["stats"] = _safe_series_quantiles(df[col])
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            if pd.notna(iqr) and iqr > 0:
                lo = q1 - 1.5 * iqr
                hi = q3 + 1.5 * iqr
                outliers = df[(df[col] < lo) | (df[col] > hi)].index[:20].tolist()
            else:
                outliers = []
            entry["suspected_outlier_sample_index"] = outliers
        else:
            entry["unique_values"] = [str(v) for v in df[col].dropna().unique()[:50]]
        profile["columns"][col] = entry

    for col in PAY_COLS:
        if col not in df.columns:
            continue
        cnt = df[col].value_counts(dropna=False).sort_index()
        profile["pay_distribution"][col] = {str(k): int(v) for k, v in cnt.items()}
        for state in [0, -2]:
            mask = df[col] == state
            if mask.any():
                profile["pay_compatibility_notes"][f"{col}_{state}"] = {
                    "count": int(mask.sum()),
                    "bill_amt1_stats": _safe_series_quantiles(df.loc[mask, "BILL_AMT1"]),
                    "pay_amt1_stats": _safe_series_quantiles(df.loc[mask, "PAY_AMT1"]),
                    "note": "undocumented_state",
                }
    return profile


def assign_case_id(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    out = df.copy()
    if id_col in out.columns:
        out["case_id"] = out[id_col].astype(str)
    else:
        out["case_id"] = out.index.astype(str)
    return out


def build_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["util_1"] = np.maximum(out["BILL_AMT1"], 0) / np.maximum(out["LIMIT_BAL"], 1)
    out["bill_amt1_nonpos"] = (out["BILL_AMT1"] <= 0).astype(int)
    out["pay_ratio_1"] = out["PAY_AMT1"] / np.maximum(out["BILL_AMT1"], 1)
    out["delin_cnt"] = (out[PAY_COLS] >= 1).sum(axis=1)
    out["delin_max"] = out[PAY_COLS].max(axis=1)
    return out


def split_data(df: pd.DataFrame, config: Dict[str, Any], target_col: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split = config["split"]
    rs = int(config["random_state"])
    train_ratio = float(split["train"])
    valid_ratio = float(split["valid"])
    test_ratio = float(split["test"])
    if not np.isclose(train_ratio + valid_ratio + test_ratio, 1.0):
        raise ValueError("split ratio must sum to 1")

    train_df, remain_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        random_state=rs,
        stratify=df[target_col],
    )
    valid_size_in_remain = valid_ratio / (valid_ratio + test_ratio)
    valid_df, test_df = train_test_split(
        remain_df,
        test_size=(1.0 - valid_size_in_remain),
        random_state=rs,
        stratify=remain_df[target_col],
    )
    split_map = []
    for part, name in [(train_df, "train"), (valid_df, "valid"), (test_df, "test")]:
        tmp = part[["case_id"]].copy()
        tmp["split"] = name
        split_map.append(tmp)
    splits = pd.concat(split_map, axis=0).sort_values("case_id")
    return train_df, valid_df, test_df, splits


def fit_encoder(train_df: pd.DataFrame) -> OneHotEncoder:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(train_df[CATEGORY_COLS].astype(str))
    return encoder


def build_matrix(df: pd.DataFrame, encoder: OneHotEncoder) -> Tuple[np.ndarray, List[str]]:
    cat_matrix = encoder.transform(df[CATEGORY_COLS].astype(str))
    cat_names = encoder.get_feature_names_out(CATEGORY_COLS).tolist()
    num_cols = BASE_NUMERIC_COLS + DERIVED_COLS
    num_matrix = df[num_cols].to_numpy(dtype=float)
    X = np.hstack([num_matrix, cat_matrix])
    return X, num_cols + cat_names


def _best_threshold(y_true: np.ndarray, pd_pred: np.ndarray) -> Tuple[float, float]:
    best_t = 0.5
    best_score = -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = (pd_pred >= t).astype(int)
        score = f1_score(y_true, pred)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return best_t, float(best_score)


def _predict_pd(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def train_models(train_df: pd.DataFrame, valid_df: pd.DataFrame, config: Dict[str, Any], target_col: str) -> Artifacts:
    encoder = fit_encoder(train_df)
    X_train, feature_list = build_matrix(train_df, encoder)
    X_valid, _ = build_matrix(valid_df, encoder)
    y_train = train_df[target_col].to_numpy()
    y_valid = valid_df[target_col].to_numpy()

    model_cfg = config["model"]
    params = dict(model_cfg["params"])
    params["scale_pos_weight"] = float(model_cfg["scale_pos_weight"])
    model = XGBClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        verbose=False,
    )

    calibrator = None
    calibration_mode = str(config["calibration"])
    if calibration_mode in {"sigmoid", "isotonic"}:
        calibrator = ProbabilityCalibrator(model, calibration_mode).fit(X_valid, y_valid)

    baseline_model = None
    if model_cfg.get("baseline", {}).get("enabled", False):
        baseline_model = LogisticRegression(max_iter=int(model_cfg["baseline"].get("max_iter", 1000)))
        baseline_model.fit(X_train, y_train)

    train_percentiles: Dict[str, List[float]] = {}
    for col in ["LIMIT_BAL", "BILL_AMT1", "PAY_AMT1", "util_1", "pay_ratio_1", "delin_cnt", "delin_max"]:
        if col in train_df.columns:
            train_percentiles[col] = [float(x) for x in np.percentile(train_df[col], [5, 25, 50, 75, 95])]

    booster = model.get_booster()
    raw_imp = booster.get_score(importance_type="gain")
    global_importance = {feature_list[int(k[1:])]: float(v) for k, v in raw_imp.items() if k.startswith("f")}

    metadata: Dict[str, Any] = {"calibration": calibration_mode}
    valid_pd = _predict_pd(calibrator if calibrator is not None else model, X_valid)
    if config.get("threshold_search", {}).get("enabled", True):
        t, f1 = _best_threshold(y_valid, valid_pd)
        metadata["best_threshold_on_valid"] = t
        metadata["best_f1_on_valid"] = f1
    return Artifacts(
        model=model,
        baseline_model=baseline_model,
        encoder=encoder,
        calibrator=calibrator,
        feature_list=feature_list,
        train_percentiles=train_percentiles,
        global_importance=global_importance,
        metadata=metadata,
    )


def ks_stat(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    values = np.sort(np.unique(y_score))
    best = 0.0
    for v in values:
        tpr = (pos >= v).mean()
        fpr = (neg >= v).mean()
        best = max(best, abs(tpr - fpr))
    return float(best)


def _compute_ead(df: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "bill_amt1":
        return np.maximum(df["BILL_AMT1"].to_numpy(dtype=float), 0.0)
    if mode == "limit_bal":
        return np.maximum(df["LIMIT_BAL"].to_numpy(dtype=float), 0.0)
    if mode == "limit_bal_times_util":
        util = np.maximum(df["BILL_AMT1"].to_numpy(dtype=float), 0.0) / np.maximum(df["LIMIT_BAL"].to_numpy(dtype=float), 1.0)
        return np.maximum(df["LIMIT_BAL"].to_numpy(dtype=float), 0.0) * util
    raise ValueError(f"unsupported ead_mode: {mode}")


def assign_risk_band(values: np.ndarray, config: Dict[str, Any]) -> List[str]:
    buckets = config["risk_bands"]["buckets"]
    out = []
    for v in values:
        assigned = buckets[-1]["name"]
        for b in buckets:
            if v <= float(b["upper"]):
                assigned = b["name"]
                break
        out.append(assigned)
    return out


def evaluate_split(
    df: pd.DataFrame,
    artifacts: Artifacts,
    config: Dict[str, Any],
    target_col: Optional[str] = None,
    split_name: str = "unknown",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    X, _ = build_matrix(df, artifacts.encoder)
    model_for_pd = artifacts.calibrator if artifacts.calibrator is not None else artifacts.model
    pd_score = _predict_pd(model_for_pd, X)

    decision_mode = config["decision_mode"]
    ead = _compute_ead(df, config["ead_mode"])
    lgd = float(config["lgd"])
    el = pd_score * lgd * ead
    if decision_mode == "threshold":
        threshold = float(config["pd_threshold"])
        if "best_threshold_on_valid" in artifacts.metadata and split_name != "test_external":
            threshold = float(artifacts.metadata["best_threshold_on_valid"])
        decision = (pd_score >= threshold).astype(int)
        score_for_band = pd_score if config.get("risk_band_source", "pd") == "pd" else el
    else:
        threshold = float(config["el_threshold"])
        decision = (el >= threshold).astype(int)
        score_for_band = el

    risk_band = assign_risk_band(score_for_band, config)
    pred_df = pd.DataFrame(
        {
            "case_id": df["case_id"].astype(str).values,
            "PD": pd_score,
            "decision_mode": decision_mode,
            "decision": decision,
            "risk_band": risk_band,
            "EAD": ead,
            "LGD": lgd,
            "EL": el,
        }
    )

    metrics: Dict[str, Any] = {}
    if target_col is not None and target_col in df.columns:
        y_true = df[target_col].to_numpy()
        metrics = {
            "roc_auc": float(roc_auc_score(y_true, pd_score)),
            "pr_auc": float(average_precision_score(y_true, pd_score)),
            "ks": ks_stat(y_true, pd_score),
            "f1": float(f1_score(y_true, decision)),
            "precision": float(precision_score(y_true, decision, zero_division=0)),
            "recall": float(recall_score(y_true, decision, zero_division=0)),
            "brier": float(brier_score_loss(y_true, pd_score)),
            "confusion_matrix": confusion_matrix(y_true, decision).tolist(),
            "threshold_used": threshold,
        }
    return pred_df, metrics


def save_summary_plots(
    y_true: np.ndarray,
    y_score: np.ndarray,
    out_file: Path,
    calibration_curve_file: Path,
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label="ROC")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_file, dpi=120)
    plt.close()

    bins = np.linspace(0.0, 1.0, 11)
    idx = np.digitize(y_score, bins, right=True)
    mean_pred = []
    frac_pos = []
    for b in range(1, len(bins) + 1):
        mask = idx == b
        if mask.sum() == 0:
            continue
        mean_pred.append(float(np.mean(y_score[mask])))
        frac_pos.append(float(np.mean(y_true[mask])))
    plt.figure(figsize=(7, 6))
    plt.plot(mean_pred, frac_pos, marker="o", label="model")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    plt.xlabel("Mean predicted PD")
    plt.ylabel("Observed default rate")
    plt.title("Calibration Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(calibration_curve_file, dpi=120)
    plt.close()


def _feature_percentile(value: float, train_values: np.ndarray) -> float:
    if len(train_values) == 0:
        return float("nan")
    return float((train_values <= value).mean())


def _reason_text(feature: str, value: float) -> str:
    return f"{feature} at {value:.4f} indicates elevated risk contribution."


def generate_reason_codes(
    data_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    artifacts: Artifacts,
    config: Dict[str, Any],
    target_dir: Path,
    train_df: pd.DataFrame,
) -> pd.DataFrame:
    target_dir.mkdir(parents=True, exist_ok=True)
    highrisk_mask = pred_df["decision"] == 1
    highrisk_cases = pred_df.loc[highrisk_mask, "case_id"].astype(str).tolist()

    X_all, feature_names = build_matrix(data_df, artifacts.encoder)
    explainer = shap.TreeExplainer(artifacts.model)
    shap_values = explainer.shap_values(X_all)
    shap_base = explainer.expected_value
    if isinstance(shap_base, np.ndarray):
        shap_base = float(shap_base[0])
    top_k = int(config["top_k_reasons"])
    reason_map = config.get("reason_code_map", {})
    rows = []

    train_lookup = train_df.set_index("case_id")
    percentile_features = ["LIMIT_BAL", "BILL_AMT1", "PAY_AMT1", "util_1", "pay_ratio_1", "delin_cnt", "delin_max"]
    train_feature_values = {f: train_df[f].to_numpy(dtype=float) for f in percentile_features if f in train_df.columns}

    case_index = {cid: i for i, cid in enumerate(data_df["case_id"].astype(str).tolist())}
    for case_id in highrisk_cases:
        i = case_index[case_id]
        sv = np.array(shap_values[i])
        order = np.argsort(np.abs(sv))[::-1][:top_k]
        case_row = data_df.iloc[i]
        reasons = []
        for j in order:
            feat = feature_names[j]
            raw_val = float(X_all[i, j])
            reason_code = reason_map.get(feat, f"RC_{feat.upper()}")
            evidence = {
                "feature": feat,
                "value": raw_val,
                "pay_trend_pay6_to_pay0": [float(case_row[c]) for c in ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]],
                "bill_amt_trend_1_to_6": [float(case_row[f"BILL_AMT{k}"]) for k in range(1, 7)],
                "pay_amt_trend_1_to_6": [float(case_row[f"PAY_AMT{k}"]) for k in range(1, 7)],
            }
            percentile = float("nan")
            if feat in train_feature_values:
                percentile = _feature_percentile(raw_val, train_feature_values[feat])
            reasons.append(
                {
                    "reason_code": reason_code,
                    "title": _reason_text(feat, raw_val),
                    "evidence": evidence,
                    "percentile": percentile,
                    "shap_value": float(sv[j]),
                }
            )

        payload = {
            "case_id": case_id,
            "base_value": float(shap_base),
            "prediction_pd": float(pred_df.loc[pred_df["case_id"] == case_id, "PD"].iloc[0]),
            "reasons": reasons,
        }
        (target_dir / f"{case_id}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append({"case_id": case_id, "reason_count": len(reasons)})

    if len(rows) == 0:
        return pd.DataFrame(columns=["case_id", "reason_count"])
    return pd.DataFrame(rows)


def _plot_case_figures(
    case_row: pd.Series,
    case_pred: pd.Series,
    artifacts: Artifacts,
    train_df: pd.DataFrame,
    fig_dir: Path,
    config: Dict[str, Any],
) -> Dict[str, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    case_id = str(case_row["case_id"]) if "case_id" in case_row.index else str(case_row.name)
    dpi = int(config["reporting"]["figure_dpi"])
    output: Dict[str, Path] = {}

    x_pay = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]
    y_pay = [case_row[c] for c in x_pay]
    p1 = fig_dir / f"{case_id}_pay_timeline.png"
    plt.figure(figsize=(7, 4))
    plt.step(x_pay, y_pay, where="mid")
    plt.title("Delinquency status timeline")
    plt.ylabel("PAY state")
    plt.tight_layout()
    plt.savefig(p1, dpi=dpi)
    plt.close()
    output["pay_timeline"] = p1

    x = [1, 2, 3, 4, 5, 6]
    p2 = fig_dir / f"{case_id}_bill_vs_pay.png"
    plt.figure(figsize=(7, 4))
    plt.plot(x, [case_row[f"BILL_AMT{i}"] for i in x], label="BILL_AMT")
    plt.plot(x, [case_row[f"PAY_AMT{i}"] for i in x], label="PAY_AMT")
    plt.legend()
    plt.title("Bill vs payment trend")
    plt.tight_layout()
    plt.savefig(p2, dpi=dpi)
    plt.close()
    output["bill_vs_pay"] = p2

    p3 = fig_dir / f"{case_id}_util_trend.png"
    util = [max(case_row[f"BILL_AMT{i}"], 0) / max(case_row["LIMIT_BAL"], 1) for i in x]
    plt.figure(figsize=(7, 4))
    plt.plot(x, util, marker="o")
    plt.title("Utilization trend")
    plt.tight_layout()
    plt.savefig(p3, dpi=dpi)
    plt.close()
    output["util_trend"] = p3

    p4 = fig_dir / f"{case_id}_pay_ratio_trend.png"
    ratios = [case_row[f"PAY_AMT{i}"] / max(case_row[f"BILL_AMT{i}"], 1) for i in x]
    plt.figure(figsize=(7, 4))
    plt.plot(x, ratios, marker="o")
    plt.title("Pay ratio trend")
    plt.tight_layout()
    plt.savefig(p4, dpi=dpi)
    plt.close()
    output["pay_ratio_trend"] = p4

    X_one, feature_names = build_matrix(pd.DataFrame([case_row]), artifacts.encoder)
    explainer = shap.TreeExplainer(artifacts.model)
    shap_vals = np.array(explainer.shap_values(X_one)[0])
    order = np.argsort(np.abs(shap_vals))[::-1][:10]

    p5 = fig_dir / f"{case_id}_shap_top10.png"
    plt.figure(figsize=(8, 5))
    sns.barplot(x=shap_vals[order], y=np.array(feature_names)[order], orient="h")
    plt.title("Local SHAP Top 10")
    plt.tight_layout()
    plt.savefig(p5, dpi=dpi)
    plt.close()
    output["shap_top10"] = p5

    p6 = fig_dir / f"{case_id}_shap_waterfall.png"
    shap_exp = shap.Explanation(
        values=shap_vals,
        base_values=explainer.expected_value if not isinstance(explainer.expected_value, np.ndarray) else explainer.expected_value[0],
        data=X_one[0],
        feature_names=feature_names,
    )
    plt.figure()
    shap.plots.waterfall(shap_exp, max_display=10, show=False)
    plt.tight_layout()
    plt.savefig(p6, dpi=dpi, bbox_inches="tight")
    plt.close()
    output["shap_waterfall"] = p6

    p7 = fig_dir / f"{case_id}_peer_compare.png"
    compare_cols = ["BILL_AMT1", "PAY_AMT1", "util_1"]
    train_temp = train_df[compare_cols].copy()
    case_temp = pd.DataFrame([{k: case_row[k] for k in compare_cols}])
    melted_train = train_temp.melt(var_name="feature", value_name="value")
    melted_case = case_temp.melt(var_name="feature", value_name="value")
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=melted_train, x="feature", y="value")
    sns.scatterplot(data=melted_case, x="feature", y="value", color="red", s=80, label="case")
    plt.title("Peer group comparison (train baseline)")
    plt.tight_layout()
    plt.savefig(p7, dpi=dpi)
    plt.close()
    output["peer_compare"] = p7

    return output


def generate_docx_reports(
    data_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    artifacts: Artifacts,
    train_df: pd.DataFrame,
    config: Dict[str, Any],
    root: Path,
) -> None:
    """Generate Word reports with optional LLM-generated text."""
    from src.llm_reporting import (
        generate_section_text,
        markdown_to_docx_paragraphs,
        save_llm_output,
    )

    out = config["output_paths"]
    flagged_dir = root / out["reports_flagged"]
    fig_dir = root / out["reports_figures"]
    flagged_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    flagged = pred_df[pred_df["decision"] == 1].copy()
    sort_key = "EL" if config["decision_mode"] == "expected_loss" else "PD"
    flagged = flagged.sort_values(sort_key, ascending=False)
    flagged.to_csv(root / out["flagged_list"], index=False, encoding="utf-8-sig")
    max_reports = int(config["max_reports"])
    render_df = flagged.head(max_reports)

    data_index = data_df.set_index("case_id")
    reasons_dir = root / out["reports_reasons"]
    reporting_cfg = config.get("agentic", {}).get("reporting", {})
    use_llm = reporting_cfg.get("enabled", True)

    for _, row in render_df.iterrows():
        case_id = str(row["case_id"])
        case_row = data_index.loc[case_id]
        figures = _plot_case_figures(case_row, row, artifacts, train_df, fig_dir, config)
        reason_path = reasons_dir / f"{case_id}.json"
        reasons = []
        if reason_path.exists():
            payload = json.loads(reason_path.read_text(encoding="utf-8"))
            reasons = payload.get("reasons", [])

        # Prepare input data for LLM
        model_info = {
            "type": config["model"]["type"],
            "calibration": config["calibration"],
            "threshold": float(row.get("EL", row.get("PD", 0))) if config["decision_mode"] == "expected_loss" else float(row.get("PD", 0)),
            "data_period": "2005/04-2005/09",  # From prompt spec
        }

        figure_metadata = [
            {"key": k, "path": str(figures[k]), "description": f"Figure: {k}"}
            for k in [
                "pay_timeline",
                "bill_vs_pay",
                "util_trend",
                "pay_ratio_trend",
                "shap_top10",
                "shap_waterfall",
                "peer_compare",
            ]
        ]

        input_data = {
            "case_id": case_id,
            "pd": float(row["PD"]),
            "el": float(row.get("EL", 0)),
            "ead": float(row.get("EAD", 0)),
            "lgd": float(row.get("LGD", 0)),
            "decision_mode": str(row["decision_mode"]),
            "risk_band": str(row["risk_band"]),
            "reasons": reasons[: int(config["top_k_reasons"])],
            "figures": figure_metadata,
            "model_info": model_info,
        }

        doc = Document()
        doc.add_heading(f"Credit Risk Case Report - {case_id}", level=1)

        llm_outputs = {}

        # Section 1: Case Summary
        doc.add_heading("1. Case Summary", level=2)
        if use_llm:
            section_text = generate_section_text("case_summary", input_data, config, root)
            llm_outputs["case_summary"] = section_text
            markdown_to_docx_paragraphs(doc, section_text)
        else:
            doc.add_paragraph(
                f"個案 {case_id} 被標記為高風險。違約機率 (PD) 為 {row['PD']:.4f}，"
                f"決策模式為 {row['decision_mode']}，風險等級為 {row['risk_band']}。"
            )

        # Section 2: Decision Basis
        doc.add_heading("2. Model Output and Decision Basis", level=2)
        if use_llm:
            section_text = generate_section_text("decision_basis", input_data, config, root)
            llm_outputs["decision_basis"] = section_text
            markdown_to_docx_paragraphs(doc, section_text)
        else:
            doc.add_paragraph(
                f"決策={int(row['decision'])}, EAD={row['EAD']:.2f}, LGD={row['LGD']:.2f}, EL={row['EL']:.2f}。"
                f"模型類型={config['model']['type']}，校準方式={config['calibration']}。"
            )

        # Section 3: Principal Reasons
        doc.add_heading("3. Principal Reasons", level=2)
        if use_llm:
            section_text = generate_section_text("principal_reasons", input_data, config, root)
            llm_outputs["principal_reasons"] = section_text
            markdown_to_docx_paragraphs(doc, section_text)
        else:
            for r in reasons[: max(1, min(5, int(config["top_k_reasons"])))]:
                doc.add_paragraph(
                    f"[{r['reason_code']}] {r['title']} | percentile={r['percentile']:.2%} | shap={r['shap_value']:.4f}"
                )

        # Section 4: Behavior Trend
        doc.add_heading("4. Behavior Trend Analysis", level=2)
        if use_llm:
            section_text = generate_section_text("behavior_trend", input_data, config, root)
            llm_outputs["behavior_trend"] = section_text
            markdown_to_docx_paragraphs(doc, section_text)
        else:
            doc.add_paragraph("請參閱插入的趨勢圖表，了解 PAY/BILL/PAY_AMT 的動態變化。")

        # Section 5: Loss View
        if config["decision_mode"] == "expected_loss":
            doc.add_heading("5. Loss View (Optional)", level=2)
            if use_llm:
                section_text = generate_section_text("loss_view", input_data, config, root)
                llm_outputs["loss_view"] = section_text
                markdown_to_docx_paragraphs(doc, section_text)
            else:
                doc.add_paragraph(f"預期損失 (EL)={row['EL']:.2f}，在 LGD={row['LGD']:.2f} 的假設下計算。")

        # Section 6: Suggested Actions
        doc.add_heading("6. Suggested Actions and Monitoring Triggers", level=2)
        if use_llm:
            section_text = generate_section_text("suggested_actions", input_data, config, root)
            llm_outputs["suggested_actions"] = section_text
            markdown_to_docx_paragraphs(doc, section_text)
        else:
            doc.add_paragraph("建議進行人工覆核，考慮降額，並設定每月趨勢監控觸發條件。")

        # Section 7: Limitations
        doc.add_heading("7. Limitations", level=2)
        if use_llm:
            section_text = generate_section_text("limitations", input_data, config, root)
            llm_outputs["limitations"] = section_text
            markdown_to_docx_paragraphs(doc, section_text)
        else:
            doc.add_paragraph("預測機率並非必然結果。SHAP 解釋是關聯性而非因果性。")

        # Insert figures
        for key in [
            "pay_timeline",
            "bill_vs_pay",
            "util_trend",
            "pay_ratio_trend",
            "shap_top10",
            "shap_waterfall",
            "peer_compare",
        ]:
            doc.add_paragraph(f"圖表: {key}")
            doc.add_picture(str(figures[key]), width=Inches(6.5))

        doc.save(flagged_dir / f"{case_id}.docx")

        # Save LLM outputs for audit
        if use_llm and llm_outputs:
            save_llm_output(
                case_id,
                llm_outputs,
                reasons_dir / f"{case_id}_llm_text.json",
            )


def save_artifacts(root: Path, config: Dict[str, Any], artifacts: Artifacts) -> None:
    art_dir = root / config["output_paths"]["artifacts"]
    art_dir.mkdir(parents=True, exist_ok=True)
    artifacts.model.save_model(str(art_dir / "model.xgb"))
    if artifacts.calibrator is not None:
        joblib.dump(artifacts.calibrator, art_dir / "calibrator.pkl")
    with (art_dir / "feature_list.json").open("w", encoding="utf-8") as f:
        json.dump(artifacts.feature_list, f, indent=2, ensure_ascii=False)
    with (art_dir / "global_importance.json").open("w", encoding="utf-8") as f:
        json.dump(artifacts.global_importance, f, indent=2, ensure_ascii=False)
    with (art_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(artifacts.metadata, f, indent=2, ensure_ascii=False)
    with (art_dir / "preprocess.pkl").open("wb") as f:
        pickle.dump(
            {
                "encoder": artifacts.encoder,
                "feature_list": artifacts.feature_list,
                "train_percentiles": artifacts.train_percentiles,
            },
            f,
        )
    if artifacts.baseline_model is not None:
        joblib.dump(artifacts.baseline_model, art_dir / "baseline_lr.pkl")


def run_full_pipeline(root: Path, config_path: Path) -> None:
    config = load_config(config_path)
    ensure_dirs(config, root)
    target_col = config["target_column"]
    id_col = config.get("id_column", "ID")

    train_csv = root / config["datasets"]["train_path"]
    ext_test_csv = root / config["datasets"]["test_path"]
    df = pd.read_csv(train_csv)
    df = assign_case_id(df, id_col)
    df = build_derived_features(df)

    profile = build_data_profile(df)
    art_dir = root / config["output_paths"]["artifacts"]
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "data_profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")

    train_df, valid_df, test_df, splits = split_data(df, config, target_col)
    splits.to_csv(art_dir / "splits.csv", index=False, encoding="utf-8-sig")

    artifacts = train_models(train_df, valid_df, config, target_col)
    save_artifacts(root, config, artifacts)

    valid_pred, valid_metrics = evaluate_split(valid_df, artifacts, config, target_col=target_col, split_name="valid")
    test_pred, test_metrics = evaluate_split(test_df, artifacts, config, target_col=target_col, split_name="test")
    metrics = {"valid": valid_metrics, "test": test_metrics}
    (art_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    model_for_pd = artifacts.calibrator if artifacts.calibrator is not None else artifacts.model
    X_valid, _ = build_matrix(valid_df, artifacts.encoder)
    valid_pd = _predict_pd(model_for_pd, X_valid)
    save_summary_plots(
        valid_df[target_col].to_numpy(),
        valid_pd,
        root / config["output_paths"]["reports_figures"] / "roc_or_pr.png",
        root / config["output_paths"]["reports_figures"] / "calibration_curve.png",
    )

    valid_reason_stats = generate_reason_codes(
        valid_df,
        valid_pred,
        artifacts,
        config,
        root / config["output_paths"]["reports_reasons"],
        train_df,
    )
    _ = valid_reason_stats
    generate_docx_reports(valid_df, valid_pred, artifacts, train_df, config, root)

    pred_dir = root / config["output_paths"]["predictions"]
    pred_dir.mkdir(parents=True, exist_ok=True)
    valid_pred.to_csv(pred_dir / "valid_predictions.csv", index=False, encoding="utf-8-sig")
    test_pred.to_csv(pred_dir / "internal_test_predictions.csv", index=False, encoding="utf-8-sig")

    ext_test = pd.read_csv(ext_test_csv)
    ext_test = assign_case_id(ext_test, id_col)
    ext_test = build_derived_features(ext_test)
    ext_pred, _ = evaluate_split(ext_test, artifacts, config, target_col=None, split_name="test_external")

    reason_summary = []
    for _, row in ext_pred.iterrows():
        if int(row["decision"]) == 1:
            reason_summary.append("HighRisk by model score and reason codes in reports/reasons")
        else:
            reason_summary.append("LowRisk")
    ext_pred["reason_code_id"] = np.where(ext_pred["decision"] == 1, "HIGH_RISK_REASON_SET", "LOW_RISK")
    ext_pred["summary"] = reason_summary
    ext_pred.to_csv(pred_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
