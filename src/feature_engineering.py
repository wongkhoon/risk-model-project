"""
feature_engineering.py

Build a model-ready feature table from simulated raw batch data.

Design goals
------------
This module mirrors the historical logic used to create `clean_df.parquet`
closely enough to support a credible production-style inference simulation.

Key behaviors
-------------
- Renames underwriting columns using the original prefix mapping
- Aggregates ACH/payment data to loan level
- Merges underwriting + loan + payment-derived features
- Keeps only rows matched across all three sources
- Drops redundant columns previously removed in historical preprocessing
- Aligns output to the frozen training feature schema
- Preserves identifying columns (anon_ssn, loanId, loanStatus,
  applicationDate) separately for prediction traceability

Important note
--------------
This is a production-style reconstruction intended for portfolio use.
It focuses on the essential historical logic that defines the modeling
population and feature structure.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import BATCH_KEY_COLUMN, MODELS_DIR
from src.logging_config import setup_logging

# Create a named logger for this script.
logger = setup_logging("feature_engineering")

# ---------------------------------------------------------------------------
# Identifying columns to preserve for prediction traceability.
#
# These columns come from different source datasets:
#   - From loan data:         anon_ssn, loanId, applicationDate,
#                             clarityFraudId, originatedDate, loanStatus
#   - From underwriting data: underwritingid, clearfraudscore
#
# Linkage keys:
#   - underwritingid (underwriting) = clarityFraudId (loan)
#   - loanId is present in both loan and ACH payment datasets
#
# These columns are dropped during feature engineering but are returned
# separately so every prediction can be traced back to its source record.
# ---------------------------------------------------------------------------
ID_COLUMNS = [
    "anon_ssn",
    "loanId",
    "applicationDate",
    "underwritingid",
    "clarityFraudId",
    "originatedDate",
    "clearfraudscore",
    "loanStatus",
]
# ID_COLUMNS = ["anon_ssn", "loanId", "loanStatus", "applicationDate"]

# ---------------------------------------------------------------------------
# Historical prefix mapping for underwriting column names.
# ---------------------------------------------------------------------------
PREFIX_MAP = {
    ".underwritingdataclarity.clearfraud.clearfraudinquiry.": "cfinq.",
    ".underwritingdataclarity.clearfraud.clearfraudindicator.": "cfind.",
    ".underwritingdataclarity.clearfraud.clearfraudidentityverification.": "cfindvrfy.",
}


PRODUCTION_PARAMS_PATH = MODELS_DIR / "best_params_xgboost_v1.json"


def _load_expected_features() -> list[str]:
    """Load frozen feature schema from production configuration."""
    if not PRODUCTION_PARAMS_PATH.exists():
        raise FileNotFoundError(
            f"Production params not found at {PRODUCTION_PARAMS_PATH}. "
            "Check the XGBoost configuration."
        )

    with PRODUCTION_PARAMS_PATH.open("r", encoding="utf-8") as file_obj:
        config = json.load(file_obj)

    return config["feature_columns"]


def _strip_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace from object/string columns to improve key consistency."""
    df = df.copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(lambda value: value.strip() if isinstance(value, str) else value)
    return df


def _rename_underwriting_columns(cuv_df: pd.DataFrame) -> pd.DataFrame:
    """Apply the historical underwriting prefix shortening logic."""
    cuv_df = cuv_df.copy()
    cuv_df.rename(
        columns=lambda col: next(
            (
                col.replace(original, new, 1)
                for original, new in PREFIX_MAP.items()
                if col.startswith(original)
            ),
            col,
        ),
        inplace=True,
    )
    return cuv_df


def _is_bool_nan_col(col: pd.Series) -> bool:
    """Check whether a column contains only True/False/NA values."""
    uniq_vals = set(col.dropna().unique())
    return uniq_vals <= {True, False}


def _aggregate_payments(payment_df: pd.DataFrame) -> pd.DataFrame:
    """
    Recreate the core historical loan-level payment feature engineering logic.

    Returns
    -------
    pd.DataFrame
        Loan-level payment aggregate features keyed by loanId.
    """
    payment_df = payment_df.copy()

    required_payment_columns = {
        BATCH_KEY_COLUMN,
        "paymentDate",
        "paymentAmount",
        "paymentStatus",
        "principal",
        "fees",
        "isCollection",
        "paymentReturnCode",
    }
    missing_payment_cols = required_payment_columns - set(payment_df.columns)
    if missing_payment_cols:
        raise ValueError(
            f"payment_df missing required columns for aggregation: {sorted(missing_payment_cols)}"
        )

    # Reject missing flags, text and numbers, including 0 and 1.
    flags = payment_df["isCollection"]
    if not isinstance(flags, pd.Series) or not all(isinstance(v, (bool, np.bool_)) for v in flags):
        raise ValueError("isCollection requires a Boolean on every payment")
    payment_df = payment_df.dropna(subset=[BATCH_KEY_COLUMN]).reset_index(drop=True)

    # Historical logic: treat missing paymentStatus as "None".
    payment_df["paymentStatus_recode"] = payment_df["paymentStatus"].fillna("None")

    # Historical logic: recode collection indicator.
    payment_df["isCollection_recode"] = payment_df["isCollection"].map(
        {True: "custom", False: "non custom"}
    )

    # Historical logic: missing return code treated as visible category.
    payment_df["paymentReturnCode"] = payment_df["paymentReturnCode"].fillna("NaN").astype(str)

    # Loan-specific totals using Checked/Complete statuses.
    sum_df = (
        payment_df[payment_df["paymentStatus"].isin(["Checked", "Complete"])]
        .groupby(BATCH_KEY_COLUMN)[["principal", "fees", "paymentAmount"]]
        .sum()
        .rename(columns=lambda col: f"{col}_tot")
        .reset_index()
    )

    # Status-specific numerical summaries.
    melted_df = payment_df.melt(
        id_vars=[BATCH_KEY_COLUMN, "paymentStatus_recode"],
        value_vars=["principal", "fees", "paymentAmount"],
        var_name="type",
        value_name="amount",
    ).replace({"type": {"paymentAmount": "pymtAmt"}})

    num_agg = melted_df.pivot_table(
        index=BATCH_KEY_COLUMN,
        columns=["type", "paymentStatus_recode"],
        values="amount",
        aggfunc=["sum", "mean", "median", "std", "count", "min", "max"],
        fill_value=0,
    )

    num_agg.columns = [
        "_".join(col).replace("median", "med").replace("count", "cnt").strip()
        for col in num_agg.columns.values
    ]
    num_agg.reset_index(inplace=True)

    # Days between payments.
    payment_df.sort_values(by=[BATCH_KEY_COLUMN, "paymentDate"], inplace=True)
    payment_df["days_btw_pymts"] = (
        payment_df.groupby(BATCH_KEY_COLUMN)["paymentDate"].diff().dt.days
    )
    payment_df["days_btw_pymts"] = payment_df["days_btw_pymts"].fillna(0)

    days_btw_pymts = (
        payment_df.groupby(BATCH_KEY_COLUMN)["days_btw_pymts"]
        .agg(
            sum_days_btw_pymts="sum",
            mean_days_btw_pymts="mean",
            med_days_btw_pymts="median",
            std_days_btw_pymts="std",
            cnt_days_btw_pymts="count",
            min_days_btw_pymts="min",
            max_days_btw_pymts="max",
        )
        .reset_index()
    )

    # Categorical counts by loanId.
    cat_features = ["isCollection_recode", "paymentStatus_recode", "paymentReturnCode"]
    cat_count_dfs: list[pd.DataFrame] = []

    for feat in cat_features:
        cat_counts = payment_df.groupby(BATCH_KEY_COLUMN)[feat].value_counts().unstack(fill_value=0)

        if feat == "isCollection_recode":
            cat_counts.columns = [f"cnt_{col}" for col in cat_counts.columns]
        elif feat == "paymentStatus_recode":
            cat_counts.columns = [f"cnt_pymtStatus_{col}" for col in cat_counts.columns]
        elif feat == "paymentReturnCode":
            cat_counts.columns = [f"cnt_pymtRCode_{col}" for col in cat_counts.columns]
            cat_counts = cat_counts.reindex(payment_df[BATCH_KEY_COLUMN].unique(), fill_value=0)

        cat_count_dfs.append(cat_counts)

    cat_agg = pd.concat(cat_count_dfs, axis=1).reset_index()

    # First payment with paymentAmount > 0.
    positive_payment_df = payment_df[payment_df["paymentAmount"] > 0]
    earliest_df = positive_payment_df.loc[
        positive_payment_df.groupby(BATCH_KEY_COLUMN)["paymentDate"].idxmin(),
        [BATCH_KEY_COLUMN, "paymentDate", "paymentAmount", "paymentStatus_recode"],
    ].rename(
        columns={
            "paymentDate": "fpymtDate",
            "paymentAmount": "fpymtAmt",
            "paymentStatus_recode": "fpymtStatus",
        }
    )

    # Keep one row per non-null loan ID, including loans with only rejected payments.
    result = payment_df[[BATCH_KEY_COLUMN]].dropna().drop_duplicates()
    for summary in (sum_df, days_btw_pymts, num_agg, cat_agg, earliest_df):
        result = result.merge(summary, on=BATCH_KEY_COLUMN, how="left", validate="one_to_one")

    return result


def _apply_historical_type_logic(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the most important historical dtype normalization rules.

    This improves consistency with the modeling table while keeping the code
    right-sized for a portfolio project.
    """
    df = df.copy()

    # Convert object columns that are logically boolean to nullable boolean.
    bool_obj_cols = [
        col for col in df.select_dtypes(include=["object"]).columns if _is_bool_nan_col(df[col])
    ]
    for col in bool_obj_cols:
        df[col] = df[col].astype("boolean")

    # Historical conversion for selected binary fields.
    for col in ["isFunded", "hasCF"]:
        if col in df.columns:
            df[col] = df[col].astype("boolean")

    int32_candidates = [
        "cfinq.thirtydaysago",
        "cfinq.twentyfourhoursago",
        "cfinq.oneminuteago",
        "cfinq.onehourago",
        "cfinq.ninetydaysago",
        "cfinq.sevendaysago",
        "cfinq.tenminutesago",
        "cfinq.fifteendaysago",
        "cfinq.threesixtyfivedaysago",
        "cfind.totalnumberoffraudindicators",
        "cfind.maxnumberofssnswithanybankaccount",
        "nPaidOff",
    ] + [col for col in df.columns if col.startswith("cnt_")]

    for col in int32_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int32")

    # Historical specific conversion.
    if "cfindvrfy.overallmatchreasoncode" in df.columns:
        df["cfindvrfy.overallmatchreasoncode"] = pd.to_numeric(
            df["cfindvrfy.overallmatchreasoncode"],
            errors="coerce",
        ).astype("Int32")

    # Convert selected object/code columns to categorical, excluding identifiers.
    categorical_candidates = [col for col in df.select_dtypes(include=["object"]).columns] + [
        col for col in df.select_dtypes(exclude=["object"]).columns if col.endswith("code")
    ]

    excluded_ids = {"underwritingid", "loanId", "anon_ssn", "clarityFraudId"}
    for col in categorical_candidates:
        if col not in excluded_ids and col in df.columns:
            df[col] = df[col].astype("category")

    return df


def build_features(
    loan_df: pd.DataFrame,
    ach_df: pd.DataFrame,
    underwriting_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a model-ready feature dataframe from simulated raw batch data.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        - First: model-ready features aligned to the frozen schema.
        - Second: identifying columns (anon_ssn, loanId, loanStatus,
          applicationDate) for prediction traceability. Not used as
          model inputs.

    Important
    ---------
    This function keeps only rows matched across all three datasets:
    - underwriting
    - loan
    - payment/ACH-derived aggregates

    This is intended to match how the historical clean_df.parquet
    modeling table was built.
    """

    cfg = json.loads(PRODUCTION_PARAMS_PATH.read_bytes())
    loan, pay, cu = map(_strip_object_columns, (loan_df, ach_df, underwriting_df))
    cu = _rename_underwriting_columns(cu).dropna(subset=["underwritingid"])
    cu["clearfraudscore"] = pd.to_numeric(cu["clearfraudscore"])
    pay["paymentDate"] = pd.to_datetime(pay["paymentDate"], format="ISO8601")
    for col in loan.columns.intersection(["applicationDate", "originatedDate"]):
        loan[col] = pd.to_datetime(loan[col], format="ISO8601")
    # Only absent payment summaries get zero. Keep existing nulls.
    agg = _aggregate_payments(pay)
    prefixes = ("cnt_", "sum_", "min_", "max_", "mean_", "med_", "std_")
    buckets = [c for c in cfg["feature_columns"] if c.startswith(prefixes) and not c.endswith("_days_btw_pymts")]
    agg = agg.reindex(columns=agg.columns.union(buckets, sort=False), fill_value=0)
    loan = loan.dropna(subset=["clarityFraudId", "loanId"])
    linked = cu.merge(loan, left_on="underwritingid", right_on="clarityFraudId", validate="one_to_many")
    joined = linked.merge(agg, on="loanId", validate="one_to_one")

    # Select raw predictors strictly and use the trained category order.
    raw = joined[cfg["feature_columns"]].astype(object)
    types = dict.fromkeys(raw, "Float32")
    types.update({c: pd.CategoricalDtype(v) for c, v in cfg["categories"].items()})
    X = raw.astype(types)
    if X.empty or not X.isna().equals(raw.isna()) or np.isinf(X.select_dtypes("number")).any(axis=None):
        raise ValueError("No matches, unknown category or invalid number")
    logger.info("XGBoost | Loans %d | Predictors %d", *X.shape)
    return X, joined[[c for c in ID_COLUMNS if c in joined]].copy()
