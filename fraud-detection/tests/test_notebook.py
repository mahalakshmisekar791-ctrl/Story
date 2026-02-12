from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest
import joblib
import sklearn

# =============================================================================
# Path configuration (verifier layout)
# =============================================================================

NOTEBOOK_DIR = Path("./environment")
DATA_DIR = NOTEBOOK_DIR / "data"
VERIFIER_DIR = Path("./logs/verifier")

# Inputs
DATA_CSV = DATA_DIR / "fraud_transactions.csv"

# Outputs (as named in the task)
CLEANED_CSV = NOTEBOOK_DIR / "cleaned_data.csv"
TRAIN_CSV = NOTEBOOK_DIR / "ready_to_train_data.csv"
REVIEW_QUEUE_CSV = NOTEBOOK_DIR / "review_queue.csv"
FEATURE_JSON = NOTEBOOK_DIR / "feature_manifest.json"
EVAL_JSON = NOTEBOOK_DIR / "eval_report.json"
EDA_PNG = NOTEBOOK_DIR / "eda_quicklook.png"
OBJECT_ROWS_PNG = NOTEBOOK_DIR / "object_rows_bars.png"
RISK_SCORE_PNG = NOTEBOOK_DIR / "risk_score_plot.png"

# Some solutions also persist a model artifact; if present we sanity-check it.
MODEL_PATH = NOTEBOOK_DIR / "fraud_model.joblib"

# Notebook variables emitted by the verifier
VARIABLES_JSON = VERIFIER_DIR / "notebook_variables.json"

SAVED_VARS = ['Transaction_Type_counts', 'Device_Type_counts', 'Location_counts', 'Merchant_Category_counts', 'Card_Type_counts', 'Authentication_Method_counts', 'location_wise_fraud', 'top_5_days_fraud', 'top_5_months_fraud', 'fraud_most_common_authentication', 'day_fraud', 'top_5_card_age_fraud_range', 'location_wise_fraud_card_types', 'SEED', 'dataset_shape', 'columns_seen', 'target_name', 'id_columns', 'duplicate_row_count', 'duplicate_transaction_id_count', 'missing_by_column', 'numeric_summary_train', 'category_levels_snapshot', 'weekend_consistency_flag', 'weekend_mismatch_rate', 'wide_range_cols', 'train_time_range', 'eval_time_range', 'unparseable_timestamp_count', 'split_sizes', 'high_balance_user_common', 'len_hb_df', 'most_used', 'len_elig_df', 'most_common_hour', 'threshold']

@pytest.fixture
def notebook_variables() -> dict:
    """Load and return the variables assigned in the notebook."""
    variables_path = VERIFIER_DIR / "notebook_variables.json"
    if not variables_path.exists():
        raise ValueError("notebook_variables.json not found - variable extraction may have failed")
    with open(variables_path, "r") as f:
        return json.load(f)
    
# -----------------------------------------------------------------------------
# Shared column sets + data fixtures (avoid monolithic tests / repeated reads)
# -----------------------------------------------------------------------------
CATEGORICAL_COLS = [
    "Transaction_Type",
    "Device_Type",
    "Location",
    "Merchant_Category",
    "Card_Type",
    "Authentication_Method",
]

BINARY_COLS = [
    "IP_Address_Flag",
    "Previous_Fraudulent_Activity",
    "Is_Weekend",
    "Fraud_Label",
]

@pytest.fixture(scope="session")
def cleaned_df() -> pd.DataFrame:
    return pd.read_csv(CLEANED_CSV)

@pytest.fixture(scope="session")
def train_df() -> pd.DataFrame:
    return pd.read_csv(TRAIN_CSV)

    
def test_files_exist() -> None:
    """Test if all output files exist and are non-empty."""
    files_to_check = [
        (CLEANED_CSV, "cleaned_data.csv"),
        (TRAIN_CSV, "ready_to_train_data.csv"),
        (REVIEW_QUEUE_CSV, "review_queue.csv"),
        (FEATURE_JSON, "feature_manifest.json"),
        (EVAL_JSON, "eval_report.json"),
        (EDA_PNG, "eda_quicklook.png"),
        (OBJECT_ROWS_PNG, "object_rows_bars.png"),
        (RISK_SCORE_PNG, "risk_score_plot.png"),
        (MODEL_PATH, "fraud_model.joblib"),
    ]

    for file_path, file_name in files_to_check:
        assert file_path.exists(), f"{file_name} does not exist at {file_path}"
        assert file_path.stat().st_size > 0, f"{file_name} exists but is empty"

Transaction_Type_counts = {'pos': 12549, 'online': 12546, 'atm withdrawal': 12453, 'bank transfer': 12452}
Device_Type_counts = {'tablet': 16779, 'mobile': 16640, 'laptop': 16581}
Location_counts = {'tokyo': 10208, 'mumbai': 9994, 'london': 9945, 'sydney': 9938, 'new york': 9915}
Merchant_Category_counts = {'clothing': 10033, 'groceries': 10019, 'travel': 10015, 'restaurants': 9976, 'electronics': 9957}
Card_Type_counts =  {'mastercard': 12693, 'visa': 12560, 'amex': 12419, 'discover': 12328}
Authentication_Method_counts = {'biometric': 12591, 'pin': 12586, 'password': 12457, 'otp': 12366}
risk_score_okay = True
location_wise_fraud = {'tokyo': 3315, 'new york': 3221, 'sydney': 3194, 'london': 3181, 'mumbai': 3156}
top_5_days_fraud = {'23-02-2023': 68, '22-11-2023': 60, '09-05-2023': 60, '29-01-2023': 59, '14-01-2023': 59}
top_5_months_fraud = {'08-2023': 1434, '12-2023': 1396, '01-2023': 1386, '03-2023': 1360, '07-2023': 1354}
fraud_most_common_authentication = 'biometric'
day_fraud = {'weekday': 11358, 'weekend': 4709}
top_5_card_age_fraud_range = {'80 89': 720, '20 29': 714, '140 149': 711, '70 79': 704, '30 39': 698}
location_wise_fraud_card_types = {'london_amex': 819, 'london_discover': 809, 'mumbai_discover': 805, 'mumbai_amex': 790, 'new york_visa': 851, 'new york_discover': 796, 'sydney_amex': 821, 'sydney_mastercard': 821, 'tokyo_mastercard': 865, 'tokyo_discover': 835}
SEED = 123
dataset_shape = "50000 x 21"
columns_seen = ['Transaction_ID', 'User_ID', 'Transaction_Amount', 'Transaction_Type', 'Timestamp', 'Account_Balance', 'Device_Type', 'Location', 'Merchant_Category', 'IP_Address_Flag', 'Previous_Fraudulent_Activity', 'Daily_Transaction_Count', 'Avg_Transaction_Amount_7d', 'Failed_Transaction_Count_7d', 'Card_Type', 'Card_Age', 'Transaction_Distance', 'Authentication_Method', 'Risk_Score', 'Is_Weekend', 'Fraud_Label']
target_name = "Fraud_Label"
id_columns = ['Transaction_ID', 'User_ID']
duplicate_row_count = 0
duplicate_transaction_id_count = 0
missing_by_column = {}
numeric_summary_train = {'Transaction_Amount': {'median': 70.18, 'p1': 1.02, 'p99': 454.29}, 'Account_Balance': {'median': 50509.44, 'p1': 1403.41, 'p99': 98992.74}, 'Avg_Transaction_Amount_7d': {'median': 256.87, 'p1': 15.05, 'p99': 495.1}, 'Transaction_Distance': {'median': 2498.01, 'p1': 52.54, 'p99': 4954.62}, 'Risk_Score': {'median': 0.5, 'p1': 0.01, 'p99': 0.99}}
category_levels_snapshot = {'Transaction_Type': {'top_value': 'pos', 'count': 10084}, 'Device_Type': {'top_value': 'tablet', 'count': 13367}, 'Card_Type': {'top_value': 'mastercard', 'count': 10136}, 'Merchant_Category': {'top_value': 'clothing', 'count': 8063}, 'Authentication_Method': {'top_value': 'pin', 'count': 10064}, 'Location': {'top_value': 'tokyo', 'count': 8152}}
weekend_consistency_flag = False
weekend_mismatch_rate = 0.4151
wide_range_cols = ['Account_Balance',
  'Avg_Transaction_Amount_7d',
  'Transaction_Amount',
  'Transaction_Distance']
train_time_range = {'start': '2023-01-01T00:01:00', 'end': '2023-10-19T20:08:00'}
eval_time_range = {'start': '2023-10-19T20:16:00', 'end': '2023-12-31T23:50:00'}
unparseable_timestamp_count = 0
split_sizes = "40000:10000"
high_balance_user_common = {'Transaction_Type': 'bank transfer', 'Merchant_Category': 'restaurants', 'Location': 'tokyo', 'Card_Type': 'mastercard'}
len_hb_df = 5314
most_used = {'Transaction_Type': 'pos',
 'Device_Type': 'tablet',
 'Location': 'sydney',
 'Merchant_Category': 'travel',
 'Card_Type': 'amex',
 'Authentication_Method': 'biometric',
 'average_transaction_amount': 97.71,
 'average_account_balance': 49412.66}
len_elig_df = 146
most_common_hour = 16
threshold = 0.6

class TestVariables:
    """Test if required variables have correct values."""

    def test_transaction_type_counts(self, notebook_variables: dict) -> None:
        """Test Transaction_Type distribution."""
        actual = notebook_variables.get("Transaction_Type_counts")
        assert actual == Transaction_Type_counts, f"Transaction_Type_counts mismatch: expected {Transaction_Type_counts}, got {actual}"

    def test_device_type_counts(self, notebook_variables: dict) -> None:
        """Test Device_Type distribution."""
        actual = notebook_variables.get("Device_Type_counts")
        assert actual == Device_Type_counts, f"Device_Type_counts mismatch: expected {Device_Type_counts}, got {actual}"

    def test_location_counts(self, notebook_variables: dict) -> None:
        """Test Location distribution."""
        actual = notebook_variables.get("Location_counts")
        assert actual == Location_counts, f"Location_counts mismatch: expected {Location_counts}, got {actual}"

    def test_merchant_category_counts(self, notebook_variables: dict) -> None:
        """Test Merchant_Category distribution."""
        actual = notebook_variables.get("Merchant_Category_counts")
        assert actual == Merchant_Category_counts, f"Merchant_Category_counts mismatch: expected {Merchant_Category_counts}, got {actual}"

    def test_card_type_counts(self, notebook_variables: dict) -> None:
        """Test Card_Type distribution."""
        actual = notebook_variables.get("Card_Type_counts")
        assert actual == Card_Type_counts, f"Card_Type_counts mismatch: expected {Card_Type_counts}, got {actual}"

    def test_authentication_method_counts(self, notebook_variables: dict) -> None:
        """Test Authentication_Method distribution."""
        actual = notebook_variables.get("Authentication_Method_counts")
        assert actual == Authentication_Method_counts, f"Authentication_Method_counts mismatch: expected {Authentication_Method_counts}, got {actual}"

    def test_risk_score_okay(self, notebook_variables: dict) -> None:
        """Test risk_score_okay flag."""
        actual = notebook_variables.get("risk_score_okay")
        assert actual == risk_score_okay, f"risk_score_okay mismatch: expected {risk_score_okay}, got {actual}"

    def test_location_wise_fraud(self, notebook_variables: dict) -> None:
        """Test location-wise fraud distribution."""
        actual = notebook_variables.get("location_wise_fraud")
        assert actual == location_wise_fraud, f"location_wise_fraud mismatch: expected {location_wise_fraud}, got {actual}"

    def test_top_5_days_fraud(self, notebook_variables: dict) -> None:
        """Test top 5 days with fraud."""
        actual = notebook_variables.get("top_5_days_fraud")
        assert actual == top_5_days_fraud, f"top_5_days_fraud mismatch: expected {top_5_days_fraud}, got {actual}"

    def test_top_5_months_fraud(self, notebook_variables: dict) -> None:
        """Test top 5 months with fraud."""
        actual = notebook_variables.get("top_5_months_fraud")
        assert actual == top_5_months_fraud, f"top_5_months_fraud mismatch: expected {top_5_months_fraud}, got {actual}"

    def test_fraud_most_common_authentication(self, notebook_variables: dict) -> None:
        """Test most common authentication method in fraud cases."""
        actual = notebook_variables.get("fraud_most_common_authentication")
        assert actual == fraud_most_common_authentication, f"fraud_most_common_authentication mismatch: expected {fraud_most_common_authentication}, got {actual}"

    def test_day_fraud(self, notebook_variables: dict) -> None:
        """Test weekday vs weekend fraud distribution."""
        actual = notebook_variables.get("day_fraud")
        assert actual == day_fraud, f"day_fraud mismatch: expected {day_fraud}, got {actual}"

    def test_top_5_card_age_fraud_range(self, notebook_variables: dict) -> None:
        """Test top 5 card age ranges for fraud."""
        actual = notebook_variables.get("top_5_card_age_fraud_range")
        assert actual == top_5_card_age_fraud_range, f"top_5_card_age_fraud_range mismatch: expected {top_5_card_age_fraud_range}, got {actual}"

    def test_location_wise_fraud_card_types(self, notebook_variables: dict) -> None:
        """Test location-wise fraud by card type."""
        actual = notebook_variables.get("location_wise_fraud_card_types")
        assert actual == location_wise_fraud_card_types, f"location_wise_fraud_card_types mismatch: expected {location_wise_fraud_card_types}, got {actual}"

    def test_SEED(self, notebook_variables: dict) -> None:
        """Test SEED constant."""
        actual = notebook_variables.get("SEED")
        assert actual == SEED, f"SEED mismatch: expected {SEED}, got {actual}"

    def test_dataset_shape(self, notebook_variables: dict) -> None:
        """Test dataset shape string."""
        actual = notebook_variables.get("dataset_shape")
        assert actual == dataset_shape, f"dataset_shape mismatch: expected {dataset_shape}, got {actual}"

    def test_columns_seen(self, notebook_variables: dict) -> None:
        """Test columns seen in dataset."""
        actual = notebook_variables.get("columns_seen")
        assert actual is not None, "columns_seen not found"
        assert actual == columns_seen, f"columns_seen mismatch: expected {columns_seen}, got {actual}"

    def test_target_name(self, notebook_variables: dict) -> None:
        """Test target column name."""
        actual = notebook_variables.get("target_name")
        assert actual == target_name, f"target_name mismatch: expected {target_name}, got {actual}"

    def test_id_columns(self, notebook_variables: dict) -> None:
        """Test ID columns."""
        actual = notebook_variables.get("id_columns")
        assert actual == id_columns, f"id_columns mismatch: expected {id_columns}, got {actual}"

    def test_duplicate_row_count(self, notebook_variables: dict) -> None:
        """Test duplicate row count."""
        actual = notebook_variables.get("duplicate_row_count")
        assert actual == duplicate_row_count, f"duplicate_row_count mismatch: expected {duplicate_row_count}, got {actual}"

    def test_duplicate_transaction_id_count(self, notebook_variables: dict) -> None:
        """Test duplicate transaction ID count."""
        actual = notebook_variables.get("duplicate_transaction_id_count")
        assert actual == duplicate_transaction_id_count, f"duplicate_transaction_id_count mismatch: expected {duplicate_transaction_id_count}, got {actual}"

    def test_missing_by_column(self, notebook_variables: dict) -> None:
        """Test missing values by column."""
        actual = notebook_variables.get("missing_by_column")
        assert actual == missing_by_column, f"missing_by_column mismatch: expected {missing_by_column}, got {actual}"

    def test_numeric_summary_train(self, notebook_variables: dict) -> None:
        """Test numeric summary statistics for training set."""
        actual = notebook_variables.get("numeric_summary_train")
        assert actual is not None, "numeric_summary_train not found"
        
        for col, stats in numeric_summary_train.items():
            assert col in actual, f"Column {col} not in numeric_summary_train"
            for stat_name, exp_val in stats.items():
                act_val = actual[col].get(stat_name)
                assert act_val is not None, f"{col}.{stat_name} not found"
                assert abs(act_val - exp_val) < 0.1, f"{col}.{stat_name} mismatch: expected {exp_val}, got {act_val}"

    def test_category_levels_snapshot(self, notebook_variables: dict) -> None:
        """Test category levels snapshot."""
        actual = notebook_variables.get("category_levels_snapshot")
        assert actual == category_levels_snapshot, f"category_levels_snapshot mismatch: expected {category_levels_snapshot}, got {actual}"

    def test_weekend_consistency_flag(self, notebook_variables: dict) -> None:
        """Test weekend consistency flag."""
        actual = notebook_variables.get("weekend_consistency_flag")
        assert actual == weekend_consistency_flag, f"weekend_consistency_flag mismatch: expected {weekend_consistency_flag}, got {actual}"

    def test_weekend_mismatch_rate(self, notebook_variables: dict) -> None:
        """Test weekend mismatch rate."""
        actual = notebook_variables.get("weekend_mismatch_rate")
        assert actual is not None, "weekend_mismatch_rate not found"
        assert actual == weekend_mismatch_rate, f"weekend_mismatch_rate mismatch: expected {weekend_mismatch_rate}, got {actual}"

    def test_wide_range_cols(self, notebook_variables: dict) -> None:
        """Test wide range columns."""
        actual = notebook_variables.get("wide_range_cols")
        assert actual is not None, "wide_range_cols not found"
        assert set(actual) == set(wide_range_cols), f"wide_range_cols mismatch: expected {wide_range_cols}, got {actual}"

    def test_train_time_range(self, notebook_variables: dict) -> None:
        """Test training time range."""
        actual = notebook_variables.get("train_time_range")
        assert actual == train_time_range, f"train_time_range mismatch: expected {train_time_range}, got {actual}"

    def test_eval_time_range(self, notebook_variables: dict) -> None:
        """Test evaluation time range."""
        actual = notebook_variables.get("eval_time_range")
        assert actual == eval_time_range, f"eval_time_range mismatch: expected {eval_time_range}, got {actual}"

    def test_unparseable_timestamp_count(self, notebook_variables: dict) -> None:
        """Test unparseable timestamp count."""
        actual = notebook_variables.get("unparseable_timestamp_count")
        assert actual == unparseable_timestamp_count, f"unparseable_timestamp_count mismatch: expected {unparseable_timestamp_count}, got {actual}"

    def test_split_sizes(self, notebook_variables: dict) -> None:
        """Test train/eval split sizes."""
        actual = notebook_variables.get("split_sizes")
        assert actual == split_sizes, f"split_sizes mismatch: expected {split_sizes}, got {actual}"

    def test_high_balance_user_common(self, notebook_variables: dict) -> None:
        """Test most common values for high balance users."""
        actual = notebook_variables.get("high_balance_user_common")
        assert actual == high_balance_user_common, f"high_balance_user_common mismatch: expected {high_balance_user_common}, got {actual}"

    def test_len_hb_df(self, notebook_variables: dict) -> None:
        """Test high balance dataframe length."""
        actual = notebook_variables.get("len_hb_df")
        assert actual == len_hb_df, f"len_hb_df mismatch: expected {len_hb_df}, got {actual}"

    def test_most_used(self, notebook_variables: dict) -> None:
        """Test most used values."""
        actual = notebook_variables.get("most_used")
        assert actual is not None, "most_used not found"
        
        # Test categorical values
        for key in ['Transaction_Type', 'Device_Type', 'Location', 'Merchant_Category', 
                    'Card_Type', 'Authentication_Method']:
            assert actual.get(key) == most_used[key], f"most_used.{key} mismatch: expected {most_used[key]}, got {actual.get(key)}"
        
        # Test numeric values with tolerance
        for key in ['average_transaction_amount', 'average_account_balance']:
            assert abs(actual.get(key, 0) - most_used[key]) < 0.1, f"most_used.{key} mismatch: expected {most_used[key]}, got {actual.get(key)}"

    def test_len_elig_df(self, notebook_variables: dict) -> None:
        """Test eligible dataframe length."""
        actual = notebook_variables.get("len_elig_df")
        assert actual == len_elig_df, f"len_elig_df mismatch: expected {len_elig_df}, got {actual}"

    def test_most_common_hour(self, notebook_variables: dict) -> None:
        """Test most common hour."""
        actual = notebook_variables.get("most_common_hour")
        assert actual == most_common_hour, f"most_common_hour mismatch: expected {most_common_hour}, got {actual}"

    def test_threshold(self, notebook_variables: dict) -> None:
        """Test threshold value."""
        actual = notebook_variables.get("threshold")
        assert actual is not None, "threshold not found"
        assert actual == threshold, f"threshold mismatch: expected {threshold}, got {actual}"

# -----------------------------------------------------------------------------
# cleaned_data.csv checks (split into small tests)
# -----------------------------------------------------------------------------

def test_cleaned_no_missing(cleaned_df: pd.DataFrame) -> None:
    assert not cleaned_df.isnull().values.any(), "Missing values found in cleaned_data.csv"

@pytest.mark.parametrize("col", CATEGORICAL_COLS)
def test_cleaned_categoricals_normalized(cleaned_df: pd.DataFrame, col: str) -> None:
    s = cleaned_df[col].astype(str)
    ok = s.apply(lambda x: x == x.strip() and x == x.lower())
    assert ok.all(), f"Whitespace or uppercase entries found in column {col}"

def test_cleaned_timestamp_parseable(cleaned_df: pd.DataFrame) -> None:
    ts = pd.to_datetime(cleaned_df["Timestamp"], errors="coerce")
    bad = ts.isna().sum()
    assert bad == 0, f"Timestamp column has {bad} unparseable values"

def test_cleaned_transaction_id_unique(cleaned_df: pd.DataFrame) -> None:
    assert cleaned_df["Transaction_ID"].is_unique, "Duplicate Transaction_IDs found in cleaned_data.csv"

def test_cleaned_no_duplicate_rows(cleaned_df: pd.DataFrame) -> None:
    assert not cleaned_df.duplicated().any(), "Duplicate rows found in cleaned_data.csv"

def test_cleaned_shape(cleaned_df: pd.DataFrame) -> None:
    expected_shape = tuple(map(int, dataset_shape.split(" x ")))
    assert cleaned_df.shape == expected_shape, f"Dataframe shape mismatch: expected {expected_shape}, got {cleaned_df.shape}"

def test_cleaned_is_weekend_consistent(cleaned_df: pd.DataFrame) -> None:
    ts = pd.to_datetime(cleaned_df["Timestamp"], errors="coerce")
    expected = (ts.dt.dayofweek >= 5).astype(int)
    mism = (cleaned_df["Is_Weekend"] != expected).sum()
    assert mism == 0, f"Inconsistent Is_Weekend values found: {mism} mismatches"

@pytest.mark.parametrize("col", BINARY_COLS)
def test_cleaned_binary_cols(cleaned_df: pd.DataFrame, col: str) -> None:
    assert cleaned_df[col].isin([0, 1]).all(), f"Non-binary values found in column {col}"

def test_cleaned_risk_score_range(cleaned_df: pd.DataFrame) -> None:
    assert cleaned_df["Risk_Score"].between(0, 1, inclusive="both").all(), "Risk_Score values out of range [0, 1] found"


# -----------------------------------------------------------------------------
# ready_to_train_data.csv checks (split into small tests)
# -----------------------------------------------------------------------------

def test_train_no_missing(train_df: pd.DataFrame) -> None:
    assert not train_df.isnull().values.any(), "Missing values found in ready_to_train_data.csv"

@pytest.mark.parametrize("col", CATEGORICAL_COLS)
def test_train_categoricals_encoded(train_df: pd.DataFrame, col: str) -> None:
    assert pd.api.types.is_integer_dtype(train_df[col]), f"Column {col} is not categorically encoded"

def test_train_timestamp_parseable(train_df: pd.DataFrame) -> None:
    ts = pd.to_datetime(train_df["Timestamp"], errors="coerce")
    bad = ts.isna().sum()
    assert bad == 0, f"Timestamp column has {bad} unparseable values"

def test_train_transaction_id_unique(train_df: pd.DataFrame) -> None:
    assert train_df["Transaction_ID"].is_unique, "Duplicate Transaction_IDs found in ready_to_train_data.csv"

def test_train_no_duplicate_rows(train_df: pd.DataFrame) -> None:
    assert not train_df.duplicated().any(), "Duplicate rows found in ready_to_train_data.csv"

def test_train_is_weekend_consistent(train_df: pd.DataFrame) -> None:
    ts = pd.to_datetime(train_df["Timestamp"], errors="coerce")
    expected = (ts.dt.dayofweek >= 5).astype(int)
    mism = (train_df["Is_Weekend"] != expected).sum()
    assert mism == 0, f"Inconsistent Is_Weekend values found: {mism} mismatches"

@pytest.mark.parametrize("col", BINARY_COLS)
def test_train_binary_cols(train_df: pd.DataFrame, col: str) -> None:
    assert train_df[col].isin([0, 1]).all(), f"Non-binary values found in column {col}"

def test_train_risk_score_range(train_df: pd.DataFrame) -> None:
    assert train_df["Risk_Score"].between(0, 1, inclusive="both").all(), "Risk_Score values out of range [0, 1] found"

def test_train_transaction_cols_log1p_like(train_df: pd.DataFrame) -> None:
    transaction_cols = [c for c in wide_range_cols if "Transaction" in c]
    for col in transaction_cols:
        assert col in train_df.columns, f"Column {col} not found in dataframe"
        assert (train_df[col] >= 0).all(), f"Column {col} does not appear to be log1p transformed (negative values found)"
        assert train_df[col].max() < 20, f"Column {col} has unexpectedly large values for log1p transform"

def test_train_non_transaction_cols_standard_scaled(train_df: pd.DataFrame) -> None:
    non_transaction_cols = [c for c in wide_range_cols if "Transaction" not in c]
    for col in non_transaction_cols:
        assert col in train_df.columns, f"Column {col} not found in dataframe"
        mean_val = train_df[col].mean()
        std_val = train_df[col].std()
        assert abs(mean_val) < 0.1, f"Column {col} mean ({mean_val:.4f}) is not close to 0 (not standard scaled)"
        assert abs(std_val - 1.0) < 0.1, f"Column {col} std ({std_val:.4f}) is not close to 1 (not standard scaled)"

def test_train_time_features_exist_and_valid(train_df: pd.DataFrame) -> None:
    assert "hour" in train_df.columns, "Column 'hour' not found in dataframe"
    assert "dayofweek" in train_df.columns, "Column 'dayofweek' not found in dataframe"
    assert "is_night" in train_df.columns, "Column 'is_night' not found in dataframe"

    assert train_df["hour"].between(0, 23).all(), "Hour column has values outside range [0, 23]"
    assert train_df["dayofweek"].between(0, 6).all(), "Dayofweek column has values outside range [0, 6]"
    assert train_df["is_night"].isin([0, 1]).all(), "is_night column has non-binary values"

def test_train_is_night_matches_timestamp(train_df: pd.DataFrame) -> None:
    ts = pd.to_datetime(train_df["Timestamp"], errors="coerce")
    expected_is_night = ts.dt.hour.between(0, 5, inclusive="both").astype(int)
    assert (train_df["is_night"] == expected_is_night).all(), "is_night column doesn't match expected calculation"

def test_train_transaction_balance_ratio_exists(train_df: pd.DataFrame) -> None:
    assert "transaction_balance_ratio" in train_df.columns, "Column 'transaction_balance_ratio' not found in dataframe"
    assert train_df["transaction_balance_ratio"].notna().all(), "transaction_balance_ratio has missing values"
    assert (train_df["transaction_balance_ratio"] >= 0).all(), "transaction_balance_ratio has negative values"


def test_feature_manifest_json() -> None:
    """Test feature_manifest.json contains required information."""
    with open(FEATURE_JSON, 'r') as f:
        manifest = json.load(f)
    
    # Check required keys exist
    assert 'feature_names' in manifest, "feature_names not found in feature_manifest.json"
    assert 'dropped_columns' in manifest, "dropped_columns not found in feature_manifest.json"
    assert 'label_encoding' in manifest, "label_encoding not found in feature_manifest.json"
    assert 'numeric_transforms' in manifest, "numeric_transforms not found in feature_manifest.json"
    assert 'decision_threshold' in manifest, "decision_threshold not found in feature_manifest.json"
    
    # Verify decision threshold
    assert manifest['decision_threshold'] == threshold, f"decision_threshold mismatch: expected {threshold}, got {manifest['decision_threshold']}"
    
    # Verify dropped columns include Transaction_ID, User_ID, and Timestamp
    expected_dropped = ['Transaction_ID', 'User_ID', 'Timestamp']
    for col in expected_dropped:
        assert col in manifest['dropped_columns'], f"Column {col} should be in dropped_columns but not found"
    
    # Verify categorical columns are label-encoded
    categorical_cols = ['Transaction_Type', 'Device_Type', 'Location', 'Merchant_Category', 'Card_Type', 'Authentication_Method']
    for col in categorical_cols:
        assert col in manifest['label_encoding']['mappings'], f"Column {col} should be in label_encoding but not found"
    
    # Verify numeric transforms are documented
    assert 'log1p' in manifest['numeric_transforms'] or 'log' in str(manifest['numeric_transforms']).lower(), "log1p/log transform not documented in numeric_transforms"
    assert 'standard' in str(manifest['numeric_transforms']).lower() or 'scale' in str(manifest['numeric_transforms']).lower(), "standard scaling not documented in numeric_transforms"


def test_eval_report_json() -> None:
    """Test eval_report.json contains required metrics."""
    with open(EVAL_JSON, 'r') as f:
        report = json.load(f)
    
    # Check required metrics exist
    required_metrics = ['roc_auc', 'average_precision', 'precision', 'recall', 'f1']
    for metric in required_metrics:
        assert metric in report, f"{metric} not found in eval_report.json"
        assert isinstance(report[metric], (int, float)), f"{metric} should be numeric"
        assert 0 <= report[metric] <= 1, f"{metric} should be between 0 and 1"
    
    # Check top-N metrics exist
    assert 'precision_at_topN' in report, "precision_at_topN not found in eval_report.json"
    assert 'recall_at_topN' in report, "recall_at_topN not found in eval_report.json"
    
    # Check calibration snapshot exists
    assert 'calibration_snapshot' in report, "calibration_snapshot not found in eval_report.json"
    calibration = report['calibration_snapshot']
    
    # Verify calibration bins
    expected_bins = ['0.0-0.1', '0.1-0.2', '0.2-0.3', '0.3-0.4', '0.4-0.5', 
                     '0.5-0.6', '0.6-0.7', '0.7-0.8', '0.8-0.9', '0.9-1.0']
    for bin_name in expected_bins:
        if bin_name in calibration:
            assert 'n' in calibration[bin_name], f"Bin {bin_name} missing 'n' count"
            assert 'fraud_rate' in calibration[bin_name], f"Bin {bin_name} missing 'fraud_rate'"
    
    # Check data health notes exist
    assert 'data_health_notes' in report, "Data health notes not found in eval_report.json"
    assert 'weekend_mismatch_rate' in report['data_health_notes'], "weekend_mismatch_rate not documented in eval_report.json"


def test_review_queue_csv() -> None:
    """Test review_queue.csv contains top 200 highest-risk transactions."""
    df_review = pd.read_csv(REVIEW_QUEUE_CSV)
    
    # Check it has exactly 200 rows (top N=200)
    assert len(df_review) == 200, f"review_queue.csv should have exactly 200 rows, got {len(df_review)}"
    
    # Check required columns exist
    required_cols = ['Transaction_ID', 'Timestamp', 'score', 'pred_label', 'Fraud_Label',
                     'Transaction_Amount', 'Merchant_Category', 'Location', 'Device_Type',
                     'Authentication_Method', 'reason_codes']
    for col in required_cols:
        assert col in df_review.columns, f"Column {col} not found in review_queue.csv"
    
    # Verify scores are sorted descending (highest risk first)
    assert df_review['score'].is_monotonic_decreasing or (df_review['score'].iloc[0] >= df_review['score'].iloc[-1]), "Scores in review_queue.csv should be sorted in descending order"
    
    # Check score is probability between 0 and 1
    assert df_review['score'].between(0, 1).all(), "Score column has values outside [0, 1] range"
    
    # Check pred_label is binary
    assert df_review['pred_label'].isin([0, 1]).all(), "pred_label column has non-binary values"
    
    # Check Fraud_Label is binary
    assert df_review['Fraud_Label'].isin([0, 1]).all(), "Fraud_Label column has non-binary values"
    
    # Check reason_codes is non-empty string
    assert df_review['reason_codes'].notna().all(), "reason_codes column has missing values"
    assert df_review['reason_codes'].str.len().gt(0).all(), "reason_codes column has empty strings"


def test_model_artifact() -> None:
    """Test fraud_model.joblib can be loaded and has correct properties."""
    assert MODEL_PATH.exists(), "fraud_model.joblib not found"
    
    # Load the model
    model = joblib.load(MODEL_PATH)
    
    # Check it's a LogisticRegression model
    from sklearn.linear_model import LogisticRegression
    assert isinstance(model, LogisticRegression), "Model should be LogisticRegression instance"
    
    # Check model parameters match requirements
    assert model.solver == 'liblinear', f"Model solver should be 'liblinear', got {model.solver}"
    assert model.max_iter == 1000, f"Model max_iter should be 1000, got {model.max_iter}"
    assert model.random_state == SEED, f"Model random_state should be {SEED}, got {model.random_state}"


def test_train_eval_split() -> None:
    """Test train/eval split is time-based and follows 80/20 rule."""
    df_train_csv = pd.read_csv(TRAIN_CSV)
    
    # Parse the split sizes
    train_size, eval_size = map(int, split_sizes.split(':'))
    assert train_size + eval_size == len(df_train_csv), f"Train + eval size should equal total rows, got {train_size + eval_size} vs {len(df_train_csv)}"
    
    # Check time ranges are valid ISO strings
    try:
        pd.to_datetime(train_time_range['start'])
        pd.to_datetime(train_time_range['end'])
        pd.to_datetime(eval_time_range['start'])
        pd.to_datetime(eval_time_range['end'])
    except Exception as e:
        assert False, f"Time ranges are not valid ISO datetime strings: {e}"
    
    # Verify eval comes after train
    train_end = pd.to_datetime(train_time_range['end'])
    eval_start = pd.to_datetime(eval_time_range['start'])
    assert eval_start >= train_end, "Eval time range should start after or at train end time (no leakage)"


def test_plots_exist_and_valid() -> None:
    """Test that all required plot files exist and are valid images."""
    plot_files = [
        (OBJECT_ROWS_PNG, "object_rows_bars.png"),
        (RISK_SCORE_PNG, "risk_score_plot.png"),
        (EDA_PNG, "eda_quicklook.png"),
    ]
    
    for plot_path, plot_name in plot_files:
        # Verify it's a valid PNG file (check magic number)
        with open(plot_path, 'rb') as f:
            header = f.read(8)
            assert header[:4] == b'\x89PNG', f"{plot_name} is not a valid PNG file"