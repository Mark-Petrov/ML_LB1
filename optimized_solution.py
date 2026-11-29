from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.special import ndtr
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer


SPLINE_COLS = [
    "log_minc", "CreditScore", "log_tdti", "log_nw", "InterestRate",
    "DebtToIncomeRatio", "LengthOfCreditHistory", "CreditCardUtilizationRate",
    "log_ann", "BaseInterestRate", "PaymentHistory", "UtilityBillsPaymentHistory",
]
TOP_COLS = [
    "log_minc", "CreditScore", "log_tdti", "log_nw", "InterestRate",
    "DebtToIncomeRatio",
]
LINEAR_COLS = [
    "BankruptcyHistory", "PreviousLoanDefaults", "Experience", "PaymentHistory",
    "abs_age", "Age", "LoanDuration", "NumberOfCreditInquiries", "JobTenure",
    "UtilityBillsPaymentHistory", "NumberOfDependents", "log_assets", "log_loan",
    "log_liab", "log_pmt", "log_debt", "log_sav", "log_chk",
    "NumberOfOpenCreditLines", "month", "summer", "cs_b", "dti_b", "tdti_b",
    "util_b", "hist_b", "inc_b", "minc_b", "nw_b",
]
CAT_COLS = [
    "MaritalStatus", "HomeOwnershipStatus", "LoanPurpose", "EmploymentStatus",
    "EducationLevel",
]


def clean_training_data(train_raw: pd.DataFrame) -> pd.DataFrame:
    if "RiskScore" not in train_raw.columns:
        raise ValueError("train.csv must contain the RiskScore target column")
    clean = train_raw.dropna().drop_duplicates().copy()
    clean = clean[(clean["RiskScore"] > 0) & (clean["RiskScore"] < 150)]
    return clean.reset_index(drop=True)


def enrich(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["ApplicationDate"] = pd.to_datetime(f["ApplicationDate"], errors="coerce")
    if f["ApplicationDate"].isna().any():
        raise ValueError("ApplicationDate contains invalid or missing dates")

    log_specs = [
        ("log_minc", "MonthlyIncome"),
        ("log_nw", "NetWorth"),
        ("log_ann", "AnnualIncome"),
        ("log_tdti", "TotalDebtToIncomeRatio"),
        ("log_assets", "TotalAssets"),
        ("log_loan", "LoanAmount"),
        ("log_liab", "TotalLiabilities"),
        ("log_pmt", "MonthlyLoanPayment"),
        ("log_debt", "MonthlyDebtPayments"),
        ("log_sav", "SavingsAccountBalance"),
        ("log_chk", "CheckingAccountBalance"),
    ]
    for new_col, source_col in log_specs:
        f[new_col] = np.log1p(np.clip(f[source_col].to_numpy(dtype=float), 0, None))

    f["abs_age"] = np.abs(f["Age"].to_numpy(dtype=float) - 40)
    f["month"] = f["ApplicationDate"].dt.month.astype(float)
    f["summer"] = f["month"].between(3, 8).astype(float)

    bucket_specs = [
        ("cs_b", "CreditScore", [750, 700, 650, 600]),
        ("dti_b", "DebtToIncomeRatio", [0.2, 0.3, 0.4, 0.5]),
        ("tdti_b", "TotalDebtToIncomeRatio", [0.2, 0.4, 0.6, 1.0, 1.5]),
        ("util_b", "CreditCardUtilizationRate", [0.2, 0.4, 0.6, 0.8]),
        ("hist_b", "LengthOfCreditHistory", [10, 7, 5, 3]),
        ("inc_b", "AnnualIncome", [120000, 80000, 50000, 30000]),
        ("nw_b", "NetWorth", [500000, 250000, 100000, 50000]),
    ]
    for new_col, source_col, thresholds in bucket_specs:
        f[new_col] = np.select(
            [f[source_col].to_numpy(dtype=float) >= t for t in thresholds],
            list(range(1, len(thresholds) + 1)),
            default=len(thresholds) + 1,
        )
    f["minc_b"] = np.select(
        [
            f["MonthlyIncome"] >= 10000,
            f["MonthlyIncome"] >= 80000 / 12,
            f["MonthlyIncome"] >= 50000 / 12,
            f["MonthlyIncome"] >= 2500,
        ],
        [1, 2, 3, 4],
        default=5,
    )
    return f


def approval_proxy_features(frame: pd.DataFrame) -> np.ndarray:
    f = frame
    education = f["EducationLevel"].map(
        {"High School": 0.2, "Associate": 0.1, "Bachelor": 0.0,
         "Master": -0.1, "Doctorate": -0.2}
    ).fillna(0.0).to_numpy(dtype=float)
    month = f["ApplicationDate"].dt.month.to_numpy()

    score = (
        (f["CreditScore"].to_numpy(dtype=float) - 600) / 250
        + (100000 - f["AnnualIncome"].to_numpy(dtype=float)) / 100000
        + (f["TotalDebtToIncomeRatio"].to_numpy(dtype=float) - 0.4) * 2
        + (f["LoanAmount"].to_numpy(dtype=float) - 10000) / 90000
        + (f["InterestRate"].to_numpy(dtype=float) - 0.05) * 10
        + 0.5 * (f["BankruptcyHistory"].to_numpy(dtype=float) == 1)
        + 0.3 * (f["PreviousLoanDefaults"].to_numpy(dtype=float) == 1)
        + 0.2 * (f["EmploymentStatus"].to_numpy() == "Unemployed")
        - 0.1 * f["HomeOwnershipStatus"].isin(["Own", "Mortgage"]).to_numpy()
        - f["PaymentHistory"].to_numpy(dtype=float) / 120
        - f["LengthOfCreditHistory"].to_numpy(dtype=float) / 60
        - f["NetWorth"].to_numpy(dtype=float) / 500000
        + np.abs(f["Age"].to_numpy(dtype=float) - 40) / 100
        - f["Experience"].to_numpy(dtype=float) / 200
        + education
        - 0.1 * ((month >= 3) & (month <= 8))
    )
    probability = ndtr((1.0 - score) / 0.55)

    credit_risk = np.select(
        [f["CreditScore"] >= 750, f["CreditScore"] >= 700,
         f["CreditScore"] >= 650, f["CreditScore"] >= 600],
        [1, 2, 3, 4], default=5,
    )
    dti_risk = np.select(
        [f["DebtToIncomeRatio"] < 0.2, f["DebtToIncomeRatio"] < 0.3,
         f["DebtToIncomeRatio"] < 0.4, f["DebtToIncomeRatio"] < 0.5],
        [1, 2, 3, 4], default=5,
    )
    bankruptcy_risk = np.where(f["BankruptcyHistory"].to_numpy(dtype=float) == 1, 5, 1)
    previous_risk = np.where(
        f["PreviousLoanDefaults"].to_numpy(dtype=float) == 0,
        1,
        np.where(f["PreviousLoanDefaults"].to_numpy(dtype=float) == 1, 3, 5),
    )
    utilization_risk = np.select(
        [f["CreditCardUtilizationRate"] < 0.2,
         f["CreditCardUtilizationRate"] < 0.4,
         f["CreditCardUtilizationRate"] < 0.6,
         f["CreditCardUtilizationRate"] < 0.8],
        [1, 2, 3, 4], default=5,
    )
    history_risk = np.select(
        [f["LengthOfCreditHistory"] >= 10, f["LengthOfCreditHistory"] >= 7,
         f["LengthOfCreditHistory"] >= 5, f["LengthOfCreditHistory"] >= 3],
        [1, 2, 3, 4], default=5,
    )
    income_risk = np.select(
        [f["AnnualIncome"] >= 120000, f["AnnualIncome"] >= 80000,
         f["AnnualIncome"] >= 50000, f["AnnualIncome"] >= 30000],
        [1, 2, 3, 4], default=5,
    )
    employment = f["EmploymentStatus"].to_numpy()
    employment_risk = np.where(
        employment == "Employed", 1,
        np.where(employment == "Self-Employed", 2,
                 np.where(employment == "Part-time", 3, 4)),
    )
    net_worth_risk = np.select(
        [f["NetWorth"] >= 500000, f["NetWorth"] >= 250000,
         f["NetWorth"] >= 100000, f["NetWorth"] >= 50000],
        [1, 2, 3, 4], default=5,
    )


    payment_risk = np.full(len(f), 5.0)
    base_risk = (
        3 * credit_risk + 2 * dti_risk + 2 * payment_risk
        + 3 * bankruptcy_risk + 3 * previous_risk + utilization_risk
        + history_risk + income_risk + employment_risk + 2 * net_worth_risk
    )
    return np.column_stack(
        [score, probability, base_risk, base_risk * probability,
         previous_risk * probability]
    )


def make_design_pair(train_frame: pd.DataFrame, valid_frame: pd.DataFrame):
    parts_train: list[np.ndarray] = []
    parts_valid: list[np.ndarray] = []

    for col in SPLINE_COLS:
        spline = SplineTransformer(
            n_knots=4, degree=2, include_bias=False, knots="uniform"
        )
        parts_train.append(spline.fit_transform(train_frame[[col]]))
        parts_valid.append(spline.transform(valid_frame[[col]]))

    basis_train: list[np.ndarray] = []
    basis_valid: list[np.ndarray] = []
    for col in TOP_COLS:
        spline = SplineTransformer(
            n_knots=4, degree=2, include_bias=False, knots="uniform"
        )
        a = spline.fit_transform(train_frame[[col]])
        b = spline.transform(valid_frame[[col]])
        basis_train.append(a[:, : min(3, a.shape[1])])
        basis_valid.append(b[:, : min(3, b.shape[1])])

    interactions_train: list[np.ndarray] = []
    interactions_valid: list[np.ndarray] = []
    for i in range(len(basis_train)):
        for j in range(i + 1, len(basis_train)):
            interactions_train.append(
                np.einsum("ni,nj->nij", basis_train[i], basis_train[j]).reshape(
                    len(train_frame), -1
                )
            )
            interactions_valid.append(
                np.einsum("ni,nj->nij", basis_valid[i], basis_valid[j]).reshape(
                    len(valid_frame), -1
                )
            )
    parts_train.append(np.hstack(interactions_train))
    parts_valid.append(np.hstack(interactions_valid))

    parts_train.append(train_frame[LINEAR_COLS].to_numpy(dtype=float))
    parts_valid.append(valid_frame[LINEAR_COLS].to_numpy(dtype=float))

    try:
        encoder = OneHotEncoder(
            drop="first", sparse_output=False, handle_unknown="ignore"
        )
    except TypeError:
        encoder = OneHotEncoder(
            drop="first", sparse=False, handle_unknown="ignore"
        )
    parts_train.append(encoder.fit_transform(train_frame[CAT_COLS]))
    parts_valid.append(encoder.transform(valid_frame[CAT_COLS]))

    x_train = np.nan_to_num(
        np.hstack(parts_train), nan=0.0, posinf=0.0, neginf=0.0
    )
    x_valid = np.nan_to_num(
        np.hstack(parts_valid), nan=0.0, posinf=0.0, neginf=0.0
    )
    return x_train, x_valid


def fit_predict_pair(x_train: np.ndarray, y_train: np.ndarray,
                     x_valid: np.ndarray, train_features: np.ndarray,
                     valid_features: np.ndarray) -> np.ndarray:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    keep = std > 1e-8
    z_train = (x_train[:, keep] - mean[keep]) / std[keep]
    z_valid = (x_valid[:, keep] - mean[keep]) / std[keep]

    _, r_matrix, pivots = qr(z_train, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r_matrix))
    if diagonal.size == 0 or diagonal.max() == 0:
        raise RuntimeError("Could not select any independent design columns")
    rank = int(np.sum(diagonal > 0.02 * diagonal.max()))
    selected = pivots[:rank]

    a_train = np.column_stack([np.ones(len(y_train)), z_train[:, selected]])
    a_valid = np.column_stack([np.ones(len(x_valid)), z_valid[:, selected]])
    base_coef = np.linalg.lstsq(a_train, y_train, rcond=None)[0]
    base_train_prediction = a_train @ base_coef
    base_valid_prediction = a_valid @ base_coef
    residual = y_train - base_train_prediction

    projection = np.linalg.lstsq(a_train, train_features, rcond=None)[0]
    extra_train = train_features - a_train @ projection
    extra_valid = valid_features - a_valid @ projection
    extra_coef = np.linalg.lstsq(extra_train, residual, rcond=None)[0]
    return base_valid_prediction + extra_valid @ extra_coef


def evaluate_cv(train_raw: pd.DataFrame, random_state: int = 0,
                n_splits: int = 5, verbose: bool = True):
    clean = clean_training_data(train_raw)
    prepared = enrich(clean)
    target = clean["RiskScore"].to_numpy(dtype=float)
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    predictions = np.zeros(len(prepared), dtype=float)

    for fold_no, (train_idx, valid_idx) in enumerate(folds.split(prepared), start=1):
        train_part = prepared.iloc[train_idx]
        valid_part = prepared.iloc[valid_idx]
        x_train, x_valid = make_design_pair(train_part, valid_part)
        f_train = approval_proxy_features(train_part)
        f_valid = approval_proxy_features(valid_part)
        predictions[valid_idx] = fit_predict_pair(
            x_train, target[train_idx], x_valid, f_train, f_valid
        )
        if verbose:
            fold_mse = mean_squared_error(target[valid_idx], predictions[valid_idx])
            print(f"Fold {fold_no}: MSE = {fold_mse:.4f}")

    mse = mean_squared_error(target, predictions)
    metrics = {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(target, predictions)),
        "R2": float(r2_score(target, predictions)),
        "n_rows": int(len(clean)),
    }
    if verbose:
        print("\n5-fold cross-validation:")
        for name, value in metrics.items():
            if name != "n_rows":
                print(f"{name}: {value:.6f}")
        print(f"Rows after cleaning: {metrics['n_rows']}")
    return metrics, predictions, clean


def train_full_and_predict(train_raw: pd.DataFrame, test_raw: pd.DataFrame):
    clean = clean_training_data(train_raw)
    train_frame = enrich(clean)
    test_frame = enrich(test_raw)
    target = clean["RiskScore"].to_numpy(dtype=float)

    x_train, x_test = make_design_pair(train_frame, test_frame)
    f_train = approval_proxy_features(train_frame)
    f_test = approval_proxy_features(test_frame)

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    keep = std > 1e-8
    z_train = (x_train[:, keep] - mean[keep]) / std[keep]
    z_test = (x_test[:, keep] - mean[keep]) / std[keep]

    _, r_matrix, pivots = qr(z_train, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r_matrix))
    if diagonal.size == 0 or diagonal.max() == 0:
        raise RuntimeError("Could not select any independent design columns")
    rank = int(np.sum(diagonal > 0.02 * diagonal.max()))
    selected = pivots[:rank]

    a_train = np.column_stack([np.ones(len(target)), z_train[:, selected]])
    a_test = np.column_stack([np.ones(len(test_raw)), z_test[:, selected]])
    base_coef = np.linalg.lstsq(a_train, target, rcond=None)[0]
    residual = target - a_train @ base_coef

    projection = np.linalg.lstsq(a_train, f_train, rcond=None)[0]
    extra_train = f_train - a_train @ projection
    extra_test = f_test - a_test @ projection
    extra_coef = np.linalg.lstsq(extra_train, residual, rcond=None)[0]
    predictions = a_test @ base_coef + extra_test @ extra_coef
    return predictions, clean, rank


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit the optimized RiskScore linear regression")
    parser.add_argument("train", nargs="?", default="train.csv", help="Path to train.csv")
    parser.add_argument("test", nargs="?", default="test.csv", help="Path to test.csv")
    parser.add_argument("output", nargs="?", default="submission_optimized.csv",
                        help="Where to save the ID,RiskScore predictions")
    args = parser.parse_args(argv)

    train_path = Path(args.train)
    test_path = Path(args.test)
    output_path = Path(args.output)
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Could not find {train_path} or {test_path}. "
            "Place both CSV files next to the script or pass their paths."
        )

    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)
    metrics, _, clean = evaluate_cv(train_raw, random_state=0, n_splits=5)
    predictions, _, rank = train_full_and_predict(train_raw, test_raw)

    if "ID" not in test_raw.columns:
        raise ValueError("test.csv must contain the ID column")
    submission = pd.DataFrame({
        "ID": test_raw["ID"].to_numpy(),
        "RiskScore": predictions,
    })
    submission.to_csv(output_path, index=False)
    print(f"\nTraining rows used: {len(clean)}")
    print(f"Selected base-design rank on full train: {rank}")
    print(f"Predictions written to: {output_path.resolve()}")
    print(f"Submission shape: {submission.shape}")


if __name__ == "__main__":
    main()
