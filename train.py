from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "cpi_index",
    "yoy_inflation",
    "central_bank_rate",
    "treasury_yield_10yr",
    "gdp_growth",
]
TARGET = "target_market_return"

BASE_DIR = Path(__file__).resolve().parent
CSV_CANDIDATES = [
    BASE_DIR / "data" / "macro_finance_data_5k.csv",
    BASE_DIR / "macro_finance_data_5k.csv",
    BASE_DIR / "macro_finance_data_5k - Copy.csv",
]


def resolve_csv_path() -> Path:
    for candidate in CSV_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find CSV file. Checked: " + ", ".join(str(p) for p in CSV_CANDIDATES)
    )


def main():
    csv_path = resolve_csv_path()
    print(f"Using dataset: {csv_path}")

    df = pd.read_csv(csv_path)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Milestone 1: OLS (The Trap)
    ols = LinearRegression().fit(X_train_s, y_train)
    print("\n--- OLS (LinearRegression) Coefficients ---")
    for feat, coef in zip(FEATURES, ols.coef_):
        print(f"  {feat:20s}: {coef:+.4f}")

    # Milestone 1: Ridge alpha=10.0 (The Fix)
    ridge_10 = Ridge(alpha=10.0).fit(X_train_s, y_train)
    pred_10 = ridge_10.predict(X_test_s)
    print("\n--- Ridge (alpha=10.0) Coefficients ---")
    for feat, coef in zip(FEATURES, ridge_10.coef_):
        print(f"  {feat:20s}: {coef:+.4f}")
    print(
        f"Ridge(10.0) -> R2: {r2_score(y_test, pred_10):.4f}, "
        f"RMSE: {np.sqrt(mean_squared_error(y_test, pred_10)):.4f}"
    )

       
    alphas = np.logspace(-3, 4, 50)
    ridge_cv = RidgeCV(alphas=alphas, cv=5).fit(X_train_s, y_train)
    pred_cv = ridge_cv.predict(X_test_s)
    print(f"\n--- RidgeCV Optimal Alpha: {ridge_cv.alpha_:.4f} ---")
    for feat, coef in zip(FEATURES, ridge_cv.coef_):
        print(f"  {feat:20s}: {coef:+.4f}")
    print(
        f"RidgeCV -> R2: {r2_score(y_test, pred_cv):.4f}, "
        f"RMSE: {np.sqrt(mean_squared_error(y_test, pred_cv)):.4f}"
    )

    artifacts_dir = BASE_DIR / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    
    joblib.dump(ridge_cv, artifacts_dir / "ridge_model.joblib")
    joblib.dump(scaler, artifacts_dir / "scaler.joblib")
    print(f"\nSaved artifacts to {artifacts_dir}")


if __name__ == "__main__":
    main()