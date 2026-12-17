"""Business feature engineering for the Telco churn dataset.

Every engineered feature is computed *row by row* from other input columns. Nothing is
learned from data and the target is never used, so the transformer is stateless and
cannot leak information across splits or cross-validation folds.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data import coerce_types

NUMERIC_COLUMNS = ("tenure", "MonthlyCharges", "TotalCharges")
DEFAULT_DROP_COLUMNS = ("customerID", "Churn")
ADDON_SERVICES = ("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies")
PROTECTION_SERVICES = ("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport")
STREAMING_SERVICES = ("StreamingTV", "StreamingMovies")
CONTRACT_MONTHS = {"Month-to-month": 1, "One year": 12, "Two year": 24}

REQUIRED_COLUMNS = (
    "tenure", "MonthlyCharges", "TotalCharges", "PhoneService", "MultipleLines", "InternetService",
    *ADDON_SERVICES, "Contract", "PaymentMethod", "Partner", "Dependents",
)

#: Documentation of every engineered feature (used by the README and reports).
FEATURE_DOCS: dict[str, str] = {
    "tenure_group": "Tenure bucket (0-12m, 13-24m, 25-48m, 49m+). Churn risk is highest in the first year.",
    "avg_monthly_spend": "TotalCharges / tenure (MonthlyCharges when tenure is 0): historical average monthly bill.",
    "monthly_vs_avg_ratio": "MonthlyCharges / avg_monthly_spend: >1 means the current bill is above the customer's history.",
    "charge_per_tenure_month": "MonthlyCharges / (tenure + 1): how expensive the plan is relative to loyalty.",
    "service_count": "Number of subscribed services (phone, multiple lines, internet, six add-ons); 0-9.",
    "protection_service_count": "Count of OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport subscriptions; 0-4.",
    "streaming_service_count": "Count of StreamingTV and StreamingMovies subscriptions; 0-2.",
    "charges_per_service": "MonthlyCharges / max(service_count, 1): price paid per subscribed service.",
    "is_month_to_month": "1 if the contract is month-to-month (no commitment).",
    "contract_length_months": "Ordinal contract length: 1, 12 or 24 months.",
    "is_auto_payment": "1 if the payment method is automatic (bank transfer or credit card).",
    "is_electronic_check": "1 if the customer pays by electronic check.",
    "fiber_no_support": "1 for fiber-optic customers with neither TechSupport nor OnlineSecurity.",
    "has_family": "1 if the customer has a partner or dependents.",
}


def _is_yes(series: pd.Series) -> pd.Series:
    return series.astype("object").eq("Yes").astype(int)


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Clean raw Telco columns and optionally append engineered business features.

    The transformer is the *first* step of every model pipeline, so prediction on raw
    customer rows applies exactly the same logic as training.

    Args:
        add_features: Append the engineered features documented in ``FEATURE_DOCS``.
        drop_columns: Identifier/target columns removed if present.
    """

    def __init__(self, add_features: bool = True, drop_columns: Iterable[str] = DEFAULT_DROP_COLUMNS):
        self.add_features = add_features
        self.drop_columns = drop_columns

    def fit(self, X: pd.DataFrame, y=None) -> "ChurnFeatureEngineer":
        self._check_frame(X)
        self.input_columns_ = [c for c in X.columns if c not in set(self.drop_columns)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_frame(X)
        frame = X.drop(columns=[c for c in self.drop_columns if c in X.columns])
        frame = coerce_types(frame, NUMERIC_COLUMNS)
        if not self.add_features:
            return frame
        return self._add_features(frame)

    # -- helpers ------------------------------------------------------------------------
    def _check_frame(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ChurnFeatureEngineer expects a pandas DataFrame.")
        if self.add_features:
            missing = [c for c in REQUIRED_COLUMNS if c not in X.columns]
            if missing:
                raise ValueError(f"Missing columns required for feature engineering: {missing}")

    @staticmethod
    def _add_features(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        tenure = out["tenure"].astype(float)
        monthly = out["MonthlyCharges"].astype(float)
        total = out["TotalCharges"].astype(float)

        group = pd.cut(tenure, bins=[-np.inf, 12, 24, 48, np.inf], labels=["0-12m", "13-24m", "25-48m", "49m+"])
        out["tenure_group"] = group.astype("object")

        avg_spend = np.where(tenure > 0, total / tenure.where(tenure > 0, 1.0), monthly)
        avg_spend = pd.Series(avg_spend, index=out.index).astype(float)
        out["avg_monthly_spend"] = avg_spend
        ratio = monthly / avg_spend.where(avg_spend > 0)
        out["monthly_vs_avg_ratio"] = ratio.replace([np.inf, -np.inf], np.nan)
        out["charge_per_tenure_month"] = monthly / (tenure + 1.0)

        internet = out["InternetService"].astype("object").isin(["DSL", "Fiber optic"]).astype(int)
        addons = sum(_is_yes(out[c]) for c in ADDON_SERVICES)
        service_count = _is_yes(out["PhoneService"]) + _is_yes(out["MultipleLines"]) + internet + addons
        out["service_count"] = service_count
        out["protection_service_count"] = sum(_is_yes(out[c]) for c in PROTECTION_SERVICES)
        out["streaming_service_count"] = sum(_is_yes(out[c]) for c in STREAMING_SERVICES)
        out["charges_per_service"] = monthly / service_count.clip(lower=1)

        contract = out["Contract"].astype("object")
        out["is_month_to_month"] = contract.eq("Month-to-month").astype(int)
        out["contract_length_months"] = contract.map(CONTRACT_MONTHS).astype(float)
        payment = out["PaymentMethod"].astype("object")
        out["is_auto_payment"] = payment.map(lambda v: int("automatic" in v.lower()) if isinstance(v, str) else 0)
        out["is_electronic_check"] = payment.eq("Electronic check").astype(int)
        out["fiber_no_support"] = (
            out["InternetService"].astype("object").eq("Fiber optic")
            & ~out["TechSupport"].astype("object").eq("Yes")
            & ~out["OnlineSecurity"].astype("object").eq("Yes")
        ).astype(int)
        out["has_family"] = (
            out["Partner"].astype("object").eq("Yes") | out["Dependents"].astype("object").eq("Yes")
        ).astype(int)
        return out

    def get_engineered_feature_names(self) -> list[str]:
        """Names of the features this transformer adds."""
        return list(FEATURE_DOCS) if self.add_features else []
