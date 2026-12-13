"""Preprocess C-MAPSS data for regression modeling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class PreprocessedData:
    """Container for prepared training and testing data."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_units: np.ndarray
    test_units: np.ndarray
    scaler: StandardScaler
    removed_features: list[str]


def find_low_variance_features(
    data: pd.DataFrame,
    threshold: float = 1e-10,
) -> list[str]:
    """Return predictor columns with variance below the threshold."""
    excluded_columns = {"unit", "RUL"}

    candidate_columns = [
        column
        for column in data.columns
        if column not in excluded_columns
    ]

    variances = data[candidate_columns].var()

    return variances[
        variances <= threshold
    ].index.tolist()


def split_by_engine(
    data: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Split the data so that complete engines remain together."""
    units = data["unit"].unique()

    train_units, test_units = train_test_split(
        units,
        test_size=test_size,
        random_state=random_state,
    )

    train_data = data[
        data["unit"].isin(train_units)
    ].copy()

    test_data = data[
        data["unit"].isin(test_units)
    ].copy()

    return train_data, test_data, train_units, test_units


def preprocess_data(
    data: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 100,
    variance_threshold: float = 1e-10,
) -> PreprocessedData:
    """
    Remove low-variance predictors, split by engine, and scale features.
    """
    required_columns = {"unit", "RUL"}

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {sorted(missing_columns)}"
        )

    removed_features = find_low_variance_features(
        data,
        threshold=variance_threshold,
    )

    cleaned_data = data.drop(
        columns=removed_features
    ).copy()

    train_data, test_data, train_units, test_units = split_by_engine(
        cleaned_data,
        test_size=test_size,
        random_state=random_state,
    )

    feature_columns = [
        column
        for column in cleaned_data.columns
        if column not in {"unit", "RUL"}
    ]

    X_train = train_data[feature_columns].copy()
    X_test = test_data[feature_columns].copy()

    y_train = train_data["RUL"].copy()
    y_test = test_data["RUL"].copy()

    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_columns,
        index=X_train.index,
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_columns,
        index=X_test.index,
    )

    print("\nPreprocessing summary")
    print("---------------------")
    print(f"Removed features: {removed_features}")
    print(f"Training engines: {len(train_units)}")
    print(f"Testing engines: {len(test_units)}")
    print(f"Training rows: {len(X_train_scaled):,}")
    print(f"Testing rows: {len(X_test_scaled):,}")
    print(f"Predictors retained: {X_train_scaled.shape[1]}")

    return PreprocessedData(
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        train_units=train_units,
        test_units=test_units,
        scaler=scaler,
        removed_features=removed_features,
    )

