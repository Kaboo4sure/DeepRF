"""Regression models for NASA C-MAPSS RUL prediction."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline


@dataclass
class ModelResult:
    """Store fitted model results and tuning information."""

    name: str
    model: object
    predictions: np.ndarray
    training_time: float
    prediction_time: float
    best_components: int | None = None
    best_alpha: float | None = None
    best_l1_ratio: float | None = None


# ---------------------------------------------------------
# Multiple Linear Regression
# ---------------------------------------------------------

def train_linear_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> ModelResult:
    """Train Multiple Linear Regression."""

    model = LinearRegression()

    start = perf_counter()
    model.fit(X_train, y_train)
    training_time = perf_counter() - start

    start = perf_counter()
    predictions = model.predict(X_test)
    prediction_time = perf_counter() - start

    return ModelResult(
        name="Linear Regression",
        model=model,
        predictions=predictions,
        training_time=training_time,
        prediction_time=prediction_time,
    )


# ---------------------------------------------------------
# Elastic Net
# ---------------------------------------------------------

def train_elastic_net(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> ModelResult:
    """Train Elastic Net with cross-validation."""

    model = ElasticNetCV(
        l1_ratio=np.linspace(0.1, 1.0, 10),
        alphas=np.logspace(-4, 2, 100),
        cv=5,
        random_state=100,
        max_iter=20000,
        n_jobs=-1,
    )

    start = perf_counter()
    model.fit(X_train, y_train)
    training_time = perf_counter() - start

    start = perf_counter()
    predictions = model.predict(X_test)
    prediction_time = perf_counter() - start

    return ModelResult(
        name="Elastic Net",
        model=model,
        predictions=predictions,
        training_time=training_time,
        prediction_time=prediction_time,
        best_alpha=float(model.alpha_),
        best_l1_ratio=float(model.l1_ratio_),
    )


# ---------------------------------------------------------
# Principal Component Regression
# ---------------------------------------------------------

def train_pcr(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> ModelResult:
    """Train PCR and select the component count by cross-validation."""

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=100,
    )

    best_rmse = float("inf")
    best_components = 1

    start = perf_counter()

    for n_components in range(1, X_train.shape[1] + 1):

        candidate_model = Pipeline(
            steps=[
                ("pca", PCA(n_components=n_components)),
                ("regression", LinearRegression()),
            ]
        )

        scores = cross_val_score(
            candidate_model,
            X_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
        )

        cv_rmse = -scores.mean()

        if cv_rmse < best_rmse:
            best_rmse = cv_rmse
            best_components = n_components

    final_model = Pipeline(
        steps=[
            ("pca", PCA(n_components=best_components)),
            ("regression", LinearRegression()),
        ]
    )

    final_model.fit(X_train, y_train)

    training_time = perf_counter() - start

    start = perf_counter()
    predictions = final_model.predict(X_test)
    prediction_time = perf_counter() - start

    return ModelResult(
        name="PCR",
        model=final_model,
        predictions=predictions,
        training_time=training_time,
        prediction_time=prediction_time,
        best_components=best_components,
    )


# ---------------------------------------------------------
# Partial Least Squares Regression
# ---------------------------------------------------------

def train_pls(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> ModelResult:
    """Train PLS and select the component count by cross-validation."""

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=100,
    )

    best_rmse = float("inf")
    best_components = 1

    start = perf_counter()

    for n_components in range(1, X_train.shape[1] + 1):

        candidate_model = PLSRegression(
            n_components=n_components,
            scale=False,
        )

        scores = cross_val_score(
            candidate_model,
            X_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
        )

        cv_rmse = -scores.mean()

        if cv_rmse < best_rmse:
            best_rmse = cv_rmse
            best_components = n_components

    final_model = PLSRegression(
        n_components=best_components,
        scale=False,
    )

    final_model.fit(X_train, y_train)

    training_time = perf_counter() - start

    start = perf_counter()
    predictions = final_model.predict(X_test).ravel()
    prediction_time = perf_counter() - start

    return ModelResult(
        name="PLS",
        model=final_model,
        predictions=predictions,
        training_time=training_time,
        prediction_time=prediction_time,
        best_components=best_components,
    )


# ---------------------------------------------------------
# Train all models
# ---------------------------------------------------------

def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> list[ModelResult]:
    """Train all regression models."""

    return [
        train_linear_regression(
            X_train,
            y_train,
            X_test,
        ),
        train_elastic_net(
            X_train,
            y_train,
            X_test,
        ),
        train_pcr(
            X_train,
            y_train,
            X_test,
        ),
        train_pls(
            X_train,
            y_train,
            X_test,
        ),
    ]