"""Evaluate regression models for C-MAPSS RUL prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from regression_models import ModelResult


def evaluate_model(
    model_result: ModelResult,
    y_test: pd.Series | np.ndarray,
) -> dict:
    """Calculate performance metrics for one model."""

    actual = np.asarray(y_test).ravel()
    predicted = np.asarray(model_result.predictions).ravel()

    if len(actual) != len(predicted):
        raise ValueError(
            f"{model_result.name}: "
            f"{len(predicted)} predictions for {len(actual)} actual values."
        )

    if not np.isfinite(predicted).all():
        raise ValueError(
            f"Non-finite predictions detected for {model_result.name}."
        )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted,
        )
    )

    mae = mean_absolute_error(
        actual,
        predicted,
    )

    r2 = r2_score(
        actual,
        predicted,
    )

    return {
        "Model": model_result.name,
        "Components": model_result.best_components,
        "Alpha": model_result.best_alpha,
        "L1_Ratio": model_result.best_l1_ratio,
        "RMSE": float(rmse),
        "MAE": float(mae),
        "R2": float(r2),
        "Training_Time_Seconds": model_result.training_time,
        "Prediction_Time_Seconds": model_result.prediction_time,
    }


def evaluate_models(
    model_results: list[ModelResult],
    y_test: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Evaluate all models and return a comparison table."""

    results = [
        evaluate_model(
            model_result,
            y_test,
        )
        for model_result in model_results
    ]

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="RMSE"
    ).reset_index(drop=True)

    return results_df


def save_results(
    results: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Save the comparison table to CSV."""

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        path,
        index=False,
    )

    print(f"\nResults saved to:\n{path.resolve()}")