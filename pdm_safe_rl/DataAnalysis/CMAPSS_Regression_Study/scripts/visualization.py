"""Create and save figures for the C-MAPSS regression study."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regression_models import ModelResult


def ensure_output_directory(output_dir: str | Path) -> Path:
    """Create the output directory if it does not already exist."""
    path = Path(output_dir)

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


def plot_actual_vs_predicted(
    model_results: list[ModelResult],
    y_test: pd.Series | np.ndarray,
    output_dir: str | Path,
) -> None:
    """Create one actual-versus-predicted plot for each model."""
    output_path = ensure_output_directory(output_dir)

    actual = np.asarray(y_test).ravel()

    for result in model_results:
        predicted = np.asarray(result.predictions).ravel()

        plt.figure(figsize=(7, 6))

        plt.scatter(
            actual,
            predicted,
            alpha=0.4,
        )

        lower = min(actual.min(), predicted.min())
        upper = max(actual.max(), predicted.max())

        plt.plot(
            [lower, upper],
            [lower, upper],
            linestyle="--",
        )

        plt.xlabel("Actual RUL")
        plt.ylabel("Predicted RUL")
        plt.title(f"Actual vs Predicted RUL: {result.name}")
        plt.tight_layout()

        file_name = (
            result.name.lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        plt.savefig(
            output_path / f"{file_name}_actual_vs_predicted.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()


def plot_residuals(
    model_results: list[ModelResult],
    y_test: pd.Series | np.ndarray,
    output_dir: str | Path,
) -> None:
    """Create one residual plot for each model."""
    output_path = ensure_output_directory(output_dir)

    actual = np.asarray(y_test).ravel()

    for result in model_results:
        predicted = np.asarray(result.predictions).ravel()
        residuals = actual - predicted

        plt.figure(figsize=(7, 6))

        plt.scatter(
            predicted,
            residuals,
            alpha=0.4,
        )

        plt.axhline(
            y=0,
            linestyle="--",
        )

        plt.xlabel("Predicted RUL")
        plt.ylabel("Residual")
        plt.title(f"Residual Plot: {result.name}")
        plt.tight_layout()

        file_name = (
            result.name.lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        plt.savefig(
            output_path / f"{file_name}_residuals.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()


def plot_metric_comparison(
    results: pd.DataFrame,
    metric: str,
    output_dir: str | Path,
) -> None:
    """Create a bar chart for one model-comparison metric."""
    output_path = ensure_output_directory(output_dir)

    if metric not in results.columns:
        raise ValueError(
            f"Metric '{metric}' was not found in the results table."
        )

    plt.figure(figsize=(8, 5))

    plt.bar(
        results["Model"],
        results[metric],
    )

    plt.xlabel("Model")
    plt.ylabel(metric.replace("_", " "))
    plt.title(f"Model Comparison: {metric.replace('_', ' ')}")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        output_path / f"{metric.lower()}_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def create_all_figures(
    model_results: list[ModelResult],
    y_test: pd.Series | np.ndarray,
    results: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Generate all figures used in the report."""
    plot_actual_vs_predicted(
        model_results,
        y_test,
        output_dir,
    )

    plot_residuals(
        model_results,
        y_test,
        output_dir,
    )

    metrics = [
        "RMSE",
        "MAE",
        "R2",
        "Training_Time_Seconds",
        "Prediction_Time_Seconds",
    ]

    for metric in metrics:
        plot_metric_comparison(
            results,
            metric,
            output_dir,
        )

    print(
        "\nFigures saved to:\n"
        f"{Path(output_dir).resolve()}"
    )