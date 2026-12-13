"""Run the C-MAPSS regression comparison study."""

from pathlib import Path

from data_loader import load_training_data
from evaluation import evaluate_models, save_results
from preprocessing import preprocess_data
from regression_models import train_all_models
from visualization import create_all_figures


PROJECT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_TABLE = (
    PROJECT_DIR
    / "outputs"
    / "tables"
    / "model_comparison.csv"
)

OUTPUT_FIGURES = (
    PROJECT_DIR
    / "outputs"
    / "figures"
)


def main() -> None:
    """Run the complete regression-analysis workflow."""
    data = load_training_data("FD001")

    prepared = preprocess_data(
        data,
        test_size=0.25,
        random_state=100,
    )

    model_results = train_all_models(
        prepared.X_train,
        prepared.y_train,
        prepared.X_test,
    )

    results = evaluate_models(
        model_results,
        prepared.y_test,
    )

    print("\nModel comparison")
    print("----------------")
    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    save_results(
        results,
        OUTPUT_TABLE,
    )

    create_all_figures(
    model_results,
    prepared.y_test,
    results,
    OUTPUT_FIGURES,
)


if __name__ == "__main__":
    main()