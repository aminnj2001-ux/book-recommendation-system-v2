from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from recommender import UserBasedCF, split_validation_by_user, tune_k  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MovieLens step 5 recommender.")
    parser.add_argument("--user-id", type=int, default=None, help="User ID for the example recommendations")
    parser.add_argument("--k-max", type=int, default=15, help="Largest neighbor count to test")
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "step2_movielens" / "data" / "processed"
    required_files = ["train.csv", "test.csv", "movies_clean.csv"]
    missing = [name for name in required_files if not (data_dir / name).exists()]
    if missing:
        raise SystemExit(
            "Processed MovieLens files were not found: " + ", ".join(missing)
            + "\nFirst run: python step2_movielens/scripts/prepare_movielens.py"
        )

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    movies = pd.read_csv(data_dir / "movies_clean.csv")
    if test.empty:
        raise SystemExit("The test set is empty. Check the MovieLens preparation step.")

    # Select k using a validation slice from the training data. The final test set
    # remains untouched until the selected k has been chosen.
    fit_train, validation = split_validation_by_user(train, validation_fraction=0.2)
    if validation.empty:
        raise SystemExit("There are not enough training ratings to create a validation set.")

    k_results = tune_k(fit_train, validation, range(1, args.k_max + 1))
    best_k = int(k_results.loc[k_results["rmse"].idxmin(), "k"])

    # Refit on all training ratings and evaluate once on the held-out test set.
    final_model = UserBasedCF.fit(train)
    test_metrics = final_model.evaluate(test, k=best_k)

    if args.user_id is None:
        user_id = int(train.groupby("userId").size().idxmax())
    else:
        user_id = args.user_id

    recommendations = final_model.recommend(
        user_id=user_id,
        movies=movies,
        n=10,
        k=best_k,
        min_ratings=5,
    )

    results_dir = PROJECT_ROOT / "step5_recommender" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    k_results.to_csv(results_dir / "k_tuning.csv", index=False)
    recommendations.to_csv(results_dir / f"recommendations_user_{user_id}.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(k_results["k"], k_results["rmse"], marker="o", label="Validation RMSE")
    plt.axvline(best_k, linestyle="--", label=f"Selected k = {best_k}")
    plt.xlabel("Number of neighbors (k)")
    plt.ylabel("RMSE")
    plt.title("Choosing k for user-based collaborative filtering")
    plt.xticks(k_results["k"])
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "k_tuning_rmse.png", dpi=150)
    plt.close()

    summary = {
        "algorithm": "User-based collaborative filtering with cosine similarity",
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "selected_k": best_k,
        "validation_best_rmse": float(k_results.loc[k_results["k"] == best_k, "rmse"].iloc[0]),
        "test_metrics": test_metrics,
        "recommendation_user_id": user_id,
        "recommendation_count": int(len(recommendations)),
    }
    (results_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Validation: k tuning")
    print(k_results.round(4).to_string(index=False))
    print(f"\nSelected k: {best_k}")
    print("\nFinal test results")
    for key, value in test_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    print(f"\nRecommendations for user {user_id}")
    if recommendations.empty:
        print("No candidates met the minimum training-rating count.")
    else:
        print(recommendations.to_string(index=False))
    print(f"\nSaved results to: {results_dir}")


if __name__ == "__main__":
    main()
