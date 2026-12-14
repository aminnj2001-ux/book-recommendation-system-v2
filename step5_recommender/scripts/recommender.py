"""User-based collaborative filtering for the MovieLens project."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


REQUIRED_COLUMNS = {"userId", "movieId", "rating"}


def _check_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


@dataclass
class UserBasedCF:
    """A small, dense user-item model that follows the Lab 5 CF formula."""

    user_ids: np.ndarray
    movie_ids: np.ndarray
    ratings_matrix: np.ndarray
    user_means: np.ndarray
    similarity: np.ndarray
    user_index: dict[int, int]
    movie_index: dict[int, int]
    movie_means: dict[int, float]
    movie_counts: dict[int, int]
    global_mean: float
    min_rating: float = 0.5
    max_rating: float = 5.0

    @classmethod
    def fit(cls, ratings: pd.DataFrame) -> "UserBasedCF":
        _check_columns(ratings, REQUIRED_COLUMNS, "ratings")
        clean = ratings.dropna(subset=["userId", "movieId", "rating"]).copy()
        if clean.empty:
            raise ValueError("The training data has no usable ratings.")

        clean["userId"] = clean["userId"].astype(int)
        clean["movieId"] = clean["movieId"].astype(int)
        clean["rating"] = pd.to_numeric(clean["rating"], errors="coerce")
        clean = clean.dropna(subset=["rating"])
        clean = clean[clean["rating"].between(0.5, 5.0)]
        clean = clean.drop_duplicates(["userId", "movieId"], keep="last")
        if clean.empty:
            raise ValueError("No valid ratings remain after cleaning.")

        user_ids = np.sort(clean["userId"].unique())
        movie_ids = np.sort(clean["movieId"].unique())
        user_index = {int(value): index for index, value in enumerate(user_ids)}
        movie_index = {int(value): index for index, value in enumerate(movie_ids)}

        matrix = np.full((len(user_ids), len(movie_ids)), np.nan, dtype=np.float32)
        user_positions = clean["userId"].map(user_index).to_numpy()
        movie_positions = clean["movieId"].map(movie_index).to_numpy()
        matrix[user_positions, movie_positions] = clean["rating"].to_numpy(dtype=np.float32)

        global_mean = float(clean["rating"].mean())
        rated_counts = np.sum(np.isfinite(matrix), axis=1)
        rated_sums = np.nansum(matrix, axis=1)
        user_means = np.divide(
            rated_sums,
            rated_counts,
            out=np.full(len(user_ids), global_mean, dtype=np.float32),
            where=rated_counts > 0,
        )

        # A missing rating means "unknown", not a zero-star rating.
        centered = np.where(np.isfinite(matrix), matrix - user_means[:, None], 0.0)
        similarity = cosine_similarity(centered)
        np.fill_diagonal(similarity, 0.0)

        movie_stats = clean.groupby("movieId")["rating"].agg(["mean", "count"])
        movie_means = {int(i): float(row["mean"]) for i, row in movie_stats.iterrows()}
        movie_counts = {int(i): int(row["count"]) for i, row in movie_stats.iterrows()}

        return cls(
            user_ids=user_ids,
            movie_ids=movie_ids,
            ratings_matrix=matrix,
            user_means=user_means,
            similarity=similarity,
            user_index=user_index,
            movie_index=movie_index,
            movie_means=movie_means,
            movie_counts=movie_counts,
            global_mean=global_mean,
        )

    def baseline_predict(self, movie_id: int) -> float:
        """Return the movie mean, or the global mean for an unseen movie."""
        value = self.movie_means.get(int(movie_id), self.global_mean)
        return float(np.clip(value, self.min_rating, self.max_rating))

    def _predict_with_source(self, user_id: int, movie_id: int, k: int = 5) -> tuple[float, bool]:
        if k < 1:
            raise ValueError("k must be at least 1.")

        user_id = int(user_id)
        movie_id = int(movie_id)
        fallback = self.baseline_predict(movie_id)
        if user_id not in self.user_index or movie_id not in self.movie_index:
            return fallback, False

        u = self.user_index[user_id]
        i = self.movie_index[movie_id]
        raters = np.flatnonzero(np.isfinite(self.ratings_matrix[:, i]))
        raters = raters[raters != u]
        if len(raters) == 0:
            return fallback, False

        similarities = self.similarity[u, raters]
        top_order = np.argsort(similarities)[::-1][:k]
        neighbors = raters[top_order]
        weights = similarities[top_order]
        denominator = float(np.abs(weights).sum())
        if denominator < 1e-12:
            return fallback, False

        deviations = self.ratings_matrix[neighbors, i] - self.user_means[neighbors]
        prediction = self.user_means[u] + float(np.dot(weights, deviations) / denominator)
        prediction = float(np.clip(prediction, self.min_rating, self.max_rating))
        return prediction, True

    def predict(self, user_id: int, movie_id: int, k: int = 5) -> float:
        return self._predict_with_source(user_id, movie_id, k)[0]

    def predict_many(self, frame: pd.DataFrame, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        _check_columns(frame, REQUIRED_COLUMNS, "prediction data")
        predictions: list[float] = []
        used_cf: list[bool] = []
        for user_id, movie_id in frame[["userId", "movieId"]].itertuples(index=False, name=None):
            prediction, used = self._predict_with_source(user_id, movie_id, k)
            predictions.append(prediction)
            used_cf.append(used)
        return np.asarray(predictions), np.asarray(used_cf, dtype=bool)

    def evaluate(self, test: pd.DataFrame, k: int = 5) -> dict[str, float | int]:
        _check_columns(test, REQUIRED_COLUMNS, "test")
        actual = test["rating"].to_numpy(dtype=float)
        cf_predictions, used_cf = self.predict_many(test, k=k)
        baseline_predictions = np.asarray(
            [self.baseline_predict(movie_id) for movie_id in test["movieId"]], dtype=float
        )

        cf_rmse = float(np.sqrt(np.mean((cf_predictions - actual) ** 2)))
        baseline_rmse = float(np.sqrt(np.mean((baseline_predictions - actual) ** 2)))
        cf_mae = float(np.mean(np.abs(cf_predictions - actual)))
        baseline_mae = float(np.mean(np.abs(baseline_predictions - actual)))
        improvement = (1.0 - cf_rmse / baseline_rmse) * 100 if baseline_rmse else 0.0

        return {
            "n_test": int(len(test)),
            "k": int(k),
            "baseline_rmse": baseline_rmse,
            "cf_rmse": cf_rmse,
            "baseline_mae": baseline_mae,
            "cf_mae": cf_mae,
            "cf_coverage": float(used_cf.mean()) if len(used_cf) else 0.0,
            "cf_fallback_rows": int((~used_cf).sum()),
            "rmse_improvement_percent": float(improvement),
        }

    def recommend(
        self,
        user_id: int,
        movies: pd.DataFrame,
        n: int = 10,
        k: int = 5,
        min_ratings: int = 5,
    ) -> pd.DataFrame:
        _check_columns(movies, {"movieId", "title"}, "movies")
        user_id = int(user_id)
        if user_id not in self.user_index:
            raise ValueError(f"User {user_id} is not present in the training data.")

        u = self.user_index[user_id]
        seen_positions = np.flatnonzero(np.isfinite(self.ratings_matrix[u]))
        seen_movies = set(int(self.movie_ids[index]) for index in seen_positions)

        candidates = movies.copy()
        candidates["movieId"] = pd.to_numeric(candidates["movieId"], errors="coerce")
        candidates = candidates.dropna(subset=["movieId"]).copy()
        candidates["movieId"] = candidates["movieId"].astype(int)
        candidates = candidates[candidates["movieId"].isin(self.movie_index)]
        candidates = candidates[~candidates["movieId"].isin(seen_movies)]
        candidates["rating_count"] = candidates["movieId"].map(self.movie_counts).fillna(0).astype(int)
        candidates = candidates[candidates["rating_count"] >= min_ratings].copy()

        if candidates.empty:
            return pd.DataFrame(columns=["movieId", "title", "genres", "rating_count", "predicted_rating"])

        candidates["predicted_rating"] = candidates["movieId"].map(
            lambda movie_id: self.predict(user_id, int(movie_id), k=k)
        )
        columns = ["movieId", "title"]
        if "genres" in candidates.columns:
            columns.append("genres")
        columns.extend(["rating_count", "predicted_rating"])
        return candidates.sort_values(
            ["predicted_rating", "rating_count"], ascending=[False, False]
        )[columns].head(n).reset_index(drop=True)


def split_validation_by_user(
    train: pd.DataFrame, validation_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each user's newest training interactions for k selection."""
    _check_columns(train, REQUIRED_COLUMNS, "train")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    fit_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    sort_columns = [column for column in ["timestamp", "movieId"] if column in train.columns]

    for _, group in train.groupby("userId", sort=False):
        group = group.sort_values(sort_columns) if sort_columns else group.copy()
        if len(group) < 2:
            fit_parts.append(group)
            continue
        n_validation = max(1, ceil(len(group) * validation_fraction))
        n_validation = min(n_validation, len(group) - 1)
        fit_parts.append(group.iloc[:-n_validation])
        validation_parts.append(group.iloc[-n_validation:])

    fit_frame = pd.concat(fit_parts, ignore_index=True) if fit_parts else train.iloc[0:0].copy()
    validation_frame = (
        pd.concat(validation_parts, ignore_index=True)
        if validation_parts
        else train.iloc[0:0].copy()
    )
    return fit_frame, validation_frame


def tune_k(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    k_values: Iterable[int] = range(1, 16),
) -> pd.DataFrame:
    """Compare neighbor counts on validation data, not on the final test set."""
    model = UserBasedCF.fit(train)
    k_values = [int(value) for value in k_values]
    if not k_values or any(value < 1 for value in k_values):
        raise ValueError("k_values must contain positive integers.")

    predictions = {k: [] for k in k_values}
    used_cf = {k: [] for k in k_values}

    # Sort each user's candidate neighbors once per validation row. The cumulative
    # sums then let us compare several k values without repeating the sort.
    for user_id, movie_id in validation[["userId", "movieId"]].itertuples(index=False, name=None):
        user_id = int(user_id)
        movie_id = int(movie_id)
        fallback = model.baseline_predict(movie_id)

        if user_id not in model.user_index or movie_id not in model.movie_index:
            for k in k_values:
                predictions[k].append(fallback)
                used_cf[k].append(False)
            continue

        u = model.user_index[user_id]
        i = model.movie_index[movie_id]
        raters = np.flatnonzero(np.isfinite(model.ratings_matrix[:, i]))
        raters = raters[raters != u]
        if len(raters) == 0:
            for k in k_values:
                predictions[k].append(fallback)
                used_cf[k].append(False)
            continue

        similarities = model.similarity[u, raters]
        order = np.argsort(similarities)[::-1]
        neighbors = raters[order]
        weights = similarities[order]
        deviations = model.ratings_matrix[neighbors, i] - model.user_means[neighbors]
        cumulative_numerator = np.cumsum(weights * deviations)
        cumulative_denominator = np.cumsum(np.abs(weights))

        for k in k_values:
            position = min(k, len(neighbors)) - 1
            denominator = float(cumulative_denominator[position])
            if denominator < 1e-12:
                prediction = fallback
                used = False
            else:
                prediction = model.user_means[u] + float(
                    cumulative_numerator[position] / denominator
                )
                prediction = float(np.clip(prediction, model.min_rating, model.max_rating))
                used = True
            predictions[k].append(prediction)
            used_cf[k].append(used)

    actual = validation["rating"].to_numpy(dtype=float)
    rows: list[dict[str, float | int]] = []
    for k in k_values:
        values = np.asarray(predictions[k], dtype=float)
        used = np.asarray(used_cf[k], dtype=bool)
        rows.append(
            {
                "k": k,
                "rmse": float(np.sqrt(np.mean((values - actual) ** 2))),
                "mae": float(np.mean(np.abs(values - actual))),
                "coverage": float(used.mean()) if len(used) else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
