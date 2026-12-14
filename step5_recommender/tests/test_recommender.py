import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from recommender import UserBasedCF, split_validation_by_user, tune_k  # noqa: E402


class UserBasedCFTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame(
            [
                (1, 10, 5.0, 1), (1, 11, 1.0, 2), (1, 12, 4.0, 3),
                (2, 10, 5.0, 1), (2, 11, 1.0, 2), (2, 12, 5.0, 3),
                (3, 10, 1.0, 1), (3, 11, 5.0, 2), (3, 12, 1.0, 3), (3, 13, 4.0, 4),
                (4, 10, 1.0, 1), (4, 11, 5.0, 2), (4, 12, 2.0, 3), (4, 13, 5.0, 4),
            ],
            columns=["userId", "movieId", "rating", "timestamp"],
        )
        self.model = UserBasedCF.fit(self.train)

    def test_similarity_diagonal_is_zero(self):
        self.assertTrue(np.allclose(np.diag(self.model.similarity), 0.0))

    def test_prediction_is_in_rating_range(self):
        prediction = self.model.predict(1, 13, k=2)
        self.assertGreaterEqual(prediction, 0.5)
        self.assertLessEqual(prediction, 5.0)

    def test_unknown_movie_uses_global_mean(self):
        prediction = self.model.predict(1, 999, k=5)
        self.assertAlmostEqual(prediction, self.model.global_mean)

    def test_recommendations_do_not_include_seen_movies(self):
        movies = pd.DataFrame(
            {"movieId": [10, 11, 12, 13], "title": ["A", "B", "C", "D"], "genres": ["x"] * 4}
        )
        result = self.model.recommend(1, movies, n=5, k=2, min_ratings=1)
        self.assertFalse(set(result["movieId"]).intersection({10, 11, 12}))

    def test_validation_split_keeps_each_user_in_fit(self):
        fit, validation = split_validation_by_user(self.train, validation_fraction=0.25)
        self.assertGreater(len(validation), 0)
        self.assertTrue(set(validation["userId"]).issubset(set(fit["userId"])))

    def test_k_tuning_returns_requested_values(self):
        fit, validation = split_validation_by_user(self.train, validation_fraction=0.25)
        result = tune_k(fit, validation, range(1, 4))
        self.assertEqual(result["k"].tolist(), [1, 2, 3])
        self.assertTrue(np.isfinite(result["rmse"]).all())


if __name__ == "__main__":
    unittest.main()
