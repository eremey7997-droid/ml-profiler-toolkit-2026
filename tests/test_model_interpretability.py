from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from profiler.checks.model.interpretability import (
    ErrorSlicesCheck,
    ErrorSlicesConfig,
    PermutationImportanceCheck,
    PermutationImportanceConfig,
    ResidualAnalysisCheck,
    ResidualAnalysisConfig,
    TopFeaturesSanityCheck,
    TopFeaturesSanityConfig,
)
from profiler.core import DataSplits, ProfilingContext
from profiler.core.types import CheckStatus


class AverageColumnsRegressor:
    """
    Тестовая регрессионная модель, усредняющая выбранные колонки.

    Нужна для независимой проверки важности признаков через внешнее поведение модели.
    """

    def __init__(self, columns):
        self.columns = list(columns)

    def predict(self, X):
        return X[self.columns].mean(axis=1).to_numpy(dtype=float)


class ColumnRegressor:
    """
    Тестовая регрессионная модель, читающая прогноз из колонки `prediction`.

    Позволяет явно задать остатки без обучения модели.
    """

    def predict(self, X):
        return np.asarray(X["prediction"], dtype=float)


class ColumnClassifier:
    """
    Тестовая классификационная модель, читающая прогноз из колонки `prediction`.

    Нужна для независимой проверки качества на срезах данных.
    """

    classes_ = np.array([0, 1])

    def predict(self, X):
        return np.asarray(X["prediction"], dtype=int)

    def predict_proba(self, X):
        pred = self.predict(X)
        return np.column_stack([1 - pred, pred]).astype(float)


class ModelInterpretabilityChecksTest(unittest.TestCase):
    """
    Проверяет model.interpretability checks на хороших, плохих и пограничных сценариях.

    Сценарии задают утечку признаков, проблемные срезы и остатки независимо от реализации checks.
    """

    def assert_status(self, check, context: ProfilingContext, expected: CheckStatus):
        result = check.run(context)
        self.assertEqual(result.status, expected, result.model_dump_json(indent=2))
        return result

    @staticmethod
    def permutation_context(columns, model_columns) -> ProfilingContext:
        y = pd.Series(np.linspace(-5.0, 5.0, 120))
        rng = np.random.default_rng(7)
        data = {"noise": rng.normal(size=len(y))}
        for column in columns:
            data[column] = y.to_numpy()
        X = pd.DataFrame(data)
        return ProfilingContext(X=X, y=y, model=AverageColumnsRegressor(model_columns))

    def test_permutation_importance(self):
        check = PermutationImportanceCheck(PermutationImportanceConfig(
            task="regression",
            metric="rmse",
            n_repeats=2,
            top_n=3,
            sample_size=None,
            fail_if_suspicious_count_ge=2,
        ))

        good_context = self.permutation_context(["signal"], ["signal"])
        good_result = self.assert_status(check, good_context, CheckStatus.OK)
        self.assertEqual(good_result.evidence["top_features"][0]["feature"], "signal")
        self.assertEqual(good_context.metadata["top_features"][0]["feature"], "signal")

        bad_context = self.permutation_context(["target_score", "result_code"], ["target_score", "result_code"])
        bad_result = self.assert_status(check, bad_context, CheckStatus.FAIL)
        self.assertGreaterEqual(bad_result.metrics["suspicious_in_top_count"], 2)

        edge_context = self.permutation_context(["customer_id"], ["customer_id"])
        edge_result = self.assert_status(check, edge_context, CheckStatus.WARN)
        self.assertEqual(edge_result.metrics["suspicious_in_top_count"], 1)

    def test_top_features_sanity(self):
        check = TopFeaturesSanityCheck(TopFeaturesSanityConfig(top_n=5))
        X = pd.DataFrame({"x": [1, 2, 3]})

        good_context = ProfilingContext(
            X=X,
            metadata={"top_features": [{"feature": "income"}, {"feature": "age"}]},
        )
        self.assert_status(check, good_context, CheckStatus.OK)

        bad_context = ProfilingContext(
            X=X,
            metadata={"top_features": ["target_score", "result_code", "label_hint"]},
        )
        self.assert_status(check, bad_context, CheckStatus.FAIL)

        edge_context = ProfilingContext(
            X=X,
            metadata={"top_features": ["customer_id", "income"]},
        )
        result = self.assert_status(check, edge_context, CheckStatus.WARN)
        self.assertEqual(result.metrics["suspicious_in_top_count"], 1)

    @staticmethod
    def error_slices_context(group_b_errors: int) -> ProfilingContext:
        y_a = np.array([0, 1] * 30)
        y_b = np.array([0, 1] * 30)
        pred_a = y_a.copy()
        pred_b = y_b.copy()
        if group_b_errors:
            pred_b[:group_b_errors] = 1 - pred_b[:group_b_errors]

        X = pd.DataFrame({
            "prediction": np.concatenate([pred_a, pred_b]),
            "group": ["A"] * len(y_a) + ["B"] * len(y_b),
        })
        y = pd.Series(np.concatenate([y_a, y_b]))
        return ProfilingContext(
            X=X,
            y=y,
            model=ColumnClassifier(),
            splits=DataSplits(X_test=X, y_test=y),
        )

    def test_error_slices(self):
        check = ErrorSlicesCheck(ErrorSlicesConfig(
            task="classification",
            metric="accuracy",
            slice_columns=["group"],
            min_group_size=30,
            warn_gap_from_overall=0.10,
            fail_gap_from_overall=0.25,
        ))

        self.assert_status(check, self.error_slices_context(group_b_errors=0), CheckStatus.OK)
        self.assert_status(check, self.error_slices_context(group_b_errors=40), CheckStatus.FAIL)
        result = self.assert_status(check, self.error_slices_context(group_b_errors=24), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["worst_gap_from_overall"], 0.20)

    @staticmethod
    def residual_context(bias: float) -> ProfilingContext:
        y = pd.Series(np.linspace(0.0, 99.0, 100))
        X = pd.DataFrame({"prediction": y.to_numpy() - bias})
        return ProfilingContext(
            X=X,
            y=y,
            model=ColumnRegressor(),
            splits=DataSplits(X_test=X, y_test=y),
        )

    def test_residual_analysis(self):
        check = ResidualAnalysisCheck(ResidualAnalysisConfig(
            task="regression",
            warn_abs_mean_gt=0.50,
            fail_abs_mean_gt=1.00,
        ))

        self.assert_status(check, self.residual_context(bias=0.0), CheckStatus.OK)
        self.assert_status(check, self.residual_context(bias=2.0), CheckStatus.FAIL)
        result = self.assert_status(check, self.residual_context(bias=0.75), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["residual_mean"], 0.75)


if __name__ == "__main__":
    unittest.main()
