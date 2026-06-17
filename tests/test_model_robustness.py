from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from profiler.checks.model.robustness import (
    BootstrapStabilityCheck,
    BootstrapStabilityConfig,
    CVStabilityCheck,
    CVStabilityConfig,
    CalibrationCheck,
    CalibrationCheckConfig,
    NoiseSensitivityCheck,
    NoiseSensitivityConfig,
    SubgroupMetricsCheck,
    SubgroupMetricsConfig,
)
from profiler.core import DataSplits, ProfilingContext
from profiler.core.types import CheckStatus


class ColumnRegressor(BaseEstimator, RegressorMixin):
    """
    Тестовая регрессионная модель, читающая прогноз из колонки `prediction`.

    Нужна для независимого задания ошибок по строкам и фолдам.
    """

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X["prediction"], dtype=float)


class ColumnClassifier(BaseEstimator, ClassifierMixin):
    """
    Тестовая классификационная модель, читающая прогноз из колонки `prediction`.

    Нужна для проверки подгрупп без зависимости от обучения.
    """

    classes_ = np.array([0, 1])

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return np.asarray(X["prediction"], dtype=int)

    def predict_proba(self, X):
        pred = self.predict(X)
        return np.column_stack([1 - pred, pred]).astype(float)


class ProbabilityClassifier:
    """
    Тестовая бинарная модель с заданной вероятностью положительного класса.

    Используется для проверки калибровки вероятностей.
    """

    classes_ = np.array([0, 1])

    def __init__(self, positive_proba):
        self.positive_proba = np.asarray(positive_proba, dtype=float)

    def predict(self, X):
        return (self.positive_proba[: len(X)] >= 0.5).astype(int)

    def predict_proba(self, X):
        positive = self.positive_proba[: len(X)]
        return np.column_stack([1 - positive, positive])


class ModelRobustnessChecksTest(unittest.TestCase):
    """
    Проверяет model.robustness checks на хороших, плохих и пограничных сценариях.

    Сценарии задают внешнее поведение модели: разброс по фолдам, split-ам,
    шуму, подгруппам и качеству вероятностей.
    """

    def assert_status(self, check, context: ProfilingContext, expected: CheckStatus):
        result = check.run(context)
        self.assertEqual(result.status, expected, result.model_dump_json(indent=2))
        return result

    @staticmethod
    def regression_context_with_block_error(error: float) -> ProfilingContext:
        y = pd.Series(np.zeros(100))
        prediction = np.zeros(100)
        prediction[:20] = error
        X = pd.DataFrame({"prediction": prediction})
        return ProfilingContext(X=X, y=y, model=ColumnRegressor())

    def test_cv_stability(self):
        check = CVStabilityCheck(CVStabilityConfig(
            task="regression",
            metric="rmse",
            cv_folds=5,
            shuffle=False,
            warn_std=0.03,
            fail_std=0.08,
            warn_range=0.10,
            fail_range=0.20,
        ))

        self.assert_status(check, self.regression_context_with_block_error(0.0), CheckStatus.OK)
        self.assert_status(check, self.regression_context_with_block_error(0.5), CheckStatus.FAIL)
        result = self.assert_status(check, self.regression_context_with_block_error(0.1), CheckStatus.WARN)
        self.assertGreaterEqual(result.metrics["cv_std"], 0.03)
        self.assertLess(result.metrics["cv_std"], 0.08)

    def test_bootstrap_stability(self):
        check = BootstrapStabilityCheck(BootstrapStabilityConfig(
            task="regression",
            metric="rmse",
            n_runs=20,
            test_size=0.2,
            random_state=1,
            warn_std=0.03,
            fail_std=0.08,
        ))

        self.assert_status(check, self.regression_context_with_block_error(0.0), CheckStatus.OK)
        self.assert_status(check, self.regression_context_with_block_error(1.0), CheckStatus.FAIL)
        result = self.assert_status(check, self.regression_context_with_block_error(0.5), CheckStatus.WARN)
        self.assertGreaterEqual(result.metrics["std"], 0.03)
        self.assertLess(result.metrics["std"], 0.08)

    @staticmethod
    def noise_context(scale: float) -> ProfilingContext:
        x = np.linspace(0, 1, 200)
        X = pd.DataFrame({"prediction": scale * x})
        y = pd.Series(scale * x)
        return ProfilingContext(
            X=X,
            y=y,
            model=ColumnRegressor(),
            splits=DataSplits(X_test=X, y_test=y),
        )

    def test_noise_sensitivity(self):
        check = NoiseSensitivityCheck(NoiseSensitivityConfig(
            task="regression",
            metric="rmse",
            numeric_columns=["prediction"],
            noise_scale=0.01,
            warn_drop=0.03,
            fail_drop=0.08,
        ))

        self.assert_status(check, self.noise_context(1.0), CheckStatus.OK)
        self.assert_status(check, self.noise_context(100.0), CheckStatus.FAIL)
        result = self.assert_status(check, self.noise_context(20.0), CheckStatus.WARN)
        self.assertGreaterEqual(result.metrics["drop"], 0.03)
        self.assertLess(result.metrics["drop"], 0.08)

    @staticmethod
    def subgroup_context(group_b_errors: int) -> ProfilingContext:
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

    def test_subgroup_metrics(self):
        check = SubgroupMetricsCheck(SubgroupMetricsConfig(
            task="classification",
            metric="accuracy",
            groupby_columns=["group"],
            min_group_size=30,
            warn_if_worst_below=0.80,
            fail_if_worst_below=0.60,
        ))

        self.assert_status(check, self.subgroup_context(group_b_errors=0), CheckStatus.OK)
        self.assert_status(check, self.subgroup_context(group_b_errors=30), CheckStatus.FAIL)
        result = self.assert_status(check, self.subgroup_context(group_b_errors=18), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["worst_group_metric"], 0.70)

    @staticmethod
    def calibration_context(positive_proba) -> ProfilingContext:
        y = pd.Series([1] * 50 + [0] * 50)
        X = pd.DataFrame({"x": np.arange(100)})
        return ProfilingContext(
            X=X,
            y=y,
            model=ProbabilityClassifier(positive_proba),
            splits=DataSplits(X_test=X, y_test=y),
        )

    def test_calibration_check(self):
        check = CalibrationCheck(CalibrationCheckConfig(
            method="brier",
            warn_brier=0.10,
            fail_brier=0.25,
        ))

        self.assert_status(check, self.calibration_context([0.9] * 50 + [0.1] * 50), CheckStatus.OK)
        self.assert_status(check, self.calibration_context([0.1] * 50 + [0.9] * 50), CheckStatus.FAIL)
        result = self.assert_status(check, self.calibration_context([0.6] * 50 + [0.4] * 50), CheckStatus.WARN)
        self.assertGreaterEqual(result.metrics["brier_score"], 0.10)
        self.assertLess(result.metrics["brier_score"], 0.25)


if __name__ == "__main__":
    unittest.main()
