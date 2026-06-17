from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from profiler.checks.model.quality import (
    BaselineComparisonCheck,
    BaselineComparisonConfig,
    BasicMetricsCheck,
    BasicMetricsConfig,
    PredictionSanityCheck,
    TrainTestGapCheck,
    TrainTestGapConfig,
    ThresholdReportCheck,
    ThresholdReportConfig,
)
from profiler.core import DataSplits, ProfilingContext
from profiler.core.types import CheckStatus


class SequenceClassifier:
    """
    Тестовая модель с заранее заданными предсказаниями.

    Используется для проверки реакции checks на внешнее поведение модели.
    """

    classes_ = np.array([0, 1])

    def __init__(self, predictions, proba=None):
        self.predictions = np.asarray(predictions)
        self.proba = None if proba is None else np.asarray(proba, dtype=float)

    def predict(self, X):
        return self.predictions[: len(X)]

    def predict_proba(self, X):
        if self.proba is None:
            pred = self.predict(X)
            return np.column_stack([1 - pred, pred]).astype(float)
        return self.proba[: len(X)]


class FeaturePredictionClassifier:
    """
    Тестовая модель, читающая предсказание из колонки `prediction`.

    Позволяет независимо задать поведение на train и test.
    """

    classes_ = np.array([0, 1])

    def predict(self, X):
        return np.asarray(X["prediction"])

    def predict_proba(self, X):
        pred = self.predict(X)
        return np.column_stack([1 - pred, pred]).astype(float)


class ProbabilityClassifier:
    """
    Тестовая бинарная модель с заданной вероятностью положительного класса.

    Предсказание строится по порогу 0.5.
    """

    classes_ = np.array([0, 1])

    def __init__(self, positive_proba):
        self.positive_proba = np.asarray(positive_proba, dtype=float)

    def predict(self, X):
        return (self.positive_proba[: len(X)] >= 0.5).astype(int)

    def predict_proba(self, X):
        positive = self.positive_proba[: len(X)]
        return np.column_stack([1 - positive, positive])


class ModelQualityChecksTest(unittest.TestCase):
    """
    Проверяет model.quality checks на хороших, плохих и пограничных сценариях.

    Сценарии задают поведение модели независимо от внутренней реализации checks.
    """

    def assert_status(self, check, context: ProfilingContext, expected: CheckStatus):
        result = check.run(context)
        self.assertEqual(result.status, expected, result.model_dump_json(indent=2))
        return result

    @staticmethod
    def context_with_test_model(model, y_test):
        X_test = pd.DataFrame({"x": np.arange(len(y_test))})
        return ProfilingContext(
            X=X_test,
            y=pd.Series(y_test),
            model=model,
            splits=DataSplits(X_test=X_test, y_test=pd.Series(y_test)),
        )

    def test_basic_metrics(self):
        y = np.array([0, 1] * 50)
        good_pred = y.copy()
        bad_pred = 1 - y
        edge_pred = y.copy()
        edge_pred[:25] = 1 - edge_pred[:25]

        check = BasicMetricsCheck(BasicMetricsConfig(
            metrics=["accuracy"],
            key_metric="accuracy",
            warn_if_below=0.80,
            fail_if_below=0.60,
        ))

        self.assert_status(check, self.context_with_test_model(SequenceClassifier(good_pred), y), CheckStatus.OK)
        self.assert_status(check, self.context_with_test_model(SequenceClassifier(bad_pred), y), CheckStatus.FAIL)
        result = self.assert_status(check, self.context_with_test_model(SequenceClassifier(edge_pred), y), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["key_metric_value"], 0.75)

    def test_train_test_gap(self):
        y_train = pd.Series([0, 1] * 50)
        y_test = pd.Series([0, 1] * 50)
        X_train = pd.DataFrame({"prediction": y_train})

        good_test = pd.DataFrame({"prediction": y_test})
        bad_test = pd.DataFrame({"prediction": 1 - y_test})
        edge_pred = y_test.copy()
        edge_pred.iloc[:10] = 1 - edge_pred.iloc[:10]
        edge_test = pd.DataFrame({"prediction": edge_pred})

        check = TrainTestGapCheck(TrainTestGapConfig(metric="accuracy", warn_gap=0.05, fail_gap=0.15))
        model = FeaturePredictionClassifier()

        self.assert_status(check, ProfilingContext(X=X_train, y=y_train, model=model, splits=DataSplits(X_train=X_train, y_train=y_train, X_test=good_test, y_test=y_test)), CheckStatus.OK)
        self.assert_status(check, ProfilingContext(X=X_train, y=y_train, model=model, splits=DataSplits(X_train=X_train, y_train=y_train, X_test=bad_test, y_test=y_test)), CheckStatus.FAIL)
        result = self.assert_status(check, ProfilingContext(X=X_train, y=y_train, model=model, splits=DataSplits(X_train=X_train, y_train=y_train, X_test=edge_test, y_test=y_test)), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["gap"], 0.10)

    def test_baseline_comparison(self):
        y_train = pd.Series([0] * 70 + [1] * 30)
        y_test = pd.Series([0] * 70 + [1] * 30)
        X_train = pd.DataFrame({"x": np.arange(100)})
        X_test = pd.DataFrame({"x": np.arange(100)})

        good_pred = y_test.copy()
        bad_pred = pd.Series([0] * 100)
        edge_pred = pd.Series([0] * 100)
        edge_pred.iloc[70:75] = 1

        check = BaselineComparisonCheck(BaselineComparisonConfig(
            metric="accuracy",
            min_improvement_warn=0.10,
            min_improvement_fail=0.0,
        ))

        def ctx(pred):
            return ProfilingContext(
                X=X_train,
                y=y_train,
                model=SequenceClassifier(pred),
                splits=DataSplits(X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test),
            )

        self.assert_status(check, ctx(good_pred), CheckStatus.OK)
        self.assert_status(check, ctx(bad_pred), CheckStatus.FAIL)
        result = self.assert_status(check, ctx(edge_pred), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["improvement"], 0.05)

    def test_prediction_sanity(self):
        y = np.array([0, 1] * 50)
        good_pred = y.copy()
        bad_pred = np.zeros(100, dtype=int)
        edge_pred = np.array([0] * 96 + [1] * 4)
        good_proba = np.column_stack([np.where(good_pred == 0, 0.7, 0.3), np.where(good_pred == 1, 0.7, 0.3)])
        bad_proba = np.column_stack([np.full(100, 0.7), np.full(100, 0.3)])
        edge_proba = np.column_stack([np.where(edge_pred == 0, 0.7, 0.3), np.where(edge_pred == 1, 0.7, 0.3)])

        check = PredictionSanityCheck()

        self.assert_status(check, self.context_with_test_model(SequenceClassifier(good_pred, good_proba), y), CheckStatus.OK)
        self.assert_status(check, self.context_with_test_model(SequenceClassifier(bad_pred, bad_proba), y), CheckStatus.FAIL)
        result = self.assert_status(check, self.context_with_test_model(SequenceClassifier(edge_pred, edge_proba), y), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["dominant_class_share"], 0.96)

    def test_threshold_report(self):
        y = np.array([1] * 50 + [0] * 50)
        X_test = pd.DataFrame({"x": np.arange(100)})
        X_train = pd.DataFrame({"x": np.arange(100)})
        y_train = pd.Series(y)

        good_proba = np.array([0.9] * 50 + [0.1] * 50)
        bad_proba = np.array([0.2] * 50 + [0.8] * 50)
        edge_proba = np.array([0.8] * 40 + [0.2] * 10 + [0.8] * 10 + [0.2] * 40)

        check = ThresholdReportCheck(ThresholdReportConfig(
            warn_if_best_f1_below=0.85,
            fail_if_best_f1_below=0.70,
        ))

        def ctx(proba):
            return ProfilingContext(
                X=X_train,
                y=y_train,
                model=ProbabilityClassifier(proba),
                splits=DataSplits(X_train=X_train, y_train=y_train, X_test=X_test, y_test=pd.Series(y)),
            )

        self.assert_status(check, ctx(good_proba), CheckStatus.OK)
        self.assert_status(check, ctx(bad_proba), CheckStatus.FAIL)
        result = self.assert_status(check, ctx(edge_proba), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["best_metric_value"], 0.80)


if __name__ == "__main__":
    unittest.main()
