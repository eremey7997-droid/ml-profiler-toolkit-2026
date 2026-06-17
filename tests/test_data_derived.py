from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from profiler.checks.data.derived import (
    CategoricalDriftCheck,
    CorrelationPairsCheck,
    LeakageHeuristicsCheck,
    MissingnessPatternsCheck,
    MulticollinearityVIFCheck,
    NumericDriftCheck,
    OutliersUnivariateCheck,
    TargetImbalanceCheck,
)
from profiler.core import DataSplits, ProfilingContext
from profiler.core.types import CheckStatus


class DataDerivedChecksTest(unittest.TestCase):
    """
    Проверяет data.derived checks на хороших, плохих и пограничных данных.

    Каждый сценарий использует синтетический датасет с очевидной диагностической идеей.
    """

    def assert_status(self, check, context: ProfilingContext, expected: CheckStatus):
        result = check.run(context)
        self.assertEqual(result.status, expected, result.model_dump_json(indent=2))
        return result

    def test_outliers_univariate(self):
        good = pd.DataFrame({"x": np.arange(100)})
        bad = pd.DataFrame({"x": list(range(90)) + [10_000] * 10})
        edge = pd.DataFrame({"x": list(range(99)) + [1_000]})
        binary = pd.DataFrame({"flag": [0] * 95 + [1] * 5, "x": np.arange(100)})

        self.assert_status(OutliersUnivariateCheck(), ProfilingContext(X=good), CheckStatus.OK)
        self.assert_status(OutliersUnivariateCheck(), ProfilingContext(X=bad), CheckStatus.FAIL)
        result = self.assert_status(OutliersUnivariateCheck(), ProfilingContext(X=edge), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["outlier_share_by_col"]["x"], 0.01)
        result = self.assert_status(OutliersUnivariateCheck(), ProfilingContext(X=binary), CheckStatus.OK)
        self.assertIn("flag", result.evidence["skipped_binary_cols"])

    def test_correlation_pairs(self):
        rng = np.random.default_rng(42)
        x_good = rng.normal(size=300)
        y_good = rng.normal(size=300)

        x_bad = np.arange(300)
        y_bad = 2 * x_bad + 1

        x_edge = rng.normal(size=300)
        noise = rng.normal(size=300)
        y_edge = 0.88 * x_edge + np.sqrt(1 - 0.88**2) * noise

        self.assert_status(CorrelationPairsCheck(), ProfilingContext(X=pd.DataFrame({"x": x_good, "y": y_good})), CheckStatus.OK)
        self.assert_status(CorrelationPairsCheck(), ProfilingContext(X=pd.DataFrame({"x": x_bad, "y": y_bad})), CheckStatus.FAIL)
        result = self.assert_status(CorrelationPairsCheck(), ProfilingContext(X=pd.DataFrame({"x": x_edge, "y": y_edge})), CheckStatus.WARN)
        self.assertGreaterEqual(result.metrics["max_abs_corr"], 0.80)
        self.assertLess(result.metrics["max_abs_corr"], 0.95)

    def test_multicollinearity_vif(self):
        rng = np.random.default_rng(43)
        x_good = rng.normal(size=300)
        y_good = rng.normal(size=300)

        x_bad = np.arange(300, dtype=float)
        y_bad = 2 * x_bad

        x_edge = rng.normal(size=300)
        noise = rng.normal(size=300)
        y_edge = 0.92 * x_edge + np.sqrt(1 - 0.92**2) * noise

        self.assert_status(MulticollinearityVIFCheck(), ProfilingContext(X=pd.DataFrame({"x": x_good, "y": y_good})), CheckStatus.OK)
        self.assert_status(MulticollinearityVIFCheck(), ProfilingContext(X=pd.DataFrame({"x": x_bad, "y": y_bad})), CheckStatus.FAIL)
        result = self.assert_status(MulticollinearityVIFCheck(), ProfilingContext(X=pd.DataFrame({"x": x_edge, "y": y_edge})), CheckStatus.WARN)
        self.assertGreaterEqual(result.metrics["max_vif"], 5.0)
        self.assertLess(result.metrics["max_vif"], 10.0)

    def test_target_imbalance(self):
        X = pd.DataFrame({"x": np.arange(100)})

        self.assert_status(TargetImbalanceCheck(), ProfilingContext(X=X, y=pd.Series([0, 1] * 50)), CheckStatus.OK)
        self.assert_status(TargetImbalanceCheck(), ProfilingContext(X=X, y=pd.Series([0] * 99 + [1])), CheckStatus.FAIL)
        result = self.assert_status(TargetImbalanceCheck(), ProfilingContext(X=X, y=pd.Series([0] * 95 + [1] * 5)), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["min_class_share"], 0.05)

    def test_numeric_drift(self):
        good_train = pd.DataFrame({"x": np.arange(200)})
        good_test = pd.DataFrame({"x": np.arange(200)})

        bad_train = pd.DataFrame({"x": np.arange(200)})
        bad_test = pd.DataFrame({"x": np.arange(200) + 100})

        edge_train = pd.DataFrame({"x": np.arange(200)})
        edge_test = pd.DataFrame({"x": np.arange(200) + 15})

        self.assert_status(NumericDriftCheck(), ProfilingContext(X=good_train, splits=DataSplits(X_train=good_train, X_test=good_test)), CheckStatus.OK)
        self.assert_status(NumericDriftCheck(), ProfilingContext(X=bad_train, splits=DataSplits(X_train=bad_train, X_test=bad_test)), CheckStatus.FAIL)
        result = self.assert_status(NumericDriftCheck(), ProfilingContext(X=edge_train, splits=DataSplits(X_train=edge_train, X_test=edge_test)), CheckStatus.WARN)
        self.assertGreaterEqual(result.metrics["max_drift_score"], 0.10)
        self.assertLess(result.metrics["max_drift_score"], 0.25)

    def test_categorical_drift(self):
        good_train = pd.DataFrame({"cat": ["a"] * 100 + ["b"] * 100})
        good_test = pd.DataFrame({"cat": ["a"] * 100 + ["b"] * 100})

        bad_train = pd.DataFrame({"cat": ["a"] * 100 + ["b"] * 100})
        bad_test = pd.DataFrame({"cat": ["a"] * 20 + ["b"] * 180})

        edge_train = pd.DataFrame({"cat": ["a"] * 100 + ["b"] * 100})
        edge_test = pd.DataFrame({"cat": ["a"] * 75 + ["b"] * 125})

        self.assert_status(CategoricalDriftCheck(), ProfilingContext(X=good_train, splits=DataSplits(X_train=good_train, X_test=good_test)), CheckStatus.OK)
        self.assert_status(CategoricalDriftCheck(), ProfilingContext(X=bad_train, splits=DataSplits(X_train=bad_train, X_test=bad_test)), CheckStatus.FAIL)
        result = self.assert_status(CategoricalDriftCheck(), ProfilingContext(X=edge_train, splits=DataSplits(X_train=edge_train, X_test=edge_test)), CheckStatus.WARN)
        score = result.metrics["drift_score_by_col"]["cat"]
        self.assertGreater(score, 0.01)
        self.assertLessEqual(score, 0.05)

    def test_missingness_patterns(self):
        good = pd.DataFrame({"a": np.arange(100), "b": np.arange(100)})

        bad_mask = np.array([True] * 50 + [False] * 50)
        bad = pd.DataFrame({
            "a": np.where(bad_mask, np.nan, 1),
            "b": np.where(bad_mask, np.nan, 1),
        })

        edge_a = np.array([True] * 50 + [False] * 50)
        edge_b = np.array([True] * 43 + [False] * 7 + [True] * 7 + [False] * 43)
        edge = pd.DataFrame({
            "a": np.where(edge_a, np.nan, 1),
            "b": np.where(edge_b, np.nan, 1),
        })

        self.assert_status(MissingnessPatternsCheck(), ProfilingContext(X=good), CheckStatus.OK)
        self.assert_status(MissingnessPatternsCheck(), ProfilingContext(X=bad), CheckStatus.FAIL)
        result = self.assert_status(MissingnessPatternsCheck(), ProfilingContext(X=edge), CheckStatus.WARN)
        self.assertGreaterEqual(result.metrics["max_abs_missing_corr"], 0.50)
        self.assertLess(result.metrics["max_abs_missing_corr"], 0.80)

    def test_leakage_heuristics(self):
        rng = np.random.default_rng(44)
        good = pd.DataFrame({
            "feature": rng.normal(size=100),
            "segment": ["a", "a", "b", "b"] * 25,
        })
        good_y = pd.Series([0, 1, 0, 1] * 25)

        bad_y = pd.Series([0, 1] * 50)
        bad = pd.DataFrame({
            "feature": rng.normal(size=100),
            "target_score": bad_y,
        })

        edge = pd.DataFrame({
            "customer_id": [f"id_{idx}" for idx in range(100)],
            "feature": rng.normal(size=100),
        })
        edge_y = pd.Series([0, 1] * 50)

        self.assert_status(LeakageHeuristicsCheck(), ProfilingContext(X=good, y=good_y), CheckStatus.OK)
        self.assert_status(LeakageHeuristicsCheck(), ProfilingContext(X=bad, y=bad_y), CheckStatus.FAIL)
        result = self.assert_status(LeakageHeuristicsCheck(), ProfilingContext(X=edge, y=edge_y), CheckStatus.WARN)
        self.assertEqual(result.metrics["suspicious_by_name_count"], 1)
        self.assertEqual(result.metrics["suspicious_by_signal_count"], 0)


if __name__ == "__main__":
    unittest.main()
