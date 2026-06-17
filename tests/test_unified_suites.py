from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from profiler.core import DataSplits, ProfilingContext
from profiler.core.types import CheckStatus
from profiler.report import RunReport
from profiler.suites.data import DataSuiteAdvancedConfig
from profiler.suites.model import ModelSuiteExtendedConfig
from profiler.suites.unified import (
    UnifiedSuiteComparison,
    UnifiedSuiteDiagnostic,
    UnifiedSuiteDiagnosticConfig,
    UnifiedSuiteOutput,
    UnifiedSuiteQuick,
)


class PredictionColumnClassifier:
    """
    Тестовая модель, читающая класс из заданной колонки.

    Нужна для быстрых unified-сценариев без обучения.
    """

    classes_ = np.array([0, 1])

    def __init__(self, column: str = "prediction"):
        self.column = column

    def predict(self, X):
        return np.asarray(X[self.column], dtype=int)

    def predict_proba(self, X):
        pred = self.predict(X)
        positive = np.where(pred == 1, 0.7, 0.3)
        return np.column_stack([1 - positive, positive])


class UnifiedSuitesTest(unittest.TestCase):
    """
    Проверяет верхнеуровневые unified suites.

    Сценарии фиксируют запуск data/model suites, применение link_rules и JSON-адаптер.
    """

    @staticmethod
    def duplicate_context() -> ProfilingContext:
        y = pd.Series([0, 1] * 60)
        X = pd.DataFrame({
            "prediction": y.to_numpy(),
            "feature": y.to_numpy(),
        })
        X_train = X.iloc[:80].copy()
        y_train = y.iloc[:80].copy()
        X_test = X.iloc[80:].copy()
        y_test = y.iloc[80:].copy()
        return ProfilingContext(
            X=X,
            y=y,
            model=PredictionColumnClassifier(),
            splits=DataSplits(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
            ),
        )

    def test_unified_quick_adds_duplicate_leak_risk(self):
        output = UnifiedSuiteQuick().run(self.duplicate_context())

        self.assertIsInstance(output, UnifiedSuiteOutput)
        self.assertEqual(output.suite_name, "unified.quick")
        self.assertGreater(output.summary.total_data_checks, 0)
        self.assertGreater(output.summary.total_model_checks, 0)

        unified_ids = {result.check_id for result in output.unified_results}
        self.assertIn("unified.duplicate_leak_risk", unified_ids)

        report = output.to_run_report()
        self.assertIsInstance(report, RunReport)
        self.assertTrue(output.to_json_text().startswith("{"))

    @staticmethod
    def leakage_context() -> ProfilingContext:
        y = pd.Series([0, 1] * 80)
        X = pd.DataFrame({
            "target_score": y.to_numpy(),
            "noise": np.linspace(0.0, 1.0, len(y)),
        })
        X_train = X.iloc[:100].copy()
        y_train = y.iloc[:100].copy()
        X_test = X.iloc[100:].copy()
        y_test = y.iloc[100:].copy()
        return ProfilingContext(
            X=X,
            y=y,
            model=PredictionColumnClassifier("target_score"),
            splits=DataSplits(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
            ),
        )

    def test_unified_diagnostic_reinforces_leakage_signal(self):
        config = UnifiedSuiteDiagnosticConfig(
            data_config=DataSuiteAdvancedConfig(
                include_checks=["data.derived.leakage_heuristics"],
            ),
            model_config_profile=ModelSuiteExtendedConfig(
                include_checks=[
                    "model.interpretability.permutation_importance",
                    "model.interpretability.top_features_sanity",
                ],
                perm_repeats=1,
                sample_size=None,
            ),
        )

        output = UnifiedSuiteDiagnostic(config).run(self.leakage_context())

        unified_by_id = {result.check_id: result for result in output.unified_results}
        self.assertIn("unified.leakage_suspected", unified_by_id)
        self.assertIn("unified.leakage_suspected_reinforced", unified_by_id)
        self.assertEqual(unified_by_id["unified.leakage_suspected_reinforced"].status, CheckStatus.FAIL)

    def test_unified_comparison_supports_data_only_mode(self):
        baseline = pd.DataFrame({"x": np.linspace(0.0, 1.0, 100)})
        current = pd.DataFrame({"x": np.linspace(3.0, 4.0, 100)})
        context = ProfilingContext(
            X=current,
            splits=DataSplits(X_train=baseline, X_test=current),
        )

        output = UnifiedSuiteComparison().run(context)

        self.assertEqual(output.suite_name, "unified.comparison")
        self.assertEqual(output.model_results, [])
        self.assertGreater(output.summary.total_data_checks, 0)
        self.assertIn("data_only_mode", output.metadata)


if __name__ == "__main__":
    unittest.main()
