from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from profiler.core import DataSplits, ProfilingContext
from profiler.report import RunReport
from profiler.checks.data import Rule
from profiler.suites.data import DataSuiteAdvanced, DataSuiteAdvancedConfig, DataSuiteBasic, DataSuiteDrift


class DataSuitesTest(unittest.TestCase):
    """
    Проверяет data suites как готовые сценарии запуска.

    Тесты фиксируют состав отчетов и отсутствие падений на чистом контролируемом наборе.
    """

    @staticmethod
    def build_context() -> ProfilingContext:
        rng = np.random.default_rng(42)
        X = pd.DataFrame({
            "num_a": np.linspace(0.0, 1.0, 240),
            "num_b": rng.uniform(0.0, 1.0, 240),
            "num_c": rng.uniform(0.0, 1.0, 240),
            "segment": ["A", "B", "C", "D"] * 60,
        })
        y_values = np.array([0, 1] * 120)
        rng.shuffle(y_values)
        y = pd.Series(y_values)
        return ProfilingContext(
            X=X,
            y=y,
            splits=DataSplits(X_train=X.iloc[:120].copy(), X_test=X.iloc[:120].copy()),
        )

    def test_data_basic_suite(self):
        report = DataSuiteBasic().run(self.build_context())

        self.assertIsInstance(report, RunReport)
        self.assertEqual(report.suite_name, "data.basic")
        self.assertEqual(report.summary.total_checks, 7)
        self.assertEqual(report.summary.fail_count, 0)

    def test_data_advanced_suite(self):
        report = DataSuiteAdvanced().run(self.build_context())

        self.assertIsInstance(report, RunReport)
        self.assertEqual(report.suite_name, "data.advanced")
        self.assertEqual(report.summary.total_checks, 12)
        self.assertEqual(report.summary.fail_count, 0)

    def test_data_advanced_suite_passes_basic_key_columns_and_rules(self):
        context = ProfilingContext(X=pd.DataFrame({
            "id": [1, 1, 2],
            "value": [10, 20, 30],
        }))
        report = DataSuiteAdvanced(DataSuiteAdvancedConfig(
            key_columns=["id"],
            rules=[Rule(column="value", kind="min", min_value=0)],
            include_checks=[
                "data.basic.duplicate_keys",
                "data.basic.logical_inconsistency",
            ],
        )).run(context)

        self.assertEqual(
            {result.check_id for result in report.results},
            {"data.basic.duplicate_keys", "data.basic.logical_inconsistency"},
        )

    def test_data_drift_suite(self):
        report = DataSuiteDrift().run(self.build_context())

        self.assertIsInstance(report, RunReport)
        self.assertEqual(report.suite_name, "data.drift")
        self.assertEqual(report.summary.total_checks, 3)
        self.assertEqual(report.summary.fail_count, 0)


if __name__ == "__main__":
    unittest.main()
