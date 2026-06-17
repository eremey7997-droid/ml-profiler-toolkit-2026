from __future__ import annotations

import unittest

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from profiler.core import DataSplits, ProfilingContext
from profiler.core.types import CheckStatus
from profiler.report import RunReport
from profiler.suites.model import ModelSuiteExtended, ModelSuiteExtendedConfig


class ModelSuiteExtendedTest(unittest.TestCase):
    """
    Проверяет расширенный model suite как полный сценарий.

    Отдельно фиксирует поддержку числовых имен колонок, типичную для `pd.DataFrame(X)`.
    """

    @staticmethod
    def build_context_with_integer_columns() -> ProfilingContext:
        X_raw, y_raw = make_classification(
            n_samples=240,
            n_features=6,
            n_informative=4,
            n_redundant=0,
            class_sep=2.0,
            random_state=12,
        )
        X = pd.DataFrame(X_raw)
        y = pd.Series(y_raw)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,
            stratify=y,
            random_state=12,
        )
        model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
        return ProfilingContext(
            X=X,
            y=y,
            model=model,
            splits=DataSplits(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
            ),
        )

    def test_extended_suite_runs_with_integer_column_names(self):
        context = self.build_context_with_integer_columns()
        report = ModelSuiteExtended(ModelSuiteExtendedConfig(
            cv_folds=3,
            bootstrap_runs=3,
            perm_repeats=1,
            perm_importance_top_n=5,
            sample_size=120,
        )).run(context)

        self.assertIsInstance(report, RunReport)
        self.assertEqual(report.suite_name, "model.extended")
        self.assertEqual(report.summary.total_checks, 11)
        self.assertEqual(report.summary.fail_count, 0)

        by_id = {result.check_id: result for result in report.results}
        permutation = by_id["model.interpretability.permutation_importance"]
        self.assertNotEqual(permutation.status, CheckStatus.FAIL)
        self.assertIn("top_features", context.metadata)
        self.assertTrue(context.metadata["top_features"])

    def test_extended_suite_passes_basic_quality_config(self):
        suite = ModelSuiteExtended(ModelSuiteExtendedConfig(
            enable_threshold_report=True,
            warn_if_below=0.80,
            fail_if_below=0.60,
            include_checks=[
                "model.quality.basic_metrics",
                "model.quality.threshold_report",
            ],
        ))
        checks = suite.build_checks()
        by_id = {check.check_id: check for check in checks}

        self.assertIn("model.quality.basic_metrics", by_id)
        self.assertIn("model.quality.threshold_report", by_id)
        self.assertEqual(by_id["model.quality.basic_metrics"].config.warn_if_below, 0.80)
        self.assertEqual(by_id["model.quality.basic_metrics"].config.fail_if_below, 0.60)


if __name__ == "__main__":
    unittest.main()
