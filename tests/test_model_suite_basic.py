from __future__ import annotations

import unittest

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from profiler.core import DataSplits, ProfilingContext
from profiler.core.types import CheckStatus
from profiler.report import RunReport
from profiler.suites.model import ModelSuiteBasic, ModelSuiteBasicConfig


class ModelSuiteBasicTest(unittest.TestCase):
    """
    Проверяет сценарий ModelSuiteBasic целиком.

    Тесты валидируют состав checks, статусы, фильтрацию и устойчивость к неполному контексту.
    """

    @staticmethod
    def build_good_context() -> ProfilingContext:
        X, y = make_classification(
            n_samples=300,
            n_features=6,
            n_informative=4,
            n_redundant=0,
            class_sep=2.0,
            flip_y=0.01,
            random_state=10,
        )
        X = pd.DataFrame(X)
        y = pd.Series(y)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,
            stratify=y,
            random_state=10,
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

    def test_default_suite_returns_four_quality_checks(self):
        context = self.build_good_context()
        config = ModelSuiteBasicConfig(
            key_metric="accuracy",
            warn_if_below=0.70,
            fail_if_below=0.55,
        )

        report = ModelSuiteBasic(config).run(context)

        self.assertIsInstance(report, RunReport)
        self.assertEqual(report.suite_name, "model.basic")
        self.assertEqual(report.summary.total_checks, 4)
        self.assertEqual(report.summary.fail_count, 0)
        self.assertEqual([result.status for result in report.results], [CheckStatus.OK] * 4)
        self.assertEqual(
            [result.check_id for result in report.results],
            [
                "model.quality.basic_metrics",
                "model.quality.train_vs_test_gap",
                "model.quality.baseline_comparison",
                "model.quality.prediction_sanity",
            ],
        )

    def test_threshold_report_can_be_enabled(self):
        context = self.build_good_context()
        config = ModelSuiteBasicConfig(
            key_metric="accuracy",
            warn_if_below=0.70,
            fail_if_below=0.55,
            enable_threshold_report=True,
        )

        report = ModelSuiteBasic(config).run(context)

        self.assertEqual(report.summary.total_checks, 5)
        self.assertEqual(report.summary.fail_count, 0)
        self.assertIn("model.quality.threshold_report", [result.check_id for result in report.results])
        self.assertTrue(report.to_json_text().startswith("{"))

    def test_include_and_exclude_checks(self):
        context = self.build_good_context()

        include_report = ModelSuiteBasic(ModelSuiteBasicConfig(
            include_checks=["model.quality.basic_metrics"],
            key_metric="accuracy",
        )).run(context)
        self.assertEqual(include_report.summary.total_checks, 1)
        self.assertEqual(include_report.results[0].check_id, "model.quality.basic_metrics")

        exclude_report = ModelSuiteBasic(ModelSuiteBasicConfig(
            exclude_checks=["model.quality.prediction_sanity"],
            key_metric="accuracy",
        )).run(context)
        self.assertEqual(exclude_report.summary.total_checks, 3)
        self.assertNotIn("model.quality.prediction_sanity", [result.check_id for result in exclude_report.results])

    def test_missing_model_does_not_break_suite(self):
        context = self.build_good_context()
        context_without_model = ProfilingContext(
            X=context.X,
            y=context.y,
            model=None,
            splits=context.splits,
        )

        report = ModelSuiteBasic(ModelSuiteBasicConfig(key_metric="accuracy")).run(context_without_model)

        self.assertEqual(report.summary.total_checks, 4)
        self.assertEqual(report.summary.ok_count, 0)
        self.assertEqual(report.summary.warn_count, 4)
        self.assertEqual(report.summary.fail_count, 0)
        self.assertTrue(all("модель" in result.message.lower() for result in report.results))


if __name__ == "__main__":
    unittest.main()
