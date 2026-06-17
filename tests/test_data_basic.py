from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from profiler.checks.data.basic import (
    CategoricalCardinalityCheck,
    CategoricalCardinalityConfig,
    DescriptiveStatsSanityCheck,
    DescriptiveStatsSanityConfig,
    DuplicateKeysCheck,
    DuplicateKeysConfig,
    DuplicateRowsCheck,
    DuplicateRowsConfig,
    FormatInconsistencyCheck,
    FormatInconsistencyConfig,
    LogicalInconsistencyCheck,
    LogicalInconsistencyConfig,
    MissingValuesCheck,
    MissingValuesConfig,
    Rule,
    SchemaOverviewCheck,
    SchemaOverviewConfig,
    TypeConsistencyCheck,
    TypeConsistencyConfig,
)
from profiler.core import ProfilingContext
from profiler.core.types import CheckStatus


class DataBasicChecksTest(unittest.TestCase):
    """
    Проверяет data.basic checks на чистых, проблемных и пограничных данных.

    Сценарии задают внешние свойства датасета без привязки к внутренним деталям реализации.
    """

    @staticmethod
    def context(df: pd.DataFrame) -> ProfilingContext:
        return ProfilingContext(X=df)

    def assert_status(self, check, df: pd.DataFrame, expected: CheckStatus):
        result = check.run(self.context(df))
        self.assertEqual(result.status, expected, result.model_dump_json(indent=2))
        return result

    def test_schema_overview(self):
        check = SchemaOverviewCheck()

        self.assert_status(check, pd.DataFrame({"age": [20, 30], "city": ["A", "B"]}), CheckStatus.OK)
        self.assert_status(check, pd.DataFrame(), CheckStatus.FAIL)

        filtered_check = SchemaOverviewCheck(SchemaOverviewConfig(exclude_columns=["age"]))
        result = self.assert_status(filtered_check, pd.DataFrame({"age": [20], "city": ["A"]}), CheckStatus.OK)
        self.assertEqual(result.metrics["n_cols"], 1)

    def test_missing_values(self):
        check = MissingValuesCheck(MissingValuesConfig(warn_threshold=0.20, fail_threshold=0.50))

        self.assert_status(check, pd.DataFrame({"x": list(range(10))}), CheckStatus.OK)
        self.assert_status(check, pd.DataFrame({"x": [1, None, None, None, None, None, None, 8, 9, 10]}), CheckStatus.FAIL)
        result = self.assert_status(check, pd.DataFrame({"x": [1, None, None, None, 5, 6, 7, 8, 9, 10]}), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["missing_share_by_col"]["x"], 0.30)

    def test_duplicate_rows(self):
        check = DuplicateRowsCheck(DuplicateRowsConfig(warn_threshold=0.10, fail_threshold=0.30))

        self.assert_status(check, pd.DataFrame({"x": range(10), "y": range(10)}), CheckStatus.OK)
        self.assert_status(check, pd.DataFrame({"x": [1] * 10, "y": [2] * 10}), CheckStatus.FAIL)
        result = self.assert_status(check, pd.DataFrame({"x": [1, 1, 2, 3, 4, 5, 6, 7, 8, 9]}), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["duplicate_rows_share"], 0.10)

    def test_duplicate_keys(self):
        check = DuplicateKeysCheck(DuplicateKeysConfig(
            key_columns=["id"],
            warn_threshold=0.0,
            fail_threshold=0.30,
        ))

        self.assert_status(check, pd.DataFrame({"id": range(10), "value": range(10)}), CheckStatus.OK)
        self.assert_status(check, pd.DataFrame({"id": [1, 1, 1, 1, 2, 3], "value": range(6)}), CheckStatus.FAIL)
        result = self.assert_status(check, pd.DataFrame({"id": [1, 1, 2, 3, 4, 5, 6, 7, 8, 9]}), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["duplicate_key_rows_share"], 0.20)

    def test_type_consistency(self):
        good = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "amount": ["10", "20"]})
        bad = pd.DataFrame({"date": ["2024-99-99", "2024-01-02", "2024-99-99", "2024-99-99"], "amount": ["10", "20", "30", "40"]})
        edge = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "amount": [10, 20]})

        check = TypeConsistencyCheck(TypeConsistencyConfig(
            parse_dates=["date"],
            warn_threshold=0.20,
            fail_threshold=0.50,
        ))
        self.assert_status(check, good, CheckStatus.OK)
        self.assert_status(check, bad, CheckStatus.FAIL)

        schema_check = TypeConsistencyCheck(TypeConsistencyConfig(expected_schema={"amount": "object"}))
        result = self.assert_status(schema_check, edge, CheckStatus.WARN)
        self.assertEqual(result.metrics["schema_mismatches_count"], 1)

    def test_format_inconsistency(self):
        check = FormatInconsistencyCheck(FormatInconsistencyConfig(
            columns=["city"],
            warn_if_dirty_share_gt=0.20,
            fail_if_dirty_share_gt=0.60,
            warn_if_patterns_gt=10,
            fail_if_patterns_gt=20,
        ))

        self.assert_status(check, pd.DataFrame({"city": ["Moscow", "Kazan", "Omsk", "Tula"]}), CheckStatus.OK)
        self.assert_status(check, pd.DataFrame({"city": [" Moscow", "Kazan ", " Omsk ", " Tula "]}), CheckStatus.FAIL)
        result = self.assert_status(check, pd.DataFrame({"city": ["Moscow ", "Kazan", "Omsk", "Tula"]}), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["dirty_share_by_col"]["city"], 0.25)

    def test_logical_inconsistency(self):
        rule = Rule(column="age", kind="range", min_value=0, max_value=100)
        check = LogicalInconsistencyCheck(LogicalInconsistencyConfig(
            rules=[rule],
            warn_threshold=0.10,
            fail_threshold=0.50,
        ))

        self.assert_status(check, pd.DataFrame({"age": [20, 30, 40, 50, 60]}), CheckStatus.OK)
        self.assert_status(check, pd.DataFrame({"age": [-1, -2, -3, -4, -5, -6, 20, 30, 40, 50]}), CheckStatus.FAIL)
        result = self.assert_status(check, pd.DataFrame({"age": [-1, -2, 20, 30, 40, 50, 60, 70, 80, 90]}), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["violations_share"], 0.20)

    def test_descriptive_stats_sanity(self):
        check = DescriptiveStatsSanityCheck(DescriptiveStatsSanityConfig(warn_zero_variance_share_gt=0.40))

        self.assert_status(check, pd.DataFrame({"x": np.arange(10), "y": np.arange(10) * 2}), CheckStatus.OK)
        result = self.assert_status(check, pd.DataFrame({"x": [1] * 10, "y": np.arange(10)}), CheckStatus.WARN)
        self.assertEqual(result.metrics["zero_variance_cols_count"], 1)

    def test_categorical_cardinality(self):
        check = CategoricalCardinalityCheck(CategoricalCardinalityConfig(
            warn_unique_ratio_gt=0.50,
            fail_unique_ratio_gt=0.90,
            min_non_missing_to_flag=20,
        ))

        self.assert_status(check, pd.DataFrame({"segment": ["A", "B", "C"] * 10}), CheckStatus.OK)
        self.assert_status(check, pd.DataFrame({"user_id": [f"user_{idx}" for idx in range(30)]}), CheckStatus.FAIL)

        values = [f"code_{idx}" for idx in range(18)] + ["shared"] * 12
        result = self.assert_status(check, pd.DataFrame({"code": values}), CheckStatus.WARN)
        self.assertAlmostEqual(result.metrics["unique_ratio_by_col"]["code"], 19 / 30)


if __name__ == "__main__":
    unittest.main()
