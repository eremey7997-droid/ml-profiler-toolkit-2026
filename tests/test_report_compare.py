from __future__ import annotations

import unittest

from profiler.core.types import CheckResult, CheckStatus, Severity
from profiler.report.compare import compare_reports
from profiler.report.run_report import RunReport


def result(
    check_id: str,
    status: CheckStatus,
    severity: Severity,
    metrics: dict | None = None,
    message: str = "",
) -> CheckResult:
    return CheckResult(
        check_id=check_id,
        check_name=check_id,
        status=status,
        severity=severity,
        metrics=metrics or {},
        message=message,
    )


class ReportCompareTest(unittest.TestCase):
    def test_compare_reports_finds_added_removed_and_changed_checks(self):
        before = RunReport.from_results(
            suite_name="before",
            results=[
                result("check.accuracy", CheckStatus.OK, Severity.low, {"score": 0.82}),
                result("check.missing", CheckStatus.WARN, Severity.medium, {"share": 0.20}),
                result("check.old", CheckStatus.FAIL, Severity.high),
            ],
        )
        after = RunReport.from_results(
            suite_name="after",
            results=[
                result("check.accuracy", CheckStatus.WARN, Severity.medium, {"score": 0.70}),
                result("check.missing", CheckStatus.OK, Severity.low, {"share": 0.05}),
                result("check.new", CheckStatus.WARN, Severity.low),
            ],
        )

        comparison = compare_reports(before, after)
        by_id = {item.check_id: item for item in comparison.changes}

        self.assertEqual(comparison.summary.added_count, 1)
        self.assertEqual(comparison.summary.removed_count, 1)
        self.assertEqual(comparison.summary.changed_count, 2)
        self.assertEqual(comparison.summary.regressed_count, 1)
        self.assertEqual(comparison.summary.improved_count, 1)

        self.assertEqual(by_id["check.new"].change_type, "added")
        self.assertEqual(by_id["check.old"].change_type, "removed")
        self.assertEqual(by_id["check.accuracy"].metric_changes[0].metric_key, "score")
        self.assertAlmostEqual(by_id["check.accuracy"].metric_changes[0].delta, -0.12)

    def test_include_unchanged_controls_output_details(self):
        before = RunReport.from_results(
            suite_name="same",
            results=[result("check.same", CheckStatus.OK, Severity.low, {"value": 1.0})],
        )
        after = RunReport.from_results(
            suite_name="same",
            results=[result("check.same", CheckStatus.OK, Severity.low, {"value": 1.0})],
        )

        compact = compare_reports(before, after)
        verbose = compare_reports(before, after, include_unchanged=True)

        self.assertEqual(compact.summary.unchanged_count, 1)
        self.assertEqual(compact.changes, [])
        self.assertEqual(len(verbose.changes), 1)
        self.assertEqual(verbose.changes[0].change_type, "unchanged")

    def test_metric_keys_limit_numeric_comparison(self):
        before = RunReport.from_results(
            suite_name="before",
            results=[result("check.metrics", CheckStatus.OK, Severity.low, {"kept": 1.0, "ignored": 1.0})],
        )
        after = RunReport.from_results(
            suite_name="after",
            results=[result("check.metrics", CheckStatus.OK, Severity.low, {"kept": 2.0, "ignored": 5.0})],
        )

        comparison = compare_reports(before, after, metric_keys={"check.metrics": ["kept"]})

        self.assertEqual(comparison.summary.metric_changed_count, 1)
        self.assertEqual(len(comparison.changes), 1)
        self.assertEqual(comparison.changes[0].metric_changes[0].metric_key, "kept")


if __name__ == "__main__":
    unittest.main()
