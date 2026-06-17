from __future__ import annotations

import unittest


class PublicApiTest(unittest.TestCase):
    def test_common_imports_are_available(self):
        from profiler import (
            DataSuiteBasic,
            ProfilingContext,
            RunReport,
            UnifiedSuiteQuick,
            compare_reports,
            render_console,
            render_html,
        )
        from profiler.checks.data import MissingValuesCheck, OutliersUnivariateCheck
        from profiler.checks.model import BasicMetricsCheck, CVStabilityCheck
        from profiler.report import ReportComparison

        self.assertIsNotNone(ProfilingContext)
        self.assertIsNotNone(RunReport)
        self.assertIsNotNone(DataSuiteBasic)
        self.assertIsNotNone(UnifiedSuiteQuick)
        self.assertIsNotNone(compare_reports)
        self.assertIsNotNone(render_console)
        self.assertIsNotNone(render_html)
        self.assertIsNotNone(MissingValuesCheck)
        self.assertIsNotNone(OutliersUnivariateCheck)
        self.assertIsNotNone(BasicMetricsCheck)
        self.assertIsNotNone(CVStabilityCheck)
        self.assertIsNotNone(ReportComparison)


if __name__ == "__main__":
    unittest.main()
