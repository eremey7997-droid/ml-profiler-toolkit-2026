from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from profiler.core.types import CheckResult, CheckStatus, Severity
from profiler.report.render_html import render_html, save_report_html
from profiler.report.run_report import RunReport


class RenderHtmlTest(unittest.TestCase):
    def test_render_html_contains_summary_and_relation(self):
        report = RunReport.from_results(
            suite_name="unified.demo",
            results=[
                CheckResult(
                    check_id="data.derived.target_imbalance",
                    check_name="Дисбаланс target",
                    status=CheckStatus.WARN,
                    severity=Severity.medium,
                    metrics={"majority_share": 0.92},
                    message="Есть дисбаланс классов.",
                ),
                CheckResult(
                    check_id="unified.imbalance_metric_misleading",
                    check_name="Симптом модели связан с дисбалансом",
                    status=CheckStatus.WARN,
                    severity=Severity.high,
                    message="Дисбаланс вероятно объясняет проблему модели.",
                    recommendation="Проверьте class weights и threshold.",
                    evidence={
                        "diagnostic_relation": {
                            "relation_type": "data_issue_probably_explains_model_symptom",
                            "model_symptom": "Плохой recall меньшинства.",
                            "likely_cause": "Дисбаланс классов/target.",
                            "confidence": "high",
                            "data_check_ids": ["data.derived.target_imbalance"],
                            "model_check_ids": ["model.quality.basic_metrics"],
                            "why": "Модель может оптимизироваться под большинство.",
                            "validation_steps": ["Проверить recall по классам."],
                        },
                        "rule_facts": {
                            "column_intersections": [
                                {"matched_columns": ["income"]}
                            ]
                        },
                    },
                ),
                CheckResult(
                    check_id="model.quality.basic_metrics",
                    check_name="Базовые метрики",
                    status=CheckStatus.OK,
                    severity=Severity.low,
                    message="<script>alert(1)</script>",
                ),
            ],
        )

        html = render_html(report)

        self.assertIn("<!doctype html>", html)
        self.assertIn("Диагностические связи", html)
        self.assertIn("Дисбаланс классов/target.", html)
        self.assertIn("income", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", render_html(report, include_ok=True))

    def test_save_report_html_writes_file(self):
        report = RunReport.from_results(
            suite_name="demo",
            results=[
                CheckResult(
                    check_id="check.warn",
                    check_name="Проверка",
                    status=CheckStatus.WARN,
                    severity=Severity.medium,
                    message="Найден риск.",
                )
            ],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = save_report_html(report, Path(tmp_dir) / "report.html")
            self.assertTrue(path.exists())
            self.assertIn("ML Profiler Toolkit", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
