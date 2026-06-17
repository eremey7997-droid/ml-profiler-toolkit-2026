from __future__ import annotations

from profiler.core.types import CheckStatus
from profiler.report.run_report import RunReport


def render_console(report: RunReport, *, include_ok: bool = False) -> str:
    """
    Формирует текстовое представление отчета.

    Принимает RunReport. Возвращает строку для вывода в консоль или ноутбук.
    """
    summary = report.summary
    lines = [
        f"Suite: {report.suite_name}",
        f"Проверок: {summary.total_checks} | OK: {summary.ok_count} | WARN: {summary.warn_count} | FAIL: {summary.fail_count}",
    ]

    visible_results = [
        result
        for result in report.results
        if include_ok or result.status != CheckStatus.OK
    ]

    if visible_results:
        lines.append("")
        lines.append("Результаты:")
        for result in visible_results:
            lines.append(f"- [{result.status.value}] {result.check_id}: {result.message or result.check_name}")
            if result.recommendation:
                lines.append(f"  Рекомендация: {result.recommendation}")

    return "\n".join(lines)
