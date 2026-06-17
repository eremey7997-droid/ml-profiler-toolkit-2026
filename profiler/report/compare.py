from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from profiler.core.types import CheckResult, CheckStatus, Severity
from profiler.report.run_report import RunReport


StatusChangeType = Literal["added", "removed", "changed", "unchanged"]


class MetricChange(BaseModel):
    """
    Изменение одной числовой метрики между двумя прогонами.

    Хранит путь метрики, старое и новое значение, абсолютную и относительную разницу.
    """
    model_config = ConfigDict(extra="forbid")

    metric_key: str
    before: Optional[float] = None
    after: Optional[float] = None
    delta: Optional[float] = None
    relative_delta: Optional[float] = None


class CheckComparison(BaseModel):
    """
    Сравнение одного check_id в двух отчетах.

    Показывает появление, исчезновение или изменение статуса, критичности и метрик.
    """
    model_config = ConfigDict(extra="forbid")

    check_id: str
    change_type: StatusChangeType

    before_status: Optional[CheckStatus] = None
    after_status: Optional[CheckStatus] = None
    before_severity: Optional[Severity] = None
    after_severity: Optional[Severity] = None

    status_changed: bool = False
    severity_changed: bool = False
    metric_changes: list[MetricChange] = Field(default_factory=list)

    before_message: str = ""
    after_message: str = ""


class ReportComparisonSummary(BaseModel):
    """
    Сводка сравнения двух отчетов.

    Считает добавленные, удаленные и измененные проверки, а также улучшения и ухудшения риска.
    """
    model_config = ConfigDict(extra="forbid")

    before_suite_name: str
    after_suite_name: str
    before_checks: int
    after_checks: int

    added_count: int = 0
    removed_count: int = 0
    changed_count: int = 0
    unchanged_count: int = 0

    status_changed_count: int = 0
    severity_changed_count: int = 0
    metric_changed_count: int = 0

    improved_count: int = 0
    regressed_count: int = 0


class ReportComparison(BaseModel):
    """
    Итог сравнения двух RunReport.

    Используется для анализа изменений между версиями данных, моделей или конфигураций.
    """
    model_config = ConfigDict(extra="forbid")

    summary: ReportComparisonSummary
    changes: list[CheckComparison] = Field(default_factory=list)

    def to_json_text(self, *, indent: int = 2) -> str:
        """Возвращает результат сравнения в формате JSON."""
        return self.model_dump_json(indent=indent)


def compare_reports(
    before: RunReport,
    after: RunReport,
    *,
    metric_keys: Optional[Sequence[str] | Mapping[str, Sequence[str]]] = None,
    metric_tolerance: float = 1e-12,
    include_unchanged: bool = False,
) -> ReportComparison:
    """
    Сравнивает два отчета профилирования.

    Принимает два RunReport и настройки сравнения метрик. Возвращает структурированный
    объект с добавленными, удаленными и измененными проверками.
    """
    before_index = _index_results(before.results)
    after_index = _index_results(after.results)
    all_check_ids = sorted(set(before_index) | set(after_index))

    comparisons: list[CheckComparison] = []
    for check_id in all_check_ids:
        before_result = before_index.get(check_id)
        after_result = after_index.get(check_id)
        comparison = _compare_check(
            check_id,
            before_result,
            after_result,
            metric_keys=metric_keys,
            metric_tolerance=metric_tolerance,
        )
        if include_unchanged or comparison.change_type != "unchanged":
            comparisons.append(comparison)

    all_comparisons = [
        _compare_check(
            check_id,
            before_index.get(check_id),
            after_index.get(check_id),
            metric_keys=metric_keys,
            metric_tolerance=metric_tolerance,
        )
        for check_id in all_check_ids
    ]

    return ReportComparison(
        summary=_build_summary(before, after, all_comparisons),
        changes=comparisons,
    )


def _index_results(results: Sequence[CheckResult]) -> dict[str, CheckResult]:
    return {result.check_id: result for result in results}


def _compare_check(
    check_id: str,
    before: Optional[CheckResult],
    after: Optional[CheckResult],
    *,
    metric_keys: Optional[Sequence[str] | Mapping[str, Sequence[str]]],
    metric_tolerance: float,
) -> CheckComparison:
    if before is None and after is None:
        raise ValueError("Нельзя сравнить проверку, отсутствующую в обоих отчетах.")

    if before is None:
        return CheckComparison(
            check_id=check_id,
            change_type="added",
            after_status=after.status if after else None,
            after_severity=after.severity if after else None,
            after_message=after.message if after else "",
        )

    if after is None:
        return CheckComparison(
            check_id=check_id,
            change_type="removed",
            before_status=before.status,
            before_severity=before.severity,
            before_message=before.message,
        )

    metric_changes = _compare_metrics(
        check_id,
        before.metrics,
        after.metrics,
        metric_keys=metric_keys,
        metric_tolerance=metric_tolerance,
    )
    status_changed = before.status != after.status
    severity_changed = before.severity != after.severity
    changed = status_changed or severity_changed or bool(metric_changes)

    return CheckComparison(
        check_id=check_id,
        change_type="changed" if changed else "unchanged",
        before_status=before.status,
        after_status=after.status,
        before_severity=before.severity,
        after_severity=after.severity,
        status_changed=status_changed,
        severity_changed=severity_changed,
        metric_changes=metric_changes,
        before_message=before.message,
        after_message=after.message,
    )


def _compare_metrics(
    check_id: str,
    before_metrics: dict[str, Any],
    after_metrics: dict[str, Any],
    *,
    metric_keys: Optional[Sequence[str] | Mapping[str, Sequence[str]]],
    metric_tolerance: float,
) -> list[MetricChange]:
    before_flat = _flatten_numeric_metrics(before_metrics)
    after_flat = _flatten_numeric_metrics(after_metrics)
    keys = _resolve_metric_keys(check_id, before_flat, after_flat, metric_keys)

    changes: list[MetricChange] = []
    for key in sorted(keys):
        before_value = before_flat.get(key)
        after_value = after_flat.get(key)
        if before_value is None and after_value is None:
            continue
        if _metric_equal(before_value, after_value, metric_tolerance):
            continue
        delta = None if before_value is None or after_value is None else after_value - before_value
        relative_delta = None
        if delta is not None and before_value not in {None, 0.0}:
            relative_delta = delta / abs(before_value)
        changes.append(MetricChange(
            metric_key=key,
            before=before_value,
            after=after_value,
            delta=delta,
            relative_delta=relative_delta,
        ))
    return changes


def _flatten_numeric_metrics(metrics: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in metrics.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flattened.update(_flatten_numeric_metrics(value, path))
        elif isinstance(value, bool):
            continue
        elif isinstance(value, (int, float)):
            flattened[path] = float(value)
    return flattened


def _resolve_metric_keys(
    check_id: str,
    before_metrics: dict[str, float],
    after_metrics: dict[str, float],
    metric_keys: Optional[Sequence[str] | Mapping[str, Sequence[str]]],
) -> set[str]:
    if metric_keys is None:
        return set(before_metrics) | set(after_metrics)
    if isinstance(metric_keys, Mapping):
        return set(metric_keys.get(check_id, metric_keys.get("*", ())))
    return set(metric_keys)


def _metric_equal(before: Optional[float], after: Optional[float], tolerance: float) -> bool:
    if before is None or after is None:
        return before is after
    return abs(before - after) <= tolerance


def _build_summary(
    before: RunReport,
    after: RunReport,
    comparisons: Sequence[CheckComparison],
) -> ReportComparisonSummary:
    return ReportComparisonSummary(
        before_suite_name=before.suite_name,
        after_suite_name=after.suite_name,
        before_checks=len(before.results),
        after_checks=len(after.results),
        added_count=sum(item.change_type == "added" for item in comparisons),
        removed_count=sum(item.change_type == "removed" for item in comparisons),
        changed_count=sum(item.change_type == "changed" for item in comparisons),
        unchanged_count=sum(item.change_type == "unchanged" for item in comparisons),
        status_changed_count=sum(item.status_changed for item in comparisons),
        severity_changed_count=sum(item.severity_changed for item in comparisons),
        metric_changed_count=sum(bool(item.metric_changes) for item in comparisons),
        improved_count=sum(_risk_direction(item) < 0 for item in comparisons),
        regressed_count=sum(_risk_direction(item) > 0 for item in comparisons),
    )


def _risk_direction(comparison: CheckComparison) -> int:
    before_score = _risk_score(comparison.before_status, comparison.before_severity)
    after_score = _risk_score(comparison.after_status, comparison.after_severity)
    if before_score is None or after_score is None:
        return 0
    return after_score - before_score


def _risk_score(status: Optional[CheckStatus], severity: Optional[Severity]) -> Optional[int]:
    if status is None or severity is None:
        return None
    status_order = {
        CheckStatus.OK: 0,
        CheckStatus.WARN: 10,
        CheckStatus.FAIL: 20,
    }
    severity_order = {
        Severity.low: 0,
        Severity.medium: 1,
        Severity.high: 2,
    }
    return status_order[status] + severity_order[severity]
