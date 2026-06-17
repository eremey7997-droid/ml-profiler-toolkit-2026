from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field

from profiler.core.types import CheckResult, CheckStatus, Severity


class RunSummary(BaseModel):
    """
    Краткая сводка по результатам прогона.

    Хранит счетчики статусов, критичности и список главных рисков.
    """
    model_config = ConfigDict(extra="forbid")

    total_checks: int = 0
    ok_count: int = 0
    warn_count: int = 0
    fail_count: int = 0

    severity_low_count: int = 0
    severity_medium_count: int = 0
    severity_high_count: int = 0

    top_risks: list[str] = Field(default_factory=list)


class RunReport(BaseModel):
    """
    Единый отчет о запуске suite.

    Содержит имя сценария, результаты проверок, сводку и метаданные.
    """
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "0.1.0"
    suite_name: str
    suite_version: str = "0.1.0"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    results: list[CheckResult] = Field(default_factory=list)
    summary: RunSummary = Field(default_factory=RunSummary)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_results(
        cls,
        *,
        suite_name: str,
        results: Sequence[CheckResult],
        suite_version: str = "0.1.0",
        metadata: dict[str, Any] | None = None,
    ) -> "RunReport":
        """
        Собирает отчет из результатов проверок.

        Принимает имя suite, список CheckResult и метаданные. Возвращает RunReport
        с рассчитанной сводкой.
        """
        result_list = list(results)
        return cls(
            suite_name=suite_name,
            suite_version=suite_version,
            results=result_list,
            summary=build_run_summary(result_list),
            metadata=metadata or {},
        )

    def to_json_text(self, *, indent: int = 2) -> str:
        """
        Возвращает отчет в виде JSON-строки.

        Используется для сохранения отчета и быстрых проверок в ноутбуке.
        """
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=indent)


def build_run_summary(results: Sequence[CheckResult]) -> RunSummary:
    """
    Строит сводку по списку результатов.

    Принимает CheckResult-объекты. Возвращает счетчики и главные WARN/FAIL риски.
    """
    result_list = list(results)

    top_risks = [
        f"{result.check_id}: {result.message or result.check_name}"
        for result in result_list
        if result.status in {CheckStatus.WARN, CheckStatus.FAIL}
    ][:10]

    return RunSummary(
        total_checks=len(result_list),
        ok_count=sum(result.status == CheckStatus.OK for result in result_list),
        warn_count=sum(result.status == CheckStatus.WARN for result in result_list),
        fail_count=sum(result.status == CheckStatus.FAIL for result in result_list),
        severity_low_count=sum(result.severity == Severity.low for result in result_list),
        severity_medium_count=sum(result.severity == Severity.medium for result in result_list),
        severity_high_count=sum(result.severity == Severity.high for result in result_list),
        top_risks=top_risks,
    )
