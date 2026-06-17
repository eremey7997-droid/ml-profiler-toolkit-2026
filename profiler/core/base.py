from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from profiler.core.context import ProfilingContext
from profiler.core.types import CheckResult, CheckStatus, Severity


@runtime_checkable
class Check(Protocol):
    check_id: str
    check_name: str

    def run(self, context: ProfilingContext) -> CheckResult:
        ...


class SuiteConfig(BaseModel):
    """
    Базовый конфиг suite. Конкретные suites наследуются и добавляют пороги.
    """
    model_config = ConfigDict(extra="forbid")

    enable_heavy_checks: bool = True


@runtime_checkable
class Suite(Protocol):
    def run(self, context: ProfilingContext):
        ...


def build_check_issue_result(
    check: Check,
    *,
    status: CheckStatus,
    severity: Severity,
    message: str,
    recommendation: str = "",
    evidence: dict[str, Any] | None = None,
) -> CheckResult:
    """
    Создает результат для проверки, которая не смогла выполниться штатно.

    Принимает check и описание проблемы. Возвращает CheckResult единого формата,
    чтобы suite не прерывался из-за одной ошибки.
    """
    return CheckResult(
        check_id=getattr(check, "check_id", "unknown.check"),
        check_name=getattr(check, "check_name", "Unknown check"),
        status=status,
        severity=severity,
        metrics={},
        evidence=evidence or {},
        message=message,
        recommendation=recommendation,
        tags=tuple(getattr(check, "tags", ())) + ("execution",),
    )


def run_check_safely(check: Check, context: ProfilingContext) -> CheckResult:
    """
    Запускает одну проверку без падения всего suite.

    Принимает check и ProfilingContext. Возвращает результат проверки или
    служебный WARN/FAIL, если проверку нельзя выполнить.
    """
    try:
        return check.run(context)
    except ValueError as error:
        return build_check_issue_result(
            check,
            status=CheckStatus.WARN,
            severity=Severity.low,
            message=str(error),
            recommendation="Передайте недостающие данные в ProfilingContext или исключите проверку из suite.",
            evidence={"error_type": type(error).__name__},
        )
    except NotImplementedError as error:
        return build_check_issue_result(
            check,
            status=CheckStatus.FAIL,
            severity=Severity.high,
            message="Проверка объявлена, но пока не реализована.",
            recommendation="Завершите реализацию run() для этой проверки перед использованием в suite.",
            evidence={"error_type": type(error).__name__, "details": str(error)},
        )
    except Exception as error:
        return build_check_issue_result(
            check,
            status=CheckStatus.FAIL,
            severity=Severity.high,
            message="Проверка завершилась с ошибкой выполнения.",
            recommendation="Проверьте входные данные, конфигурацию проверки и стек ошибки.",
            evidence={"error_type": type(error).__name__, "details": str(error)},
        )


def run_checks_safely(checks: Sequence[Check], context: ProfilingContext) -> list[CheckResult]:
    """
    Запускает список проверок в заданном порядке.

    Принимает checks и ProfilingContext. Возвращает список CheckResult,
    не прерывая прогон из-за ошибки в одной проверке.
    """
    return [run_check_safely(check, context) for check in checks]
