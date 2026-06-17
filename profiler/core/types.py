from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CheckStatus(str, Enum):
    """
    Статус результата проверки.

    OK означает успешный проход, WARN - видимую некритичную проблему,
    FAIL - критичную проблему или ошибку выполнения проверки.
    """
    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"


class Severity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class CheckResult(BaseModel):
    """
    Единый результат любой проверки.

    Минимум:
    - check_id: стабильный идентификатор (для сравнения прогонов)
    - check_name: имя для отчета
    - status/severity: статус и критичность
    - metrics: числа/агрегаты (то, что полезно сравнивать)
    - evidence: "улики" (колонки, примеры, топ-N)
    - message/recommendation: интерпретация
    """
    model_config = ConfigDict(extra="forbid")

    check_id: str
    check_name: str

    status: CheckStatus
    severity: Severity

    metrics: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)

    message: str = ""
    recommendation: str = ""

    tags: tuple[str, ...] = ()
