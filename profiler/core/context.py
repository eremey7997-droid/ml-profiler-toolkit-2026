from __future__ import annotations

from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class DataSplits(BaseModel):
    """
    Минимальная структура разбиений для model-checks и сравнительных проверок.

    Поля опциональны: suites сами решают, что требовать.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    X_train: Optional[pd.DataFrame] = None
    y_train: Optional[pd.Series] = None
    X_test: Optional[pd.DataFrame] = None
    y_test: Optional[pd.Series] = None

    X_valid: Optional[pd.DataFrame] = None
    y_valid: Optional[pd.Series] = None


class ProfilingContext(BaseModel):
    """
    Единый вход для любой проверки (data/model/unified).

    Спецификация (минимум):
    - X обязателен для data-checks
    - y/model/splits опциональны и требуются только конкретными checks/suites
    - metadata произвольная, попадает в RunReport и JSON

    Принцип:
    - все зависимости проверки должны приходить через context
    - проверки не делают print и не строят отчет, только возвращают CheckResult
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    X: pd.DataFrame
    y: Optional[pd.Series] = None
    model: Optional[Any] = None
    splits: Optional[DataSplits] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def require_y(self) -> pd.Series:
        """
        Возвращает целевую переменную.

        Нужен проверкам, которые не могут работать без `y`.
        """
        if self.y is None:
            raise ValueError("Для этой проверки требуется ProfilingContext.y, но целевая переменная не передана")
        return self.y

    def require_model(self) -> Any:
        """
        Возвращает модель из контекста.

        Нужен model-checks, которые используют обученную модель.
        """
        if self.model is None:
            raise ValueError("Для этой проверки требуется ProfilingContext.model, но модель не передана")
        return self.model

    def require_splits(self) -> DataSplits:
        """
        Возвращает разбиения данных.

        Нужен проверкам, сравнивающим train/test/valid выборки.
        """
        if self.splits is None:
            raise ValueError("Для этой проверки требуется ProfilingContext.splits, но разбиения не переданы")
        return self.splits
