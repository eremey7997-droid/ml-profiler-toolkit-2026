from __future__ import annotations

import re
import warnings
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from profiler.core.base import Check
from profiler.core.context import ProfilingContext
from profiler.core.types import CheckResult, CheckStatus, Severity


class DataBasicCheckConfig(BaseModel):
    """
    Базовый конфиг для простых проверок данных.

    Используется как общий предок для конфигов конкретных checks.
    """
    model_config = ConfigDict(extra="forbid")


class DataBasicCheck(Check):
    """
    Базовый класс для data.basic checks.

    Хранит config и собирает CheckResult в едином формате.
    """

    check_id: str = "data.basic.base"
    check_name: str = "Базовая проверка данных"
    tags: tuple[str, ...] = ("data", "basic")

    def __init__(self, config: Optional[DataBasicCheckConfig] = None):
        self.config = config or DataBasicCheckConfig()

    def _result(
        self,
        *,
        status: CheckStatus,
        severity: Severity,
        metrics: Optional[dict[str, Any]] = None,
        evidence: Optional[dict[str, Any]] = None,
        message: str = "",
        recommendation: str = "",
        tags: Optional[tuple[str, ...]] = None,
    ) -> CheckResult:
        return CheckResult(
            check_id=self.check_id,
            check_name=self.check_name,
            status=status,
            severity=severity,
            metrics=metrics or {},
            evidence=evidence or {},
            message=message,
            recommendation=recommendation,
            tags=tags or self.tags,
        )

    def run(self, context: ProfilingContext) -> CheckResult:
        raise NotImplementedError("Базовый класс не выполняет проверку напрямую.")


def _status_by_threshold(value: float, warn: float, fail: float) -> tuple[CheckStatus, Severity]:
    if value >= fail:
        return CheckStatus.FAIL, Severity.high
    if value >= warn:
        return CheckStatus.WARN, Severity.medium
    return CheckStatus.OK, Severity.low


def _validate_columns(df: pd.DataFrame, columns: Sequence[str], *, label: str = "columns") -> list[str]:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"В параметре {label} указаны отсутствующие колонки: {missing}")
    return list(columns)


def _auto_string_columns(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in df.columns
        if pd.api.types.is_object_dtype(df[column])
        or pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
    ]


def _normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).lower()


def _normalize_spacing(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip())


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if pd.isna(value):
        return None
    return value


def _sample_df(df: pd.DataFrame, sample_size: Optional[int], *, random_state: int = 42) -> pd.DataFrame:
    if sample_size is None or len(df) <= sample_size:
        return df
    return df.sample(n=sample_size, random_state=random_state)


class SchemaOverviewConfig(DataBasicCheckConfig):
    include_columns: Optional[Sequence[str]] = None
    exclude_columns: Optional[Sequence[str]] = None
    max_columns_in_evidence: int = 200


class SchemaOverviewCheck(DataBasicCheck):
    """
    Формирует паспорт датасета.

    Возвращает размер таблицы, список колонок и распределение dtype.
    """
    check_id = "data.basic.schema_overview"
    check_name = "Обзор схемы данных"

    def __init__(self, config: Optional[SchemaOverviewConfig] = None):
        super().__init__(config or SchemaOverviewConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: SchemaOverviewConfig = self.config
        df = context.X

        columns = list(df.columns)
        if cfg.include_columns is not None:
            columns = _validate_columns(df, cfg.include_columns, label="include_columns")
        if cfg.exclude_columns is not None:
            excluded = set(_validate_columns(df, cfg.exclude_columns, label="exclude_columns"))
            columns = [column for column in columns if column not in excluded]

        view = df[columns]
        dtypes_by_col = {column: str(dtype) for column, dtype in view.dtypes.items()}
        dtypes_count = {str(key): int(value) for key, value in view.dtypes.astype(str).value_counts().items()}
        evidence_columns = columns[: cfg.max_columns_in_evidence]

        if len(df) == 0 or len(columns) == 0:
            status, severity = CheckStatus.FAIL, Severity.high
            message = "Датасет пустой или после фильтрации не осталось колонок."
            recommendation = "Проверьте источник данных и настройки include/exclude колонок."
        else:
            status, severity = CheckStatus.OK, Severity.low
            message = "Схема данных успешно собрана."
            recommendation = ""

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "n_rows": int(len(df)),
                "n_cols": int(len(columns)),
                "dtypes_count": dtypes_count,
            },
            evidence={
                "columns": evidence_columns,
                "dtypes_by_col": {column: dtypes_by_col[column] for column in evidence_columns},
                "columns_truncated": len(columns) > len(evidence_columns),
            },
            message=message,
            recommendation=recommendation,
        )


class MissingValuesConfig(DataBasicCheckConfig):
    warn_threshold: float = 0.05
    fail_threshold: float = 0.20
    treat_empty_as_missing: bool = True
    sentinels: tuple[str, ...] = ("null", "none", "na", "n/a", "-")


class MissingValuesCheck(DataBasicCheck):
    """
    Проверяет пропуски в таблице.

    Учитывает NaN, пустые строки и строковые заглушки при включенной настройке.
    """
    check_id = "data.basic.missing_values"
    check_name = "Пропущенные значения"

    def __init__(self, config: Optional[MissingValuesConfig] = None):
        super().__init__(config or MissingValuesConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: MissingValuesConfig = self.config
        df = context.X
        n_rows = len(df)
        n_cells = int(df.shape[0] * df.shape[1])

        missing_mask = df.isna().copy()
        sentinels = {item.strip().lower() for item in cfg.sentinels}

        if cfg.treat_empty_as_missing:
            for column in _auto_string_columns(df):
                text = df[column].astype("string").str.strip().str.lower()
                string_missing = (text == "") | text.isin(sentinels)
                missing_mask[column] = missing_mask[column] | string_missing.fillna(False)

        missing_count_by_col = missing_mask.sum(axis=0).astype(int)
        missing_share_by_col = {
            column: (float(count) / n_rows if n_rows else 0.0)
            for column, count in missing_count_by_col.items()
        }
        overall_share = float(missing_mask.to_numpy().sum()) / n_cells if n_cells else 0.0

        cols_over_warn = sum(value >= cfg.warn_threshold for value in missing_share_by_col.values())
        cols_over_fail = sum(value >= cfg.fail_threshold for value in missing_share_by_col.values())
        worst_share = max(missing_share_by_col.values(), default=0.0)
        status, severity = _status_by_threshold(worst_share, cfg.warn_threshold, cfg.fail_threshold)

        top_missing = sorted(
            (
                {"name": column, "missing_share": share, "missing_count": int(missing_count_by_col[column])}
                for column, share in missing_share_by_col.items()
                if share > 0
            ),
            key=lambda item: item["missing_share"],
            reverse=True,
        )[:20]

        if status == CheckStatus.OK:
            message = "Критичных пропусков не обнаружено."
            recommendation = ""
        else:
            message = "Обнаружены колонки с заметной долей пропусков."
            recommendation = "Проверьте причины пропусков и выберите стратегию обработки до обучения модели."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "missing_share_overall": overall_share,
                "missing_share_by_col": missing_share_by_col,
                "cols_over_warn": int(cols_over_warn),
                "cols_over_fail": int(cols_over_fail),
            },
            evidence={
                "top_missing_cols": top_missing,
                "sentinels_used": sorted(sentinels),
                "treat_empty_as_missing": cfg.treat_empty_as_missing,
            },
            message=message,
            recommendation=recommendation,
        )


class DuplicateRowsConfig(DataBasicCheckConfig):
    subset: Optional[Sequence[str]] = None
    warn_threshold: float = 0.01
    fail_threshold: float = 0.05
    keep: str = "first"


class DuplicateRowsCheck(DataBasicCheck):
    """
    Проверяет полные или частичные дубликаты строк.

    Использует все колонки или subset из конфига.
    """
    check_id = "data.basic.duplicate_rows"
    check_name = "Дубликаты строк"

    def __init__(self, config: Optional[DuplicateRowsConfig] = None):
        super().__init__(config or DuplicateRowsConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: DuplicateRowsConfig = self.config
        df = context.X
        subset = _validate_columns(df, cfg.subset, label="subset") if cfg.subset else None

        duplicate_mask = df.duplicated(subset=subset, keep=cfg.keep)
        duplicate_count = int(duplicate_mask.sum())
        duplicate_share = duplicate_count / len(df) if len(df) else 0.0
        status, severity = _status_by_threshold(duplicate_share, cfg.warn_threshold, cfg.fail_threshold)

        if status == CheckStatus.OK:
            message = "Значимых дубликатов строк не обнаружено."
            recommendation = ""
        else:
            message = "Обнаружены повторяющиеся строки."
            recommendation = "Проверьте источник дублей и удалите лишние повторы до обучения модели."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "duplicate_rows_count": duplicate_count,
                "duplicate_rows_share": duplicate_share,
            },
            evidence={
                "subset": subset,
                "example_duplicate_indices": [int(index) for index in df.index[duplicate_mask][:20]],
                "keep": cfg.keep,
            },
            message=message,
            recommendation=recommendation,
        )


class DuplicateKeysConfig(DataBasicCheckConfig):
    key_columns: Sequence[str] = Field(min_length=1)
    warn_threshold: float = 0.0
    fail_threshold: float = 0.01
    max_keys_in_evidence: int = 20


class DuplicateKeysCheck(DataBasicCheck):
    """
    Проверяет уникальность пользовательского ключа.

    Используется для идентификаторов и составных ключей.
    """
    check_id = "data.basic.duplicate_keys"
    check_name = "Дубликаты ключей"

    def __init__(self, config: DuplicateKeysConfig):
        super().__init__(config)

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: DuplicateKeysConfig = self.config
        df = context.X
        key_columns = _validate_columns(df, cfg.key_columns, label="key_columns")

        duplicate_mask = df.duplicated(subset=key_columns, keep=False)
        duplicate_rows_count = int(duplicate_mask.sum())
        duplicate_rows_share = duplicate_rows_count / len(df) if len(df) else 0.0
        grouped = df.loc[duplicate_mask].groupby(key_columns, dropna=False).size().sort_values(ascending=False)

        if duplicate_rows_share >= cfg.fail_threshold:
            status, severity = CheckStatus.FAIL, Severity.high
        elif duplicate_rows_share > cfg.warn_threshold:
            status, severity = CheckStatus.WARN, Severity.medium
        else:
            status, severity = CheckStatus.OK, Severity.low

        top_keys = []
        for key, count in grouped.head(cfg.max_keys_in_evidence).items():
            key_tuple = key if isinstance(key, tuple) else (key,)
            top_keys.append({
                "key": {column: _jsonable(value) for column, value in zip(key_columns, key_tuple)},
                "count": int(count),
            })

        if status == CheckStatus.OK:
            message = "Дубликатов ключей не обнаружено."
            recommendation = ""
        else:
            message = "Обнаружены неуникальные значения ключа."
            recommendation = "Проверьте ключевые колонки и исключите пересечения объектов между выборками."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "duplicate_key_rows_count": duplicate_rows_count,
                "duplicate_key_rows_share": duplicate_rows_share,
                "duplicated_keys_count": int(len(grouped)),
            },
            evidence={
                "key_columns": key_columns,
                "top_duplicated_keys": top_keys,
            },
            message=message,
            recommendation=recommendation,
        )


class TypeConsistencyConfig(DataBasicCheckConfig):
    expected_schema: Optional[dict[str, str]] = None
    parse_dates: Optional[Sequence[str]] = None
    try_coerce_numeric: bool = True
    warn_threshold: float = 0.01
    fail_threshold: float = 0.05
    max_examples_per_col: int = 5


class TypeConsistencyCheck(DataBasicCheck):
    """
    Проверяет согласованность типов и парсинга.

    Работает с ожидаемой схемой, датами и строковыми колонками с числовыми значениями.
    """
    check_id = "data.basic.type_consistency"
    check_name = "Согласованность типов"

    def __init__(self, config: Optional[TypeConsistencyConfig] = None):
        super().__init__(config or TypeConsistencyConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: TypeConsistencyConfig = self.config
        df = context.X
        issues: dict[str, float] = {}
        examples: dict[str, list[Any]] = {}
        schema_mismatches: dict[str, dict[str, str | None]] = {}

        if cfg.expected_schema:
            for column, expected in cfg.expected_schema.items():
                if column not in df.columns:
                    schema_mismatches[column] = {"expected": expected, "actual": None}
                    continue
                actual = str(df[column].dtype)
                if actual.lower() != expected.lower() and expected.lower() not in actual.lower():
                    schema_mismatches[column] = {"expected": expected, "actual": actual}

        date_columns = _validate_columns(df, cfg.parse_dates, label="parse_dates") if cfg.parse_dates else []
        for column in date_columns:
            source = df[column].dropna()
            if source.empty:
                continue
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Could not infer format.*", category=UserWarning)
                parsed = pd.to_datetime(source, errors="coerce")
            bad_mask = parsed.isna()
            fail_share = float(bad_mask.mean())
            if fail_share > 0:
                issues[column] = fail_share
                examples[column] = [_jsonable(value) for value in source[bad_mask].head(cfg.max_examples_per_col)]

        if cfg.try_coerce_numeric:
            for column in _auto_string_columns(df):
                if column in date_columns:
                    continue
                source = df[column].dropna().astype("string").str.strip()
                source = source[source != ""]
                if source.empty:
                    continue
                coerced = pd.to_numeric(source, errors="coerce")
                parseable_share = float(coerced.notna().mean())
                fail_share = float(coerced.isna().mean())
                if 0 < parseable_share < 1 and parseable_share >= 0.20:
                    issues[column] = max(issues.get(column, 0.0), fail_share)
                    examples[column] = [_jsonable(value) for value in source[coerced.isna()].head(cfg.max_examples_per_col)]

        worst_issue = max(issues.values(), default=0.0)
        status, severity = _status_by_threshold(worst_issue, cfg.warn_threshold, cfg.fail_threshold)
        if schema_mismatches and status == CheckStatus.OK:
            status, severity = CheckStatus.WARN, Severity.medium

        if status == CheckStatus.OK:
            message = "Проблем согласованности типов не обнаружено."
            recommendation = ""
        else:
            message = "Обнаружены возможные проблемы типов или парсинга значений."
            recommendation = "Проверьте схему данных и приведите проблемные колонки к ожидаемым типам."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "schema_mismatches_count": int(len(schema_mismatches)),
                "coercion_fail_share_by_col": issues,
                "columns_with_issues_count": int(len(set(issues) | set(schema_mismatches))),
            },
            evidence={
                "columns_with_issues": sorted(set(issues) | set(schema_mismatches)),
                "examples_bad_values_by_col": examples,
                "schema_mismatches": schema_mismatches,
                "expected_schema": cfg.expected_schema,
            },
            message=message,
            recommendation=recommendation,
        )


class FormatInconsistencyConfig(DataBasicCheckConfig):
    columns: Optional[Sequence[str]] = None
    sample_size: int = 5000

    warn_if_patterns_gt: int = 2
    fail_if_patterns_gt: int = 5

    warn_if_dirty_share_gt: float = 0.05
    fail_if_dirty_share_gt: float = 0.20

    max_examples_per_col: int = 5


class FormatInconsistencyCheck(DataBasicCheck):
    """
    Проверяет неоднородность строковых форматов.

    Ищет лишние пробелы, различия регистра и варианты, схлопывающиеся нормализацией.
    """
    check_id = "data.basic.format_inconsistency"
    check_name = "Неоднородность форматов"

    def __init__(self, config: Optional[FormatInconsistencyConfig] = None):
        super().__init__(config or FormatInconsistencyConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: FormatInconsistencyConfig = self.config
        df = _sample_df(context.X, cfg.sample_size)
        columns = _validate_columns(df, cfg.columns, label="columns") if cfg.columns else _auto_string_columns(df)

        dirty_share_by_col: dict[str, float] = {}
        patterns_count_by_col: dict[str, int] = {}
        examples_by_col: dict[str, list[dict[str, Any]]] = {}

        for column in columns:
            source = df[column].dropna()
            if source.empty:
                dirty_share_by_col[column] = 0.0
                patterns_count_by_col[column] = 0
                continue

            raw = source.astype(str)
            cleaned = raw.map(_normalize_spacing)
            normalized = raw.map(_normalize_text)
            dirty_mask = raw != cleaned
            dirty_share_by_col[column] = float(dirty_mask.mean())

            variants = pd.DataFrame({"raw": raw, "normalized": normalized})
            variant_counts = variants.groupby("normalized")["raw"].nunique(dropna=True)
            patterns_count_by_col[column] = int((variant_counts > 1).sum())

            examples = []
            dirty_examples = pd.DataFrame({"raw": raw, "normalized": cleaned}).loc[dirty_mask].drop_duplicates()
            for raw_value, normalized_value in dirty_examples.head(cfg.max_examples_per_col).itertuples(index=False):
                examples.append({"raw": raw_value, "normalized": normalized_value})
            examples_by_col[column] = examples

        flagged = [
            column
            for column in columns
            if dirty_share_by_col[column] >= cfg.warn_if_dirty_share_gt
            or patterns_count_by_col[column] > cfg.warn_if_patterns_gt
        ]
        failed = [
            column
            for column in columns
            if dirty_share_by_col[column] >= cfg.fail_if_dirty_share_gt
            or patterns_count_by_col[column] > cfg.fail_if_patterns_gt
        ]

        if failed:
            status, severity = CheckStatus.FAIL, Severity.high
        elif flagged:
            status, severity = CheckStatus.WARN, Severity.medium
        else:
            status, severity = CheckStatus.OK, Severity.low

        top_cols = sorted(
            (
                {
                    "name": column,
                    "dirty_share": dirty_share_by_col[column],
                    "patterns_count": patterns_count_by_col[column],
                }
                for column in flagged
            ),
            key=lambda item: (item["dirty_share"], item["patterns_count"]),
            reverse=True,
        )[:20]

        if status == CheckStatus.OK:
            message = "Заметной неоднородности строковых форматов не обнаружено."
            recommendation = ""
        else:
            message = "Обнаружены строковые значения, требующие нормализации."
            recommendation = "Нормализуйте регистр, пробелы и варианты написания категориальных значений."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "dirty_share_by_col": dirty_share_by_col,
                "patterns_count_by_col": patterns_count_by_col,
                "columns_flagged_count": int(len(flagged)),
            },
            evidence={
                "top_inconsistent_cols": top_cols,
                "normalization_examples_by_col": {column: value for column, value in examples_by_col.items() if value},
                "columns_checked": columns,
            },
            message=message,
            recommendation=recommendation,
        )


class Rule(BaseModel):
    """
    Простое доменное правило для проверки колонки.

    Поддерживает range, min, max, in_set и not_in_set.
    """
    model_config = ConfigDict(extra="forbid")

    column: str
    kind: str = Field(description="range|min|max|in_set|not_in_set")

    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Optional[Sequence[Any]] = None

    allow_nulls: bool = True
    name: Optional[str] = None


class LogicalInconsistencyConfig(DataBasicCheckConfig):
    rules: Sequence[Rule] = Field(default_factory=list)
    warn_threshold: float = 0.001
    fail_threshold: float = 0.01
    max_examples: int = 10


class LogicalInconsistencyCheck(DataBasicCheck):
    """
    Проверяет простые логические правила.

    Возвращает долю нарушений и примеры строк, которые не проходят правила.
    """
    check_id = "data.basic.logical_inconsistency"
    check_name = "Логическая неконсистентность"

    def __init__(self, config: Optional[LogicalInconsistencyConfig] = None):
        super().__init__(config or LogicalInconsistencyConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: LogicalInconsistencyConfig = self.config
        df = context.X

        if not cfg.rules:
            return self._result(
                status=CheckStatus.OK,
                severity=Severity.low,
                metrics={"violations_count": 0, "violations_share": 0.0, "violations_by_rule": {}},
                evidence={"rules": [], "example_violations": []},
                message="Логические правила не заданы.",
            )

        violations_by_rule: dict[str, int] = {}
        examples: list[dict[str, Any]] = []
        missing_rules: list[str] = []
        valid_rules = 0

        for idx, rule in enumerate(cfg.rules):
            rule_name = rule.name or f"{rule.column}:{rule.kind}:{idx}"
            if rule.column not in df.columns:
                missing_rules.append(rule_name)
                continue

            valid_rules += 1
            series = df[rule.column]
            null_mask = series.isna()
            violation = pd.Series(False, index=df.index)

            if not rule.allow_nulls:
                violation = violation | null_mask

            comparable = series[~null_mask]
            if rule.kind in {"range", "min", "max"}:
                numeric = pd.to_numeric(comparable, errors="coerce")
                local_violation = numeric.isna()
                if rule.kind in {"range", "min"} and rule.min_value is not None:
                    local_violation = local_violation | (numeric < rule.min_value)
                if rule.kind in {"range", "max"} and rule.max_value is not None:
                    local_violation = local_violation | (numeric > rule.max_value)
                violation.loc[comparable.index] = local_violation
            elif rule.kind == "in_set":
                allowed = set(rule.allowed_values or [])
                violation.loc[comparable.index] = ~comparable.isin(allowed)
            elif rule.kind == "not_in_set":
                forbidden = set(rule.allowed_values or [])
                violation.loc[comparable.index] = comparable.isin(forbidden)
            else:
                raise ValueError(f"Неизвестный тип логического правила: {rule.kind}")

            count = int(violation.sum())
            violations_by_rule[rule_name] = count

            if count and len(examples) < cfg.max_examples:
                for row_index, value in series[violation].head(cfg.max_examples - len(examples)).items():
                    examples.append({
                        "index": _jsonable(row_index),
                        "rule": rule_name,
                        "column": rule.column,
                        "value": _jsonable(value),
                    })

        total_violations = int(sum(violations_by_rule.values()))
        denominator = len(df) * max(valid_rules, 1)
        violations_share = total_violations / denominator if denominator else 0.0
        status, severity = _status_by_threshold(violations_share, cfg.warn_threshold, cfg.fail_threshold)

        if missing_rules and status == CheckStatus.OK:
            status, severity = CheckStatus.WARN, Severity.low

        if status == CheckStatus.OK:
            message = "Нарушений логических правил не обнаружено."
            recommendation = ""
        else:
            message = "Обнаружены нарушения логических правил или некорректные правила."
            recommendation = "Проверьте строки-нарушители и уточните доменные ограничения."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "violations_count": total_violations,
                "violations_share": violations_share,
                "violations_by_rule": violations_by_rule,
            },
            evidence={
                "rules": [rule.model_dump(mode="json") for rule in cfg.rules],
                "missing_rules": missing_rules,
                "example_violations": examples,
            },
            message=message,
            recommendation=recommendation,
        )


class DescriptiveStatsSanityConfig(DataBasicCheckConfig):
    numeric_columns: Optional[Sequence[str]] = None
    warn_on_zero_variance: bool = True
    warn_zero_variance_share_gt: float = 0.05
    sample_size: Optional[int] = None

    max_cols_in_evidence: int = 50


class DescriptiveStatsSanityCheck(DataBasicCheck):
    """
    Собирает базовую статистику числовых признаков.

    Дополнительно отмечает константные числовые колонки.
    """
    check_id = "data.basic.descriptive_stats_sanity"
    check_name = "Базовая числовая статистика"

    def __init__(self, config: Optional[DescriptiveStatsSanityConfig] = None):
        super().__init__(config or DescriptiveStatsSanityConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: DescriptiveStatsSanityConfig = self.config
        df = _sample_df(context.X, cfg.sample_size)
        columns = _validate_columns(df, cfg.numeric_columns, label="numeric_columns") if cfg.numeric_columns else list(df.select_dtypes(include=[np.number]).columns)

        stats_by_col: dict[str, dict[str, float | None]] = {}
        zero_variance_cols: list[str] = []

        for column in columns:
            series = pd.to_numeric(df[column], errors="coerce").dropna()
            if series.empty:
                stats_by_col[column] = {"min": None, "max": None, "mean": None, "std": None, "q05": None, "q50": None, "q95": None}
                continue
            stats_by_col[column] = {
                "min": float(series.min()),
                "max": float(series.max()),
                "mean": float(series.mean()),
                "std": float(series.std(ddof=0)),
                "q05": float(series.quantile(0.05)),
                "q50": float(series.quantile(0.50)),
                "q95": float(series.quantile(0.95)),
            }
            if series.nunique(dropna=True) <= 1:
                zero_variance_cols.append(column)

        numeric_count = len(columns)
        zero_share = len(zero_variance_cols) / numeric_count if numeric_count else 0.0

        if cfg.warn_on_zero_variance and zero_share > cfg.warn_zero_variance_share_gt:
            status, severity = CheckStatus.WARN, Severity.medium
            message = "Обнаружены константные числовые признаки."
            recommendation = "Проверьте необходимость константных признаков и исключите их перед обучением."
        else:
            status, severity = CheckStatus.OK, Severity.low
            message = "Базовая числовая статистика собрана."
            recommendation = ""

        evidence_cols = columns[: cfg.max_cols_in_evidence]
        return self._result(
            status=status,
            severity=severity,
            metrics={
                "zero_variance_cols_count": int(len(zero_variance_cols)),
                "zero_variance_cols_share": zero_share,
                "numeric_cols_count": int(numeric_count),
            },
            evidence={
                "stats_by_col": {column: stats_by_col[column] for column in evidence_cols},
                "zero_variance_cols": zero_variance_cols,
                "numeric_columns_truncated": len(columns) > len(evidence_cols),
            },
            message=message,
            recommendation=recommendation,
        )


class CategoricalCardinalityConfig(DataBasicCheckConfig):
    categorical_columns: Optional[Sequence[str]] = None
    warn_unique_ratio_gt: float = 0.50
    fail_unique_ratio_gt: float = 0.90
    min_non_missing_to_flag: int = 20
    top_k: int = 10
    sample_size: Optional[int] = None


class CategoricalCardinalityCheck(DataBasicCheck):
    """
    Проверяет кардинальность категориальных признаков.

    Находит колонки с высокой долей уникальных значений.
    """
    check_id = "data.basic.categorical_cardinality"
    check_name = "Кардинальность категорий"

    def __init__(self, config: Optional[CategoricalCardinalityConfig] = None):
        super().__init__(config or CategoricalCardinalityConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: CategoricalCardinalityConfig = self.config
        df = _sample_df(context.X, cfg.sample_size)
        columns = _validate_columns(df, cfg.categorical_columns, label="categorical_columns") if cfg.categorical_columns else _auto_string_columns(df)

        unique_count_by_col: dict[str, int] = {}
        unique_ratio_by_col: dict[str, float] = {}
        non_missing_count_by_col: dict[str, int] = {}
        top_values_by_col: dict[str, list[dict[str, Any]]] = {}

        for column in columns:
            series = df[column].dropna()
            n_non_missing = len(series)
            unique_count = int(series.nunique(dropna=True))
            unique_ratio = unique_count / n_non_missing if n_non_missing else 0.0
            non_missing_count_by_col[column] = int(n_non_missing)
            unique_count_by_col[column] = unique_count
            unique_ratio_by_col[column] = unique_ratio

            counts = series.value_counts(dropna=True).head(cfg.top_k)
            top_values_by_col[column] = [
                {"value": _jsonable(value), "share": float(count / n_non_missing) if n_non_missing else 0.0, "count": int(count)}
                for value, count in counts.items()
            ]

        suspicious = [
            column
            for column, ratio in unique_ratio_by_col.items()
            if non_missing_count_by_col[column] >= cfg.min_non_missing_to_flag
            and ratio >= cfg.warn_unique_ratio_gt
        ]
        failed = [
            column
            for column, ratio in unique_ratio_by_col.items()
            if non_missing_count_by_col[column] >= cfg.min_non_missing_to_flag
            and ratio >= cfg.fail_unique_ratio_gt
        ]

        if failed:
            status, severity = CheckStatus.FAIL, Severity.high
        elif suspicious:
            status, severity = CheckStatus.WARN, Severity.medium
        else:
            status, severity = CheckStatus.OK, Severity.low

        if status == CheckStatus.OK:
            message = "Подозрительно высокой кардинальности категорий не обнаружено."
            recommendation = ""
        else:
            message = "Обнаружены категориальные признаки с высокой долей уникальных значений."
            recommendation = "Проверьте, не являются ли эти признаки идентификаторами или слишком разреженными категориями."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "unique_count_by_col": unique_count_by_col,
                "unique_ratio_by_col": unique_ratio_by_col,
                "non_missing_count_by_col": non_missing_count_by_col,
                "suspicious_cols_count": int(len(suspicious)),
            },
            evidence={
                "top_values_by_col": top_values_by_col,
                "suspicious_cols": suspicious,
            },
            message=message,
            recommendation=recommendation,
        )


DEFAULT_DATA_BASIC_CHECKS: tuple[type[DataBasicCheck], ...] = (
    SchemaOverviewCheck,
    MissingValuesCheck,
    DuplicateRowsCheck,
    TypeConsistencyCheck,
    FormatInconsistencyCheck,
    LogicalInconsistencyCheck,
    DescriptiveStatsSanityCheck,
    CategoricalCardinalityCheck,
)
