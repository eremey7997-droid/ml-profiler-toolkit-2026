from __future__ import annotations

from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy.stats import chi2_contingency, ks_2samp

from profiler.core.base import Check
from profiler.core.context import ProfilingContext
from profiler.core.types import CheckResult, CheckStatus, Severity


class DataDerivedCheckConfig(BaseModel):
    """
    Базовый конфиг для производных проверок данных.

    Используется как общий предок для статистических checks.
    """
    model_config = ConfigDict(extra="forbid")


class DataDerivedCheck(Check):
    """
    Базовый класс для data.derived checks.

    Хранит config и собирает CheckResult в едином формате.
    """

    check_id: str = "data.derived.base"
    check_name: str = "Производная проверка данных"
    tags: tuple[str, ...] = ("data", "derived")

    def __init__(self, config: Optional[DataDerivedCheckConfig] = None):
        self.config = config or DataDerivedCheckConfig()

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

    def _not_applicable(self, message: str, recommendation: str = "") -> CheckResult:
        return self._result(
            status=CheckStatus.WARN,
            severity=Severity.low,
            metrics={},
            evidence={},
            message=message,
            recommendation=recommendation,
        )

    def run(self, context: ProfilingContext) -> CheckResult:
        raise NotImplementedError("Базовый класс не выполняет проверку напрямую.")


def _status_by_threshold(value: float, warn: float, fail: float) -> tuple[CheckStatus, Severity]:
    if value >= fail:
        return CheckStatus.FAIL, Severity.high
    if value >= warn:
        return CheckStatus.WARN, Severity.medium
    return CheckStatus.OK, Severity.low


def _status_by_counts(warn_count: int, fail_count: int) -> tuple[CheckStatus, Severity]:
    if fail_count > 0:
        return CheckStatus.FAIL, Severity.high
    if warn_count > 0:
        return CheckStatus.WARN, Severity.medium
    return CheckStatus.OK, Severity.low


def _validate_columns(df: pd.DataFrame, columns: Sequence[str], *, label: str = "columns") -> list[str]:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"В параметре {label} указаны отсутствующие колонки: {missing}")
    return list(columns)


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in df.columns
        if pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_bool_dtype(df[column])
    ]


def _categorical_columns(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in df.columns
        if pd.api.types.is_object_dtype(df[column])
        or pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(df[column])
    ]


def _sample_df(df: pd.DataFrame, sample_size: Optional[int], *, random_state: int = 42) -> pd.DataFrame:
    if sample_size is None or len(df) <= sample_size:
        return df
    return df.sample(n=sample_size, random_state=random_state)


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


def _get_comparison_frames(context: ProfilingContext) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str]:
    if context.splits and context.splits.X_train is not None and context.splits.X_test is not None:
        return context.splits.X_train, context.splits.X_test, "train_vs_test"

    baseline = context.metadata.get("baseline_df")
    current = context.metadata.get("current_df", context.X)
    if isinstance(baseline, pd.DataFrame) and isinstance(current, pd.DataFrame):
        return baseline, current, "baseline_vs_current"

    return None, None, "not_available"


def _psi_from_counts(expected: np.ndarray, actual: np.ndarray) -> float:
    eps = 1e-6
    expected_pct = expected / max(expected.sum(), eps)
    actual_pct = actual / max(actual.sum(), eps)
    expected_pct = np.clip(expected_pct, eps, None)
    actual_pct = np.clip(actual_pct, eps, None)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def _numeric_psi(expected: pd.Series, actual: pd.Series, n_bins: int) -> float:
    expected = pd.to_numeric(expected, errors="coerce").dropna()
    actual = pd.to_numeric(actual, errors="coerce").dropna()
    if expected.empty or actual.empty or expected.nunique() <= 1:
        return 0.0

    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        edges = np.linspace(float(expected.min()), float(expected.max()), min(n_bins + 1, expected.nunique() + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    expected_counts, _ = np.histogram(expected, bins=edges)
    actual_counts, _ = np.histogram(actual, bins=edges)
    return _psi_from_counts(expected_counts.astype(float), actual_counts.astype(float))


def _categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    expected_counts = expected.astype("string").fillna("<NA>").value_counts()
    actual_counts = actual.astype("string").fillna("<NA>").value_counts()
    categories = sorted(set(expected_counts.index) | set(actual_counts.index))
    expected_arr = np.array([expected_counts.get(category, 0) for category in categories], dtype=float)
    actual_arr = np.array([actual_counts.get(category, 0) for category in categories], dtype=float)
    return _psi_from_counts(expected_arr, actual_arr)


def _is_classification_target(y: pd.Series) -> bool:
    non_missing = y.dropna()
    if non_missing.empty:
        return True
    if pd.api.types.is_bool_dtype(non_missing) or pd.api.types.is_object_dtype(non_missing) or isinstance(non_missing.dtype, pd.CategoricalDtype):
        return True
    unique_count = non_missing.nunique()
    return unique_count <= max(20, int(len(non_missing) * 0.05))


def _is_binary_numeric(series: pd.Series) -> bool:
    non_missing = pd.to_numeric(series, errors="coerce").dropna()
    if non_missing.empty:
        return False
    unique_values = set(non_missing.unique().tolist())
    return len(unique_values) <= 2 and unique_values.issubset({0, 1, 0.0, 1.0})


class OutliersUnivariateConfig(DataDerivedCheckConfig):
    numeric_columns: Optional[Sequence[str]] = None
    method: Literal["iqr", "zscore"] = "iqr"

    iqr_k: float = 1.5
    zscore_threshold: float = 3.0

    warn_outlier_share: float = 0.01
    fail_outlier_share: float = 0.05

    sample_size: Optional[int] = 200_000
    top_n: int = 20
    skip_binary: bool = True


class OutliersUnivariateCheck(DataDerivedCheck):
    """
    Ищет выбросы в числовых признаках.

    Поддерживает IQR и z-score, возвращает долю выбросов по колонкам.
    """
    check_id = "data.derived.outliers_univariate"
    check_name = "Выбросы в числовых признаках"

    def __init__(self, config: Optional[OutliersUnivariateConfig] = None):
        super().__init__(config or OutliersUnivariateConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: OutliersUnivariateConfig = self.config
        df = _sample_df(context.X, cfg.sample_size)
        columns = _validate_columns(df, cfg.numeric_columns, label="numeric_columns") if cfg.numeric_columns else _numeric_columns(df)

        outlier_share_by_col: dict[str, float] = {}
        thresholds_by_col: dict[str, dict[str, float]] = {}
        skipped_binary_cols: list[str] = []

        for column in columns:
            series = pd.to_numeric(df[column], errors="coerce").dropna()
            if cfg.skip_binary and _is_binary_numeric(series):
                outlier_share_by_col[column] = 0.0
                skipped_binary_cols.append(column)
                continue
            if series.empty or series.nunique() <= 1:
                outlier_share_by_col[column] = 0.0
                continue

            if cfg.method == "iqr":
                q1 = float(series.quantile(0.25))
                q3 = float(series.quantile(0.75))
                iqr = q3 - q1
                lower = q1 - cfg.iqr_k * iqr
                upper = q3 + cfg.iqr_k * iqr
                mask = (series < lower) | (series > upper)
                thresholds_by_col[column] = {"lower": lower, "upper": upper}
            else:
                mean = float(series.mean())
                std = float(series.std(ddof=0))
                if std == 0:
                    mask = pd.Series(False, index=series.index)
                else:
                    mask = ((series - mean).abs() / std) > cfg.zscore_threshold
                thresholds_by_col[column] = {"zscore_threshold": cfg.zscore_threshold}

            outlier_share_by_col[column] = float(mask.mean()) if len(mask) else 0.0

        cols_over_warn = sum(value >= cfg.warn_outlier_share for value in outlier_share_by_col.values())
        cols_over_fail = sum(value >= cfg.fail_outlier_share for value in outlier_share_by_col.values())
        status, severity = _status_by_counts(cols_over_warn, cols_over_fail)

        top_cols = sorted(
            (
                {"name": column, "outlier_share": share, "method": cfg.method}
                for column, share in outlier_share_by_col.items()
                if share > 0
            ),
            key=lambda item: item["outlier_share"],
            reverse=True,
        )[: cfg.top_n]

        message = "Значимых выбросов не обнаружено." if status == CheckStatus.OK else "Обнаружены признаки с заметной долей выбросов."
        recommendation = "" if status == CheckStatus.OK else "Проверьте природу выбросов и решите, являются ли они ошибками данных или редкими реальными наблюдениями."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "outlier_share_by_col": outlier_share_by_col,
                "cols_over_warn": int(cols_over_warn),
                "cols_over_fail": int(cols_over_fail),
            },
            evidence={
                "top_outlier_cols": top_cols,
                "thresholds_used": thresholds_by_col,
                "method": cfg.method,
                "skipped_binary_cols": skipped_binary_cols,
            },
            message=message,
            recommendation=recommendation,
        )


class CorrelationPairsConfig(DataDerivedCheckConfig):
    numeric_columns: Optional[Sequence[str]] = None
    method: Literal["pearson", "spearman"] = "pearson"

    abs_threshold_warn: float = 0.80
    abs_threshold_fail: float = 0.95

    max_pairs_in_evidence: int = 50
    sample_size: Optional[int] = 200_000


class CorrelationPairsCheck(DataDerivedCheck):
    """
    Ищет сильно коррелирующие пары числовых признаков.

    Возвращает пары с максимальным абсолютным коэффициентом корреляции.
    """
    check_id = "data.derived.correlation_pairs"
    check_name = "Корреляции между признаками"

    def __init__(self, config: Optional[CorrelationPairsConfig] = None):
        super().__init__(config or CorrelationPairsConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: CorrelationPairsConfig = self.config
        df = _sample_df(context.X, cfg.sample_size)
        columns = _validate_columns(df, cfg.numeric_columns, label="numeric_columns") if cfg.numeric_columns else _numeric_columns(df)

        if len(columns) < 2:
            return self._result(
                status=CheckStatus.OK,
                severity=Severity.low,
                metrics={"strong_pairs_count_warn": 0, "strong_pairs_count_fail": 0, "max_abs_corr": 0.0},
                evidence={"top_pairs": [], "method": cfg.method},
                message="Недостаточно числовых признаков для корреляционного анализа.",
            )

        corr = df[columns].corr(method=cfg.method).abs()
        pairs: list[dict[str, Any]] = []
        for i, col_a in enumerate(columns):
            for col_b in columns[i + 1:]:
                value = corr.loc[col_a, col_b]
                if pd.notna(value):
                    pairs.append({"col_a": col_a, "col_b": col_b, "corr": float(value)})

        strong_warn = [pair for pair in pairs if pair["corr"] >= cfg.abs_threshold_warn]
        strong_fail = [pair for pair in pairs if pair["corr"] >= cfg.abs_threshold_fail]
        status, severity = _status_by_counts(len(strong_warn), len(strong_fail))
        top_pairs = sorted(strong_warn, key=lambda item: item["corr"], reverse=True)[: cfg.max_pairs_in_evidence]

        message = "Сильных корреляций между признаками не обнаружено." if status == CheckStatus.OK else "Обнаружены сильно коррелирующие числовые признаки."
        recommendation = "" if status == CheckStatus.OK else "Проверьте мультиколлинеарность и необходимость одновременного использования найденных признаков."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "strong_pairs_count_warn": int(len(strong_warn)),
                "strong_pairs_count_fail": int(len(strong_fail)),
                "max_abs_corr": max((pair["corr"] for pair in pairs), default=0.0),
            },
            evidence={"top_pairs": top_pairs, "method": cfg.method},
            message=message,
            recommendation=recommendation,
        )


class MulticollinearityVIFConfig(DataDerivedCheckConfig):
    numeric_columns: Optional[Sequence[str]] = None
    max_features: int = 50

    warn_vif: float = 5.0
    fail_vif: float = 10.0

    sample_size: Optional[int] = 100_000
    top_n: int = 20


class MulticollinearityVIFCheck(DataDerivedCheck):
    """
    Оценивает мультиколлинеарность через VIF.

    Использует числовые признаки, медианную импутацию и линейную регрессию через numpy.
    """
    check_id = "data.derived.multicollinearity_vif"
    check_name = "Мультиколлинеарность (VIF)"

    def __init__(self, config: Optional[MulticollinearityVIFConfig] = None):
        super().__init__(config or MulticollinearityVIFConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: MulticollinearityVIFConfig = self.config
        df = _sample_df(context.X, cfg.sample_size)
        columns = _validate_columns(df, cfg.numeric_columns, label="numeric_columns") if cfg.numeric_columns else _numeric_columns(df)
        columns = columns[: cfg.max_features]

        if len(columns) < 2:
            return self._result(
                status=CheckStatus.OK,
                severity=Severity.low,
                metrics={"cols_over_warn": 0, "cols_over_fail": 0, "max_vif": 0.0},
                evidence={"top_vif": [], "note": "Недостаточно числовых признаков для VIF."},
                message="Недостаточно числовых признаков для VIF.",
            )

        matrix_df = df[columns].apply(pd.to_numeric, errors="coerce")
        matrix_df = matrix_df.fillna(matrix_df.median(numeric_only=True)).dropna(axis=1)
        matrix_df = matrix_df.loc[:, matrix_df.nunique(dropna=True) > 1]
        columns = list(matrix_df.columns)

        if len(columns) < 2:
            return self._result(
                status=CheckStatus.OK,
                severity=Severity.low,
                metrics={"cols_over_warn": 0, "cols_over_fail": 0, "max_vif": 0.0},
                evidence={"top_vif": [], "note": "После очистки осталось меньше двух признаков."},
                message="Недостаточно пригодных признаков для VIF.",
            )

        matrix = matrix_df.to_numpy(dtype=float)
        vif_by_col: dict[str, float] = {}
        for idx, column in enumerate(columns):
            y = matrix[:, idx]
            x = np.delete(matrix, idx, axis=1)
            x = np.column_stack([np.ones(len(x)), x])
            coef, *_ = np.linalg.lstsq(x, y, rcond=None)
            pred = x @ coef
            ss_res = float(np.sum((y - pred) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            vif_by_col[column] = float(1.0 / max(1.0 - min(r2, 0.999999), 1e-6))

        cols_over_warn = sum(value >= cfg.warn_vif for value in vif_by_col.values())
        cols_over_fail = sum(value >= cfg.fail_vif for value in vif_by_col.values())
        status, severity = _status_by_counts(cols_over_warn, cols_over_fail)
        top_vif = [
            {"name": column, "vif": value}
            for column, value in sorted(vif_by_col.items(), key=lambda item: item[1], reverse=True)[: cfg.top_n]
        ]

        message = "Критичной мультиколлинеарности по VIF не обнаружено." if status == CheckStatus.OK else "Обнаружены признаки с высоким VIF."
        recommendation = "" if status == CheckStatus.OK else "Проверьте избыточные признаки и рассмотрите отбор или объединение коррелирующих переменных."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "cols_over_warn": int(cols_over_warn),
                "cols_over_fail": int(cols_over_fail),
                "max_vif": max(vif_by_col.values(), default=0.0),
            },
            evidence={"top_vif": top_vif},
            message=message,
            recommendation=recommendation,
        )


class TargetImbalanceConfig(DataDerivedCheckConfig):
    task: Literal["auto", "classification", "regression"] = "auto"

    warn_min_class_share: float = 0.05
    fail_min_class_share: float = 0.01

    warn_max_min_ratio: float = 10.0
    fail_max_min_ratio: float = 50.0

    top_k: int = 20


class TargetImbalanceCheck(DataDerivedCheck):
    """
    Анализирует распределение целевой переменной.

    Для классификации ищет дисбаланс классов, для регрессии возвращает статистику.
    """
    check_id = "data.derived.target_imbalance"
    check_name = "Дисбаланс целевой переменной"

    def __init__(self, config: Optional[TargetImbalanceConfig] = None):
        super().__init__(config or TargetImbalanceConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: TargetImbalanceConfig = self.config
        if context.y is None:
            return self._not_applicable(
                "Для анализа дисбаланса требуется целевая переменная y.",
                "Передайте y в ProfilingContext или исключите проверку из suite.",
            )

        y = context.y.dropna()
        if y.empty:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={"n_target": 0},
                evidence={},
                message="Целевая переменная пуста после удаления пропусков.",
                recommendation="Проверьте разметку данных.",
            )

        task = cfg.task
        if task == "auto":
            task = "classification" if _is_classification_target(y) else "regression"

        if task == "regression":
            stats = {
                "target_min": float(y.min()),
                "target_max": float(y.max()),
                "target_mean": float(y.mean()),
                "target_std": float(y.std(ddof=0)),
                "target_q05": float(y.quantile(0.05)),
                "target_q50": float(y.quantile(0.50)),
                "target_q95": float(y.quantile(0.95)),
            }
            return self._result(
                status=CheckStatus.OK,
                severity=Severity.low,
                metrics={"task_resolved": task, **stats},
                evidence={},
                message="Для регрессионной цели собрана базовая статистика распределения.",
            )

        counts = y.value_counts(dropna=True)
        shares = counts / counts.sum()
        min_share = float(shares.min())
        max_min_ratio = float(counts.max() / max(counts.min(), 1))

        fail = min_share <= cfg.fail_min_class_share or max_min_ratio >= cfg.fail_max_min_ratio
        warn = min_share <= cfg.warn_min_class_share or max_min_ratio >= cfg.warn_max_min_ratio
        if fail:
            status, severity = CheckStatus.FAIL, Severity.high
        elif warn:
            status, severity = CheckStatus.WARN, Severity.medium
        else:
            status, severity = CheckStatus.OK, Severity.low

        class_distribution = [
            {"class": _jsonable(label), "count": int(count), "share": float(shares.loc[label])}
            for label, count in counts.head(cfg.top_k).items()
        ]

        message = "Критичного дисбаланса классов не обнаружено." if status == CheckStatus.OK else "Обнаружен дисбаланс классов целевой переменной."
        recommendation = "" if status == CheckStatus.OK else "Используйте стратифицированные разбиения и метрики, устойчивые к дисбалансу."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "task_resolved": task,
                "classes_count": int(len(counts)),
                "min_class_share": min_share,
                "max_min_ratio": max_min_ratio,
            },
            evidence={"class_distribution": class_distribution},
            message=message,
            recommendation=recommendation,
        )


class NumericDriftConfig(DataDerivedCheckConfig):
    numeric_columns: Optional[Sequence[str]] = None
    method: Literal["psi", "ks"] = "psi"

    warn_threshold: float = 0.10
    fail_threshold: float = 0.25

    n_bins: int = 10
    sample_size: Optional[int] = 200_000

    require_splits: bool = True
    top_n: int = 20


class NumericDriftCheck(DataDerivedCheck):
    """
    Сравнивает распределения числовых признаков.

    Использует train/test splits или baseline/current из metadata.
    """
    check_id = "data.derived.drift_numeric"
    check_name = "Дрейф числовых признаков"

    def __init__(self, config: Optional[NumericDriftConfig] = None):
        super().__init__(config or NumericDriftConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: NumericDriftConfig = self.config
        baseline, current, compared_groups = _get_comparison_frames(context)
        if baseline is None or current is None:
            if cfg.require_splits:
                return self._not_applicable(
                    "Для проверки числового drift нужны splits или baseline_df/current_df в metadata.",
                    "Передайте DataSplits с X_train и X_test.",
                )
            return self._result(
                status=CheckStatus.OK,
                severity=Severity.low,
                metrics={"drift_score_by_col": {}, "cols_over_warn": 0, "cols_over_fail": 0, "max_drift_score": 0.0},
                evidence={"top_drift_cols": [], "compared_groups": compared_groups},
                message="Данные для сравнения распределений не переданы.",
            )

        baseline = _sample_df(baseline, cfg.sample_size)
        current = _sample_df(current, cfg.sample_size)
        common = [column for column in baseline.columns if column in current.columns]
        columns = _validate_columns(baseline[common], cfg.numeric_columns, label="numeric_columns") if cfg.numeric_columns else [
            column for column in common if column in _numeric_columns(baseline) and column in _numeric_columns(current)
        ]

        warn_threshold = cfg.warn_threshold if cfg.warn_threshold > 0 else 0.10
        fail_threshold = cfg.fail_threshold if cfg.fail_threshold > 0 else 0.25
        score_by_col: dict[str, float] = {}
        for column in columns:
            expected = pd.to_numeric(baseline[column], errors="coerce").dropna()
            actual = pd.to_numeric(current[column], errors="coerce").dropna()
            if expected.empty or actual.empty:
                score_by_col[column] = 0.0
            elif cfg.method == "psi":
                score_by_col[column] = _numeric_psi(expected, actual, cfg.n_bins)
            else:
                score_by_col[column] = float(ks_2samp(expected, actual).statistic)

        cols_over_warn = sum(value >= warn_threshold for value in score_by_col.values())
        cols_over_fail = sum(value >= fail_threshold for value in score_by_col.values())
        status, severity = _status_by_counts(cols_over_warn, cols_over_fail)
        top_cols = sorted(
            ({"name": column, "score": score} for column, score in score_by_col.items() if score >= warn_threshold),
            key=lambda item: item["score"],
            reverse=True,
        )[: cfg.top_n]

        message = "Значимого drift числовых признаков не обнаружено." if status == CheckStatus.OK else "Обнаружен сдвиг распределений числовых признаков."
        recommendation = "" if status == CheckStatus.OK else "Проверьте стабильность источников данных и влияние сдвига на качество модели."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "drift_score_by_col": score_by_col,
                "cols_over_warn": int(cols_over_warn),
                "cols_over_fail": int(cols_over_fail),
                "max_drift_score": max(score_by_col.values(), default=0.0),
            },
            evidence={
                "top_drift_cols": top_cols,
                "compared_groups": compared_groups,
                "method": cfg.method,
            },
            message=message,
            recommendation=recommendation,
        )


class CategoricalDriftConfig(DataDerivedCheckConfig):
    categorical_columns: Optional[Sequence[str]] = None
    method: Literal["chi2", "psi_cat"] = "chi2"

    warn_p_value_lt: float = 0.05
    fail_p_value_lt: float = 0.01

    warn_psi_gt: float = 0.10
    fail_psi_gt: float = 0.25

    min_count_per_category: int = 30
    sample_size: Optional[int] = 200_000
    require_splits: bool = True

    top_n: int = 20


class CategoricalDriftCheck(DataDerivedCheck):
    """
    Сравнивает распределения категориальных признаков.

    Поддерживает chi-square, p-value и категориальный PSI.
    """
    check_id = "data.derived.drift_categorical"
    check_name = "Дрейф категориальных признаков"

    def __init__(self, config: Optional[CategoricalDriftConfig] = None):
        super().__init__(config or CategoricalDriftConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: CategoricalDriftConfig = self.config
        baseline, current, compared_groups = _get_comparison_frames(context)
        if baseline is None or current is None:
            if cfg.require_splits:
                return self._not_applicable(
                    "Для проверки категориального drift нужны splits или baseline_df/current_df в metadata.",
                    "Передайте DataSplits с X_train и X_test.",
                )
            return self._result(
                status=CheckStatus.OK,
                severity=Severity.low,
                metrics={"drift_score_by_col": {}, "cols_over_warn": 0, "cols_over_fail": 0},
                evidence={"top_drift_cols": [], "compared_groups": compared_groups},
                message="Данные для сравнения распределений не переданы.",
            )

        baseline = _sample_df(baseline, cfg.sample_size)
        current = _sample_df(current, cfg.sample_size)
        common = [column for column in baseline.columns if column in current.columns]
        columns = _validate_columns(baseline[common], cfg.categorical_columns, label="categorical_columns") if cfg.categorical_columns else [
            column for column in common if column in _categorical_columns(baseline) or column in _categorical_columns(current)
        ]

        score_by_col: dict[str, float] = {}
        warn_cols: list[str] = []
        fail_cols: list[str] = []

        for column in columns:
            if cfg.method == "psi_cat":
                score = _categorical_psi(baseline[column], current[column])
                score_by_col[column] = score
                if score >= cfg.fail_psi_gt:
                    fail_cols.append(column)
                elif score >= cfg.warn_psi_gt:
                    warn_cols.append(column)
            else:
                left = baseline[column].astype("string").fillna("<NA>")
                right = current[column].astype("string").fillna("<NA>")
                categories = sorted(set(left) | set(right))
                left_counts = left.value_counts()
                right_counts = right.value_counts()
                kept = [
                    category
                    for category in categories
                    if left_counts.get(category, 0) + right_counts.get(category, 0) >= cfg.min_count_per_category
                ]
                if len(kept) < 2:
                    score_by_col[column] = 1.0
                    continue
                table = np.array([
                    [left_counts.get(category, 0) for category in kept],
                    [right_counts.get(category, 0) for category in kept],
                ])
                try:
                    _, p_value, _, _ = chi2_contingency(table)
                except ValueError:
                    p_value = 1.0
                score_by_col[column] = float(p_value)
                if p_value <= cfg.fail_p_value_lt:
                    fail_cols.append(column)
                elif p_value <= cfg.warn_p_value_lt:
                    warn_cols.append(column)

        status, severity = _status_by_counts(len(warn_cols), len(fail_cols))
        if cfg.method == "psi_cat":
            top_cols = sorted(
                ({"name": column, "score": score_by_col[column]} for column in set(warn_cols + fail_cols)),
                key=lambda item: item["score"],
                reverse=True,
            )[: cfg.top_n]
        else:
            top_cols = sorted(
                ({"name": column, "p_value": score_by_col[column]} for column in set(warn_cols + fail_cols)),
                key=lambda item: item["p_value"],
            )[: cfg.top_n]

        message = "Значимого drift категориальных признаков не обнаружено." if status == CheckStatus.OK else "Обнаружен сдвиг распределений категориальных признаков."
        recommendation = "" if status == CheckStatus.OK else "Проверьте стабильность категориальных источников и появление новых/исчезнувших категорий."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "drift_score_by_col": score_by_col,
                "cols_over_warn": int(len(warn_cols) + len(fail_cols)),
                "cols_over_fail": int(len(fail_cols)),
            },
            evidence={
                "top_drift_cols": top_cols,
                "compared_groups": compared_groups,
                "method": cfg.method,
            },
            message=message,
            recommendation=recommendation,
        )


class MissingnessPatternsConfig(DataDerivedCheckConfig):
    columns: Optional[Sequence[str]] = None
    abs_corr_warn: float = 0.50
    abs_corr_fail: float = 0.80

    sample_size: Optional[int] = 200_000
    max_pairs_in_evidence: int = 50


class MissingnessPatternsCheck(DataDerivedCheck):
    """
    Ищет связанные паттерны пропусков.

    Строит корреляции бинарных масок пропуска между колонками.
    """
    check_id = "data.derived.missingness_patterns"
    check_name = "Паттерны пропусков"

    def __init__(self, config: Optional[MissingnessPatternsConfig] = None):
        super().__init__(config or MissingnessPatternsConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: MissingnessPatternsConfig = self.config
        df = _sample_df(context.X, cfg.sample_size)
        columns = _validate_columns(df, cfg.columns, label="columns") if cfg.columns else list(df.columns)

        mask = df[columns].isna().astype(int)
        active_columns = [column for column in columns if mask[column].sum() > 0]
        if len(active_columns) < 2:
            return self._result(
                status=CheckStatus.OK,
                severity=Severity.low,
                metrics={"strong_missing_pairs_warn": 0, "strong_missing_pairs_fail": 0, "max_abs_missing_corr": 0.0},
                evidence={"top_missing_pairs": []},
                message="Недостаточно колонок с пропусками для анализа паттернов.",
            )

        corr = mask[active_columns].corr().abs()
        pairs: list[dict[str, Any]] = []
        for i, col_a in enumerate(active_columns):
            for col_b in active_columns[i + 1:]:
                value = corr.loc[col_a, col_b]
                if pd.notna(value):
                    pairs.append({"col_a": col_a, "col_b": col_b, "corr": float(value)})

        warn_pairs = [pair for pair in pairs if pair["corr"] >= cfg.abs_corr_warn]
        fail_pairs = [pair for pair in pairs if pair["corr"] >= cfg.abs_corr_fail]
        status, severity = _status_by_counts(len(warn_pairs), len(fail_pairs))
        top_pairs = sorted(warn_pairs, key=lambda item: item["corr"], reverse=True)[: cfg.max_pairs_in_evidence]

        message = "Сильных связей между пропусками не обнаружено." if status == CheckStatus.OK else "Обнаружены связанные паттерны пропусков."
        recommendation = "" if status == CheckStatus.OK else "Проверьте, не связаны ли пропуски с процессом сбора данных или скрытыми сегментами."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "strong_missing_pairs_warn": int(len(warn_pairs)),
                "strong_missing_pairs_fail": int(len(fail_pairs)),
                "max_abs_missing_corr": max((pair["corr"] for pair in pairs), default=0.0),
            },
            evidence={"top_missing_pairs": top_pairs},
            message=message,
            recommendation=recommendation,
        )


class LeakageHeuristicsConfig(DataDerivedCheckConfig):
    suspicious_name_keywords: tuple[str, ...] = (
        "target", "label", "outcome", "approved", "reject", "status", "result", "score", "id"
    )

    abs_corr_fail: float = 0.98
    purity_fail: float = 0.98

    max_features_to_analyze: int = 200
    sample_size: Optional[int] = 200_000

    top_n: int = 20


class LeakageHeuristicsCheck(DataDerivedCheck):
    """
    Ищет простые признаки возможной утечки таргета.

    Использует подозрительные имена, высокую связь с y и чистые категориальные правила.
    """
    check_id = "data.derived.leakage_heuristics"
    check_name = "Эвристики утечки таргета"

    def __init__(self, config: Optional[LeakageHeuristicsConfig] = None):
        super().__init__(config or LeakageHeuristicsConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: LeakageHeuristicsConfig = self.config
        if context.y is None:
            return self._not_applicable(
                "Для эвристик утечки требуется целевая переменная y.",
                "Передайте y в ProfilingContext или исключите проверку из suite.",
            )

        df = _sample_df(context.X, cfg.sample_size)
        y = context.y.loc[df.index] if set(df.index).issubset(set(context.y.index)) else context.y.iloc[: len(df)]
        y = y.reset_index(drop=True)
        df = df.reset_index(drop=True)
        columns = list(df.columns)[: cfg.max_features_to_analyze]

        keywords = tuple(keyword.lower() for keyword in cfg.suspicious_name_keywords)
        suspicious_by_name = [
            column
            for column in columns
            if any(keyword in column.lower() for keyword in keywords)
        ]

        suspicious_by_signal: list[dict[str, Any]] = []
        y_non_missing = y.dropna()
        if y_non_missing.empty:
            return self._result(
                status=CheckStatus.WARN,
                severity=Severity.low,
                metrics={"suspicious_by_name_count": len(suspicious_by_name), "suspicious_by_signal_count": 0},
                evidence={"suspicious_by_name": suspicious_by_name, "suspicious_by_signal": []},
                message="Целевая переменная пуста, проверены только имена признаков.",
                recommendation="Проверьте разметку данных.",
            )

        if _is_classification_target(y):
            y_codes = pd.Series(pd.factorize(y)[0], index=y.index).replace(-1, np.nan)
        else:
            y_codes = pd.to_numeric(y, errors="coerce")

        for column in columns:
            series = df[column]
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                aligned = pd.concat([pd.to_numeric(series, errors="coerce"), y_codes], axis=1).dropna()
                if len(aligned) >= 3 and aligned.iloc[:, 0].nunique() > 1 and aligned.iloc[:, 1].nunique() > 1:
                    corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                    if pd.notna(corr) and abs(corr) >= cfg.abs_corr_fail:
                        suspicious_by_signal.append({"feature": column, "reason": "high_target_correlation", "score": abs(corr)})
            else:
                grouped = pd.DataFrame({"feature": series.astype("string"), "y": y}).dropna()
                if grouped.empty:
                    continue
                max_purity = 0.0
                for _, values in grouped.groupby("feature")["y"]:
                    if len(values) < 2:
                        continue
                    purity = float(values.value_counts(normalize=True).max())
                    max_purity = max(max_purity, purity)
                if max_purity >= cfg.purity_fail:
                    suspicious_by_signal.append({"feature": column, "reason": "high_category_target_purity", "score": max_purity})

        suspicious_by_signal = sorted(suspicious_by_signal, key=lambda item: item["score"], reverse=True)[: cfg.top_n]
        if suspicious_by_signal:
            status, severity = CheckStatus.FAIL, Severity.high
        elif suspicious_by_name:
            status, severity = CheckStatus.WARN, Severity.medium
        else:
            status, severity = CheckStatus.OK, Severity.low

        message = "Признаков возможной утечки таргета не обнаружено." if status == CheckStatus.OK else "Обнаружены признаки, похожие на возможную утечку таргета."
        recommendation = "" if status == CheckStatus.OK else "Проверьте подозрительные признаки, особенно служебные поля, идентификаторы и признаки, появляющиеся после события."

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "suspicious_by_name_count": int(len(suspicious_by_name)),
                "suspicious_by_signal_count": int(len(suspicious_by_signal)),
            },
            evidence={
                "suspicious_by_name": suspicious_by_name[: cfg.top_n],
                "suspicious_by_signal": suspicious_by_signal,
            },
            message=message,
            recommendation=recommendation,
        )


DEFAULT_DATA_DERIVED_CHECKS: tuple[type[DataDerivedCheck], ...] = (
    OutliersUnivariateCheck,
    CorrelationPairsCheck,
    MulticollinearityVIFCheck,
    TargetImbalanceCheck,
    NumericDriftCheck,
    CategoricalDriftCheck,
    MissingnessPatternsCheck,
    LeakageHeuristicsCheck,
)
