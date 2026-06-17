from __future__ import annotations

from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from profiler.checks.model.quality import (
    _calculate_metrics,
    _get_eval_data,
    _is_classification_target,
    _metric_direction,
    _normalize_metric,
    _resolve_task,
)
from profiler.core.base import Check
from profiler.core.context import ProfilingContext
from profiler.core.types import CheckResult, CheckStatus, Severity


class ModelInterpretabilityCheckConfig(BaseModel):
    """
    Базовый конфиг для проверок интерпретируемости модели.

    Используется как общий предок для конкретных interpretability checks.
    """
    model_config = ConfigDict(extra="forbid")


class ModelInterpretabilityCheck(Check):
    """
    Базовый класс для model.interpretability checks.

    Хранит config и собирает CheckResult в едином формате.
    """

    check_id: str = "model.interpretability.base"
    check_name: str = "Проверка интерпретируемости модели"
    tags: tuple[str, ...] = ("model", "interpretability")

    def __init__(self, config: Optional[ModelInterpretabilityCheckConfig] = None):
        self.config = config or ModelInterpretabilityCheckConfig()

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


TaskType = Literal["auto", "classification", "regression"]
MetricName = str


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(item) for item in value]
    if pd.isna(value):
        return None
    return value


def _sample_eval_data(X: pd.DataFrame, y: pd.Series, sample_size: Optional[int], random_state: int) -> tuple[pd.DataFrame, pd.Series]:
    if sample_size is None or len(X) <= sample_size:
        return X.copy(), y.copy()
    sampled_index = X.sample(n=sample_size, random_state=random_state).index
    return X.loc[sampled_index].copy(), y.loc[sampled_index].copy()


def _safe_feature_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    features: list[str] = []
    if isinstance(raw, dict):
        if "top_features" in raw or "features" in raw:
            raw = raw.get("top_features", raw.get("features", []))
        else:
            raw = sorted(raw, key=lambda key: abs(float(raw[key])), reverse=True)
    for item in raw:
        if isinstance(item, str):
            features.append(item)
        elif isinstance(item, dict):
            value = item.get("feature", item.get("name", item.get("column")))
            if value is not None:
                features.append(str(value))
    return features


def _find_suspicious(features: Sequence[Any], keywords: Sequence[str]) -> list[str]:
    lowered = tuple(keyword.lower() for keyword in keywords)
    return [
        str(feature)
        for feature in features
        if any(keyword in str(feature).lower() for keyword in lowered)
    ]


def _score_existing_model(
    *,
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    task: Literal["classification", "regression"],
    metric: str,
    average: Literal["binary", "macro", "weighted"],
) -> tuple[float, list[str]]:
    values, notes, _ = _calculate_metrics(
        model=model,
        X=X,
        y=y,
        task=task,
        metrics=[metric],
        average=average,
        use_proba_if_available=True,
    )
    if metric not in values:
        raise ValueError(f"Метрика {metric} не была рассчитана.")
    return float(values[metric]), notes


class PermutationImportanceConfig(ModelInterpretabilityCheckConfig):
    task: TaskType = "auto"
    metric: MetricName = "f1"
    average: Literal["binary", "macro", "weighted"] = "weighted"

    n_repeats: int = Field(default=3, ge=1)
    max_features: Optional[int] = 200
    sample_size: Optional[int] = 100_000
    random_state: int = 42

    top_n: int = Field(default=20, ge=1)

    warn_if_suspicious_feature_found: bool = True
    fail_if_suspicious_count_ge: int = 2
    warn_if_max_importance_below: Optional[float] = None
    fail_if_max_importance_below: Optional[float] = None
    suspicious_name_keywords: tuple[str, ...] = (
        "target", "label", "outcome", "approved", "reject", "status", "result", "score", "id"
    )


class PermutationImportanceCheck(ModelInterpretabilityCheck):
    """
    Оценивает важность признаков через перестановку значений.

    Сравнивает базовую метрику с метрикой после перемешивания каждого признака.
    """
    check_id = "model.interpretability.permutation_importance"
    check_name = "Важность признаков перестановкой"

    def __init__(self, config: Optional[PermutationImportanceConfig] = None):
        super().__init__(config or PermutationImportanceConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: PermutationImportanceConfig = self.config
        if context.model is None:
            return self._not_applicable("Для permutation importance требуется модель.", "Передайте model в ProfilingContext.")

        X_eval, y_eval, error = _get_eval_data(context, require_test_split=False)
        if error:
            return self._not_applicable(error, "Передайте X/y или тестовое разбиение.")

        X_eval, y_eval = _sample_eval_data(X_eval, y_eval, cfg.sample_size, cfg.random_state)
        task = _resolve_task(cfg.task, y_eval)
        metric = _normalize_metric(cfg.metric, task)
        direction = _metric_direction(metric, None)
        columns = list(X_eval.columns)
        if cfg.max_features is not None:
            columns = columns[: cfg.max_features]

        try:
            baseline, notes = _score_existing_model(
                model=context.model,
                X=X_eval,
                y=y_eval,
                task=task,
                metric=metric,
                average=cfg.average,
            )
        except Exception as error:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={},
                evidence={"error_type": type(error).__name__, "details": str(error)},
                message="Не удалось рассчитать базовую метрику для permutation importance.",
                recommendation="Проверьте модель, данные и выбранную метрику.",
            )

        rng = np.random.default_rng(cfg.random_state)
        importance_by_feature: dict[str, float] = {}
        try:
            for column in columns:
                drops: list[float] = []
                for _ in range(cfg.n_repeats):
                    X_perm = X_eval.copy()
                    X_perm[column] = rng.permutation(X_perm[column].to_numpy())
                    score, local_notes = _score_existing_model(
                        model=context.model,
                        X=X_perm,
                        y=y_eval,
                        task=task,
                        metric=metric,
                        average=cfg.average,
                    )
                    notes.extend(local_notes)
                    drop = baseline - score if direction == "higher_is_better" else score - baseline
                    drops.append(max(float(drop), 0.0))
                importance_by_feature[column] = float(np.mean(drops))
        except Exception as error:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={},
                evidence={"error_type": type(error).__name__, "details": str(error)},
                message="Не удалось рассчитать permutation importance.",
                recommendation="Проверьте, что модель может предсказывать после перестановки признаков.",
            )

        top_features = sorted(
            (
                {"feature": feature, "importance": importance}
                for feature, importance in importance_by_feature.items()
            ),
            key=lambda item: item["importance"],
            reverse=True,
        )[: cfg.top_n]
        context.metadata["top_features"] = top_features
        context.metadata["permutation_importance"] = {
            "metric_name": metric,
            "baseline_metric": baseline,
            "top_features": top_features,
        }
        top_feature_names = [item["feature"] for item in top_features]
        suspicious = _find_suspicious(top_feature_names, cfg.suspicious_name_keywords)
        max_importance = max(importance_by_feature.values(), default=0.0)

        status, severity = CheckStatus.OK, Severity.low
        if cfg.fail_if_max_importance_below is not None and max_importance < cfg.fail_if_max_importance_below:
            status, severity = CheckStatus.FAIL, Severity.high
        elif cfg.warn_if_max_importance_below is not None and max_importance < cfg.warn_if_max_importance_below:
            status, severity = CheckStatus.WARN, Severity.medium

        if len(suspicious) >= cfg.fail_if_suspicious_count_ge:
            status, severity = CheckStatus.FAIL, Severity.high
        elif suspicious and cfg.warn_if_suspicious_feature_found and status == CheckStatus.OK:
            status, severity = CheckStatus.WARN, Severity.high

        if status == CheckStatus.OK:
            message = "Важность признаков рассчитана, критичных подозрений не обнаружено."
            recommendation = ""
        elif suspicious:
            message = "Среди важных признаков есть признаки с подозрительными именами."
            recommendation = "Проверьте, не являются ли важные служебные признаки утечкой таргета."
        else:
            message = "Максимальная важность признаков ниже заданного порога."
            recommendation = (
                "Проверьте информативность признаков, выбранную метрику и baseline. "
                "Если качество модели низкое, слабая важность признаков может указывать "
                "на недостаточный сигнал или неподходящее представление признаков."
            )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "baseline_metric": baseline,
                "importance_top_n": {item["feature"]: item["importance"] for item in top_features},
                "max_importance": max_importance,
                "suspicious_in_top_count": int(len(suspicious)),
                "n_features_used": int(len(columns)),
                "n_rows_used": int(len(X_eval)),
            },
            evidence={
                "top_features": top_features,
                "suspicious_in_top": suspicious,
                "metric_name": metric,
                "task_resolved": task,
                "notes": notes[:10],
            },
            message=message,
            recommendation=recommendation,
        )


class TopFeaturesSanityConfig(ModelInterpretabilityCheckConfig):
    top_features_source: Literal["metadata"] = "metadata"
    top_n: int = Field(default=20, ge=1)

    suspicious_name_keywords: tuple[str, ...] = (
        "target", "label", "outcome", "approved", "reject", "status", "result", "score", "id"
    )

    warn_if_suspicious_count_ge: int = 1
    fail_if_suspicious_count_ge: int = 3


class TopFeaturesSanityCheck(ModelInterpretabilityCheck):
    """
    Проверяет список важных признаков на подозрительные имена.

    Берет top_features из metadata и ищет target/status/id-подобные поля.
    """
    check_id = "model.interpretability.top_features_sanity"
    check_name = "Проверка важных признаков"

    def __init__(self, config: Optional[TopFeaturesSanityConfig] = None):
        super().__init__(config or TopFeaturesSanityConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: TopFeaturesSanityConfig = self.config
        raw_features = context.metadata.get("top_features")
        features = _safe_feature_list(raw_features)[: cfg.top_n]
        if not features:
            return self._not_applicable(
                "Список top_features не передан в metadata.",
                "Передайте context.metadata['top_features'] или запустите permutation importance.",
            )

        suspicious = _find_suspicious(features, cfg.suspicious_name_keywords)
        if len(suspicious) >= cfg.fail_if_suspicious_count_ge:
            status, severity = CheckStatus.FAIL, Severity.high
        elif len(suspicious) >= cfg.warn_if_suspicious_count_ge:
            status, severity = CheckStatus.WARN, Severity.high
        else:
            status, severity = CheckStatus.OK, Severity.low

        message = "Подозрительных признаков среди top_features не обнаружено." if status == CheckStatus.OK else "Среди top_features есть подозрительные признаки."
        recommendation = "" if status == CheckStatus.OK else "Проверьте служебные, target/status/result/id-подобные признаки на утечку."

        return self._result(
            status=status,
            severity=severity,
            metrics={"suspicious_in_top_count": int(len(suspicious)), "checked_top_n": int(len(features))},
            evidence={"suspicious_in_top": suspicious, "source": cfg.top_features_source, "top_features": features},
            message=message,
            recommendation=recommendation,
        )


class ErrorSlicesConfig(ModelInterpretabilityCheckConfig):
    task: TaskType = "auto"
    metric: MetricName = "f1"
    direction: Literal["higher_is_better", "lower_is_better"] = "higher_is_better"
    average: Literal["binary", "macro", "weighted"] = "weighted"

    slice_columns: Sequence[str] = Field(min_length=1)
    min_group_size: int = Field(default=50, ge=1)
    top_k: int = Field(default=20, ge=1)

    warn_gap_from_overall: float = 0.10
    fail_gap_from_overall: float = 0.25

    require_test_split: bool = True


class ErrorSlicesCheck(ModelInterpretabilityCheck):
    """
    Ищет срезы данных, где модель ошибается сильнее.

    Сравнивает метрику по группам с общей метрикой на той же выборке.
    """
    check_id = "model.interpretability.error_slices"
    check_name = "Срезы ошибок"

    def __init__(self, config: ErrorSlicesConfig):
        super().__init__(config)

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: ErrorSlicesConfig = self.config
        if context.model is None:
            return self._not_applicable("Для error slices требуется модель.", "Передайте model в ProfilingContext.")

        X_eval, y_eval, error = _get_eval_data(context, require_test_split=cfg.require_test_split)
        if error:
            return self._not_applicable(error, "Передайте тестовое разбиение или отключите require_test_split.")

        missing = [column for column in cfg.slice_columns if column not in X_eval.columns]
        if missing:
            raise ValueError(f"В slice_columns указаны отсутствующие колонки: {missing}")

        task = _resolve_task(cfg.task, y_eval)
        metric = _normalize_metric(cfg.metric, task)
        direction = _metric_direction(metric, cfg.direction if metric not in {"mae", "rmse", "log_loss"} else None)

        try:
            overall_metric, notes = _score_existing_model(
                model=context.model,
                X=X_eval,
                y=y_eval,
                task=task,
                metric=metric,
                average=cfg.average,
            )
        except Exception as error:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={},
                evidence={"error_type": type(error).__name__, "details": str(error)},
                message="Не удалось рассчитать общую метрику для срезов ошибок.",
                recommendation="Проверьте модель и выбранную метрику.",
            )

        rows = X_eval.copy()
        rows["_target"] = y_eval.to_numpy()
        slice_scores: list[dict[str, Any]] = []
        for slice_key, slice_df in rows.groupby(list(cfg.slice_columns), dropna=False):
            if len(slice_df) < cfg.min_group_size:
                continue
            X_slice = slice_df.drop(columns=["_target"])
            y_slice = pd.Series(slice_df["_target"].to_numpy(), index=X_slice.index)
            score, local_notes = _score_existing_model(
                model=context.model,
                X=X_slice,
                y=y_slice,
                task=task,
                metric=metric,
                average=cfg.average,
            )
            notes.extend(local_notes)
            key_tuple = slice_key if isinstance(slice_key, tuple) else (slice_key,)
            if direction == "higher_is_better":
                gap = max(overall_metric - score, 0.0)
            else:
                gap = max(score - overall_metric, 0.0)
            slice_scores.append({
                "slice_key": {column: _jsonable(value) for column, value in zip(cfg.slice_columns, key_tuple)},
                "size": int(len(slice_df)),
                "metric": float(score),
                "gap_from_overall": float(gap),
            })

        if not slice_scores:
            return self._not_applicable("Нет срезов достаточного размера для анализа ошибок.")

        worst_slices = sorted(slice_scores, key=lambda item: item["gap_from_overall"], reverse=True)
        worst = worst_slices[0]
        gap = float(worst["gap_from_overall"])
        if gap >= cfg.fail_gap_from_overall:
            status, severity = CheckStatus.FAIL, Severity.high
        elif gap >= cfg.warn_gap_from_overall:
            status, severity = CheckStatus.WARN, Severity.medium
        else:
            status, severity = CheckStatus.OK, Severity.low

        message = "Срезов с заметно худшей метрикой не обнаружено." if status == CheckStatus.OK else "Обнаружены срезы, где модель работает хуже общего уровня."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте размер, представительность и качество данных в проблемных срезах. "
            "При необходимости настройте признаки, порог или стратегию обучения для этих сегментов."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "overall_metric": overall_metric,
                "worst_slice_metric": float(worst["metric"]),
                "worst_gap_from_overall": gap,
                "slices_evaluated": int(len(slice_scores)),
            },
            evidence={
                "worst_slices": worst_slices[: cfg.top_k],
                "slice_columns": list(cfg.slice_columns),
                "metric_name": metric,
                "task_resolved": task,
                "notes": notes[:10],
            },
            message=message,
            recommendation=recommendation,
        )


class ResidualAnalysisConfig(ModelInterpretabilityCheckConfig):
    task: TaskType = "auto"
    require_test_split: bool = True

    warn_abs_mean_gt: Optional[float] = None
    fail_abs_mean_gt: Optional[float] = None

    warn_std_gt: Optional[float] = None
    fail_std_gt: Optional[float] = None

    quantiles: tuple[float, ...] = (0.05, 0.50, 0.95)


class ResidualAnalysisCheck(ModelInterpretabilityCheck):
    """
    Анализирует остатки регрессионной модели.

    Считает среднее, стандартное отклонение и квантили residual = y_true - y_pred.
    """
    check_id = "model.interpretability.residual_analysis"
    check_name = "Анализ остатков регрессии"

    def __init__(self, config: Optional[ResidualAnalysisConfig] = None):
        super().__init__(config or ResidualAnalysisConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: ResidualAnalysisConfig = self.config
        if context.model is None:
            return self._not_applicable("Для анализа остатков требуется модель.", "Передайте model в ProfilingContext.")

        X_eval, y_eval, error = _get_eval_data(context, require_test_split=cfg.require_test_split)
        if error:
            return self._not_applicable(error, "Передайте тестовое разбиение или отключите require_test_split.")
        task = _resolve_task(cfg.task, y_eval)
        if task == "classification" or (cfg.task == "auto" and _is_classification_target(y_eval)):
            return self._not_applicable("Анализ остатков применим только к регрессионной задаче.")

        try:
            y_pred = np.asarray(context.model.predict(X_eval), dtype=float)
            y_true = np.asarray(y_eval, dtype=float)
        except Exception as error:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={},
                evidence={"error_type": type(error).__name__, "details": str(error)},
                message="Не удалось рассчитать остатки регрессии.",
                recommendation="Проверьте модель и регрессионную целевую переменную.",
            )

        residual = y_true - y_pred
        residual_mean = float(np.mean(residual))
        residual_std = float(np.std(residual, ddof=0))
        residual_q = {str(q): float(np.quantile(residual, q)) for q in cfg.quantiles}

        status, severity = CheckStatus.OK, Severity.low
        abs_mean = abs(residual_mean)
        if cfg.fail_abs_mean_gt is not None and abs_mean > cfg.fail_abs_mean_gt:
            status, severity = CheckStatus.FAIL, Severity.high
        elif cfg.warn_abs_mean_gt is not None and abs_mean > cfg.warn_abs_mean_gt:
            status, severity = CheckStatus.WARN, Severity.medium

        if cfg.fail_std_gt is not None and residual_std > cfg.fail_std_gt:
            status, severity = CheckStatus.FAIL, Severity.high
        elif cfg.warn_std_gt is not None and residual_std > cfg.warn_std_gt and status == CheckStatus.OK:
            status, severity = CheckStatus.WARN, Severity.medium

        message = "Систематического смещения остатков не обнаружено." if status == CheckStatus.OK else "Остатки регрессии указывают на смещение или высокий разброс ошибки."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте форму зависимости, пропущенные признаки, трансформацию target, "
            "выбросы и сложность регрессионной модели."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "residual_mean": residual_mean,
                "residual_std": residual_std,
                "residual_q": residual_q,
                "n_used": int(len(residual)),
            },
            evidence={"notes": []},
            message=message,
            recommendation=recommendation,
        )


DEFAULT_MODEL_INTERPRETABILITY_CHECKS: tuple[type[ModelInterpretabilityCheck], ...] = (
    PermutationImportanceCheck,
    TopFeaturesSanityCheck,
    ResidualAnalysisCheck,
)
