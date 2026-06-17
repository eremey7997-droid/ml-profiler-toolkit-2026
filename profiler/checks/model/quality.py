from __future__ import annotations

from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from profiler.core.base import Check
from profiler.core.context import ProfilingContext
from profiler.core.types import CheckResult, CheckStatus, Severity


class ModelQualityCheckConfig(BaseModel):
    """
    Базовый конфиг для проверок качества модели.

    Используется как общий предок для конкретных model.quality checks.
    """
    model_config = ConfigDict(extra="forbid")


class ModelQualityCheck(Check):
    """
    Базовый класс для model.quality checks.

    Хранит config и собирает CheckResult в едином формате.
    """

    check_id: str = "model.quality.base"
    check_name: str = "Проверка качества модели"
    tags: tuple[str, ...] = ("model", "quality")

    def __init__(self, config: Optional[ModelQualityCheckConfig] = None):
        self.config = config or ModelQualityCheckConfig()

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
ClassificationMetric = Literal["accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"]
RegressionMetric = Literal["mae", "rmse", "r2"]
MetricName = str

_LOWER_IS_BETTER = {"mae", "rmse", "log_loss"}
_CLASSIFICATION_METRICS = {"accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"}
_REGRESSION_METRICS = {"mae", "rmse", "r2"}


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


def _is_classification_target(y: pd.Series) -> bool:
    non_missing = y.dropna()
    if non_missing.empty:
        return True
    if pd.api.types.is_bool_dtype(non_missing) or pd.api.types.is_object_dtype(non_missing) or isinstance(non_missing.dtype, pd.CategoricalDtype):
        return True
    unique_count = non_missing.nunique()
    return unique_count <= max(20, int(len(non_missing) * 0.05))


def _resolve_task(task: TaskType, y: pd.Series) -> Literal["classification", "regression"]:
    if task == "auto":
        return "classification" if _is_classification_target(y) else "regression"
    return task


def _metric_direction(metric: str, configured: Literal["higher_is_better", "lower_is_better"] | None = None) -> Literal["higher_is_better", "lower_is_better"]:
    if configured is not None and metric not in _LOWER_IS_BETTER:
        return configured
    return "lower_is_better" if metric in _LOWER_IS_BETTER else "higher_is_better"


def _default_metrics(task: Literal["classification", "regression"]) -> list[str]:
    if task == "classification":
        return ["accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"]
    return ["mae", "rmse", "r2"]


def _default_key_metric(task: Literal["classification", "regression"]) -> str:
    return "f1" if task == "classification" else "rmse"


def _normalize_metric(metric: str, task: Literal["classification", "regression"]) -> str:
    if task == "classification" and metric not in _CLASSIFICATION_METRICS:
        return "f1"
    if task == "regression" and metric not in _REGRESSION_METRICS:
        return "rmse"
    return metric


def _get_eval_data(context: ProfilingContext, *, require_test_split: bool) -> tuple[pd.DataFrame | None, pd.Series | None, str | None]:
    if context.splits and context.splits.X_test is not None and context.splits.y_test is not None:
        return context.splits.X_test, context.splits.y_test, None
    if not require_test_split and context.X is not None and context.y is not None:
        return context.X, context.y, None
    return None, None, "Для проверки требуются X_test/y_test в splits или X/y при отключенном require_test_split."


def _get_train_test_data(context: ProfilingContext) -> tuple[pd.DataFrame | None, pd.Series | None, pd.DataFrame | None, pd.Series | None, str | None]:
    splits = context.splits
    if not splits or splits.X_train is None or splits.y_train is None or splits.X_test is None or splits.y_test is None:
        return None, None, None, None, "Для проверки требуются X_train/y_train и X_test/y_test в ProfilingContext.splits."
    return splits.X_train, splits.y_train, splits.X_test, splits.y_test, None


def _predict_proba(model: Any, X: pd.DataFrame) -> tuple[np.ndarray | None, list[str]]:
    notes: list[str] = []
    if not hasattr(model, "predict_proba"):
        notes.append("predict_proba недоступен.")
        return None, notes
    try:
        proba = np.asarray(model.predict_proba(X))
    except Exception as error:
        notes.append(f"predict_proba завершился с ошибкой: {error}")
        return None, notes
    if proba.ndim != 2 or proba.shape[0] != len(X):
        notes.append("predict_proba вернул массив неподходящей формы.")
        return None, notes
    return proba, notes


def _class_labels(model: Any, y: pd.Series) -> np.ndarray:
    if hasattr(model, "classes_"):
        return np.asarray(model.classes_)
    return np.asarray(sorted(pd.Series(y).dropna().unique()))


def _positive_label(model: Any, y: pd.Series, positive_label: Optional[Any]) -> Any:
    if positive_label is not None:
        return positive_label
    labels = _class_labels(model, y)
    if len(labels) == 0:
        return 1
    return labels[-1]


def _positive_proba(model: Any, y: pd.Series, proba: np.ndarray, positive_label: Optional[Any]) -> np.ndarray | None:
    labels = _class_labels(model, y)
    if proba.shape[1] == 1:
        return proba[:, 0]
    if len(labels) != proba.shape[1]:
        return proba[:, -1]
    label = _positive_label(model, y, positive_label)
    matches = np.where(labels == label)[0]
    if len(matches) == 0:
        return None
    return proba[:, int(matches[0])]


def _classification_metrics(
    *,
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    metrics: Sequence[str],
    average: Literal["binary", "macro", "weighted"],
    positive_label: Optional[Any],
    use_proba_if_available: bool,
) -> tuple[dict[str, float], list[str], np.ndarray]:
    notes: list[str] = []
    y_pred = np.asarray(model.predict(X))
    values: dict[str, float] = {}

    pos_label = _positive_label(model, y, positive_label)
    for metric in metrics:
        if metric == "accuracy":
            values[metric] = float(accuracy_score(y, y_pred))
        elif metric == "precision":
            values[metric] = float(precision_score(y, y_pred, average=average, pos_label=pos_label, zero_division=0))
        elif metric == "recall":
            values[metric] = float(recall_score(y, y_pred, average=average, pos_label=pos_label, zero_division=0))
        elif metric == "f1":
            values[metric] = float(f1_score(y, y_pred, average=average, pos_label=pos_label, zero_division=0))

    proba = None
    if use_proba_if_available and ("roc_auc" in metrics or "log_loss" in metrics):
        proba, proba_notes = _predict_proba(model, X)
        notes.extend(proba_notes)

    if proba is not None and "roc_auc" in metrics:
        try:
            if proba.shape[1] == 2:
                positive = _positive_proba(model, y, proba, positive_label)
                if positive is not None:
                    values["roc_auc"] = float(roc_auc_score(y, positive))
            elif proba.shape[1] > 2:
                values["roc_auc"] = float(roc_auc_score(y, proba, multi_class="ovr", average=average))
        except Exception as error:
            notes.append(f"roc_auc не рассчитан: {error}")

    if proba is not None and "log_loss" in metrics:
        try:
            values["log_loss"] = float(log_loss(y, proba, labels=_class_labels(model, y)))
        except Exception as error:
            notes.append(f"log_loss не рассчитан: {error}")

    return values, notes, y_pred


def _regression_metrics(
    *,
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    metrics: Sequence[str],
) -> tuple[dict[str, float], list[str], np.ndarray]:
    notes: list[str] = []
    y_pred = np.asarray(model.predict(X), dtype=float)
    y_true = np.asarray(y, dtype=float)
    values: dict[str, float] = {}

    if "mae" in metrics:
        values["mae"] = float(mean_absolute_error(y_true, y_pred))
    if "rmse" in metrics:
        values["rmse"] = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    if "r2" in metrics:
        values["r2"] = float(r2_score(y_true, y_pred))

    return values, notes, y_pred


def _calculate_metrics(
    *,
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    task: Literal["classification", "regression"],
    metrics: Sequence[str],
    average: Literal["binary", "macro", "weighted"] = "weighted",
    positive_label: Optional[Any] = None,
    use_proba_if_available: bool = True,
) -> tuple[dict[str, float], list[str], np.ndarray]:
    if task == "classification":
        return _classification_metrics(
            model=model,
            X=X,
            y=y,
            metrics=metrics,
            average=average,
            positive_label=positive_label,
            use_proba_if_available=use_proba_if_available,
        )
    return _regression_metrics(model=model, X=X, y=y, metrics=metrics)


class BasicMetricsConfig(ModelQualityCheckConfig):
    task: TaskType = "auto"

    metrics: Optional[Sequence[MetricName]] = None
    average: Literal["binary", "macro", "weighted"] = "weighted"
    positive_label: Optional[Any] = None

    use_proba_if_available: bool = True
    require_test_split: bool = True

    key_metric: Optional[MetricName] = None
    direction: Literal["higher_is_better", "lower_is_better"] = "higher_is_better"
    warn_if_below: Optional[float] = None
    fail_if_below: Optional[float] = None
    warn_if_above: Optional[float] = None
    fail_if_above: Optional[float] = None


class BasicMetricsCheck(ModelQualityCheck):
    """
    Считает основные метрики модели.

    Использует test split или X/y как fallback при соответствующей настройке.
    """
    check_id = "model.quality.basic_metrics"
    check_name = "Базовые метрики модели"

    def __init__(self, config: Optional[BasicMetricsConfig] = None):
        super().__init__(config or BasicMetricsConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: BasicMetricsConfig = self.config
        if context.model is None:
            return self._not_applicable("Для расчета метрик требуется модель.", "Передайте model в ProfilingContext.")

        X_eval, y_eval, error = _get_eval_data(context, require_test_split=cfg.require_test_split)
        if error:
            return self._not_applicable(error, "Передайте тестовое разбиение или отключите require_test_split.")

        task = _resolve_task(cfg.task, y_eval)
        metrics = list(cfg.metrics) if cfg.metrics else _default_metrics(task)
        metrics = [_normalize_metric(metric, task) for metric in metrics]
        key_metric = _normalize_metric(cfg.key_metric or _default_key_metric(task), task)
        if key_metric not in metrics:
            metrics.append(key_metric)

        try:
            values, notes, _ = _calculate_metrics(
                model=context.model,
                X=X_eval,
                y=y_eval,
                task=task,
                metrics=metrics,
                average=cfg.average,
                positive_label=cfg.positive_label,
                use_proba_if_available=cfg.use_proba_if_available,
            )
        except Exception as error:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={},
                evidence={"error_type": type(error).__name__, "details": str(error)},
                message="Не удалось рассчитать метрики модели.",
                recommendation="Проверьте, обучена ли модель и совпадают ли признаки с обучением.",
            )

        if key_metric not in values:
            return self._result(
                status=CheckStatus.WARN,
                severity=Severity.low,
                metrics={"metrics_test": values, "n_test": int(len(y_eval)), "task_resolved": task, "key_metric": key_metric},
                evidence={"notes": notes},
                message=f"Ключевая метрика {key_metric} не была рассчитана.",
                recommendation="Проверьте настройки метрик и доступность вероятностей модели.",
            )

        status, severity = CheckStatus.OK, Severity.low
        key_value = values[key_metric]
        direction = _metric_direction(key_metric, cfg.direction)
        if direction == "higher_is_better":
            if cfg.fail_if_below is not None and key_value < cfg.fail_if_below:
                status, severity = CheckStatus.FAIL, Severity.high
            elif cfg.warn_if_below is not None and key_value < cfg.warn_if_below:
                status, severity = CheckStatus.WARN, Severity.medium
        else:
            if cfg.fail_if_above is not None and key_value > cfg.fail_if_above:
                status, severity = CheckStatus.FAIL, Severity.high
            elif cfg.warn_if_above is not None and key_value > cfg.warn_if_above:
                status, severity = CheckStatus.WARN, Severity.medium

        message = "Метрики модели рассчитаны, критичных проблем не обнаружено." if status == CheckStatus.OK else "Ключевая метрика модели вышла за заданные пороги."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте выбранную метрику, baseline, признаки и разбиение данных. "
            "Если data-checks не объясняют слабое качество, проверьте класс модели, "
            "регуляризацию и подбор гиперпараметров."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "metrics_test": values,
                "n_test": int(len(y_eval)),
                "task_resolved": task,
                "key_metric": key_metric,
                "key_metric_value": key_value,
            },
            evidence={"notes": notes},
            message=message,
            recommendation=recommendation,
        )


class TrainTestGapConfig(ModelQualityCheckConfig):
    task: TaskType = "auto"

    metric: MetricName = "f1"
    average: Literal["binary", "macro", "weighted"] = "weighted"
    direction: Literal["higher_is_better", "lower_is_better"] = "higher_is_better"

    warn_gap: float = 0.05
    fail_gap: float = 0.15

    require_train_test: bool = True


class TrainTestGapCheck(ModelQualityCheck):
    """
    Сравнивает качество на train и test.

    Выявляет риск переобучения, утечки или сдвига распределений.
    """
    check_id = "model.quality.train_vs_test_gap"
    check_name = "Разрыв качества train/test"

    def __init__(self, config: Optional[TrainTestGapConfig] = None):
        super().__init__(config or TrainTestGapConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: TrainTestGapConfig = self.config
        if context.model is None:
            return self._not_applicable("Для анализа train/test gap требуется модель.", "Передайте model в ProfilingContext.")

        X_train, y_train, X_test, y_test, error = _get_train_test_data(context)
        if error:
            return self._not_applicable(error, "Передайте train/test разбиение в ProfilingContext.splits.")

        task = _resolve_task(cfg.task, y_test)
        metric = _normalize_metric(cfg.metric, task)
        direction = _metric_direction(metric, cfg.direction if metric not in _LOWER_IS_BETTER else None)

        try:
            train_values, train_notes, _ = _calculate_metrics(
                model=context.model,
                X=X_train,
                y=y_train,
                task=task,
                metrics=[metric],
                average=cfg.average,
                use_proba_if_available=True,
            )
            test_values, test_notes, _ = _calculate_metrics(
                model=context.model,
                X=X_test,
                y=y_test,
                task=task,
                metrics=[metric],
                average=cfg.average,
                use_proba_if_available=True,
            )
        except Exception as error:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={},
                evidence={"error_type": type(error).__name__, "details": str(error)},
                message="Не удалось рассчитать train/test gap.",
                recommendation="Проверьте модель и train/test признаки.",
            )

        if metric not in train_values or metric not in test_values:
            return self._result(
                status=CheckStatus.WARN,
                severity=Severity.low,
                metrics={"metric_name": metric, "task_resolved": task},
                evidence={"notes": train_notes + test_notes},
                message=f"Метрика {metric} не рассчитана для train/test gap.",
                recommendation="Проверьте настройки метрики и доступность вероятностей.",
            )

        train_metric = train_values[metric]
        test_metric = test_values[metric]
        gap = train_metric - test_metric if direction == "higher_is_better" else test_metric - train_metric
        gap = max(float(gap), 0.0)

        if gap >= cfg.fail_gap:
            status, severity = CheckStatus.FAIL, Severity.high
        elif gap >= cfg.warn_gap:
            status, severity = CheckStatus.WARN, Severity.medium
        else:
            status, severity = CheckStatus.OK, Severity.low

        message = "Существенного разрыва между train и test не обнаружено." if status == CheckStatus.OK else "Обнаружен заметный разрыв качества между train и test."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте переобучение: регуляризацию, ограничение сложности модели "
            "и подбор гиперпараметров. Отдельно проверьте leakage, drift, дубликаты "
            "и корректность train/test разбиения."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "metric_train": train_metric,
                "metric_test": test_metric,
                "gap": gap,
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
            },
            evidence={
                "metric_name": metric,
                "direction": direction,
                "task_resolved": task,
                "notes": train_notes + test_notes,
            },
            message=message,
            recommendation=recommendation,
        )


class BaselineComparisonConfig(ModelQualityCheckConfig):
    task: TaskType = "auto"

    metric: MetricName = "f1"
    average: Literal["binary", "macro", "weighted"] = "weighted"
    direction: Literal["higher_is_better", "lower_is_better"] = "higher_is_better"

    min_improvement_warn: float = 0.01
    min_improvement_fail: float = 0.0

    baseline_strategy: str = "most_frequent"
    require_test_split: bool = True


class BaselineComparisonCheck(ModelQualityCheck):
    """
    Сравнивает модель с простым baseline.

    Baseline обучается на train и оценивается на test.
    """
    check_id = "model.quality.baseline_comparison"
    check_name = "Сравнение с baseline"

    def __init__(self, config: Optional[BaselineComparisonConfig] = None):
        super().__init__(config or BaselineComparisonConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: BaselineComparisonConfig = self.config
        if context.model is None:
            return self._not_applicable("Для сравнения с baseline требуется модель.", "Передайте model в ProfilingContext.")

        X_train, y_train, X_test, y_test, error = _get_train_test_data(context)
        if error:
            return self._not_applicable(error, "Передайте train/test разбиение в ProfilingContext.splits.")

        task = _resolve_task(cfg.task, y_test)
        metric = _normalize_metric(cfg.metric, task)
        direction = _metric_direction(metric, cfg.direction if metric not in _LOWER_IS_BETTER else None)

        if task == "classification":
            baseline = DummyClassifier(strategy=cfg.baseline_strategy)
        else:
            strategy = cfg.baseline_strategy if cfg.baseline_strategy in {"mean", "median"} else "mean"
            baseline = DummyRegressor(strategy=strategy)

        try:
            baseline.fit(X_train, y_train)
            model_values, model_notes, _ = _calculate_metrics(
                model=context.model,
                X=X_test,
                y=y_test,
                task=task,
                metrics=[metric],
                average=cfg.average,
            )
            baseline_values, baseline_notes, _ = _calculate_metrics(
                model=baseline,
                X=X_test,
                y=y_test,
                task=task,
                metrics=[metric],
                average=cfg.average,
            )
        except Exception as error:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={},
                evidence={"error_type": type(error).__name__, "details": str(error)},
                message="Не удалось сравнить модель с baseline.",
                recommendation="Проверьте модель, данные и baseline_strategy.",
            )

        if metric not in model_values or metric not in baseline_values:
            return self._result(
                status=CheckStatus.WARN,
                severity=Severity.low,
                metrics={"metric_name": metric, "task_resolved": task},
                evidence={"notes": model_notes + baseline_notes},
                message=f"Метрика {metric} не рассчитана для сравнения с baseline.",
                recommendation="Проверьте настройки метрики.",
            )

        model_score = model_values[metric]
        baseline_score = baseline_values[metric]
        improvement = model_score - baseline_score if direction == "higher_is_better" else baseline_score - model_score

        if improvement <= cfg.min_improvement_fail:
            status, severity = CheckStatus.FAIL, Severity.high
        elif improvement <= cfg.min_improvement_warn:
            status, severity = CheckStatus.WARN, Severity.medium
        else:
            status, severity = CheckStatus.OK, Severity.low

        message = "Модель заметно лучше простого baseline." if status == CheckStatus.OK else "Модель слабо превосходит простой baseline или не превосходит его."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте информативность признаков, постановку задачи и baseline. "
            "Если data-checks не находят явной причины, попробуйте другой класс модели, "
            "feature engineering и подбор гиперпараметров."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "metric_model": model_score,
                "metric_baseline": baseline_score,
                "improvement": float(improvement),
                "metric_name": metric,
            },
            evidence={
                "baseline_strategy": cfg.baseline_strategy,
                "task_resolved": task,
                "direction": direction,
                "notes": model_notes + baseline_notes,
            },
            message=message,
            recommendation=recommendation,
        )


class PredictionSanityConfig(ModelQualityCheckConfig):
    task: TaskType = "auto"
    require_test_split: bool = True

    dominant_class_share_warn: float = 0.95
    dominant_class_share_fail: float = 0.99

    proba_extreme_eps: float = 0.01
    proba_extreme_share_warn: float = 0.90
    proba_extreme_share_fail: float = 0.98

    regression_bounds: Optional[tuple[float, float]] = None


class PredictionSanityCheck(ModelQualityCheck):
    """
    Проверяет базовую корректность предсказаний.

    Ищет NaN/inf, константные прогнозы, доминирующий класс и выход за bounds.
    """
    check_id = "model.quality.prediction_sanity"
    check_name = "Проверка предсказаний"

    def __init__(self, config: Optional[PredictionSanityConfig] = None):
        super().__init__(config or PredictionSanityConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: PredictionSanityConfig = self.config
        if context.model is None:
            return self._not_applicable("Для проверки предсказаний требуется модель.", "Передайте model в ProfilingContext.")

        X_eval, y_eval, error = _get_eval_data(context, require_test_split=cfg.require_test_split)
        if error:
            return self._not_applicable(error, "Передайте тестовое разбиение или отключите require_test_split.")

        task = _resolve_task(cfg.task, y_eval)
        try:
            y_pred = np.asarray(context.model.predict(X_eval))
        except Exception as error:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={},
                evidence={"error_type": type(error).__name__, "details": str(error)},
                message="Модель не смогла построить предсказания.",
                recommendation="Проверьте, обучена ли модель и совпадают ли признаки.",
            )

        has_nan = bool(pd.isna(y_pred).any())
        has_inf = bool(np.isinf(y_pred.astype(float)).any()) if np.issubdtype(y_pred.dtype, np.number) else False

        metrics: dict[str, Any] = {
            "has_nan_pred": has_nan,
            "has_inf_pred": has_inf,
            "n_used": int(len(y_pred)),
            "task_resolved": task,
        }
        evidence: dict[str, Any] = {"examples_problematic": []}

        status, severity = CheckStatus.OK, Severity.low
        if has_nan or has_inf:
            status, severity = CheckStatus.FAIL, Severity.high

        if task == "classification":
            counts = pd.Series(y_pred).value_counts(dropna=False)
            dominant_share = float(counts.iloc[0] / len(y_pred)) if len(y_pred) else 0.0
            metrics["pred_unique_count"] = int(len(counts))
            metrics["dominant_class_share"] = dominant_share

            if dominant_share >= cfg.dominant_class_share_fail:
                status, severity = CheckStatus.FAIL, Severity.high
            elif dominant_share >= cfg.dominant_class_share_warn and status == CheckStatus.OK:
                status, severity = CheckStatus.WARN, Severity.medium

            proba, notes = _predict_proba(context.model, X_eval)
            evidence["notes"] = notes
            if proba is not None:
                max_proba = proba.max(axis=1)
                extreme_share = float((max_proba >= 1.0 - cfg.proba_extreme_eps).mean())
                metrics["proba_extreme_share"] = extreme_share
                if extreme_share >= cfg.proba_extreme_share_fail:
                    status, severity = CheckStatus.FAIL, Severity.high
                elif extreme_share >= cfg.proba_extreme_share_warn and status == CheckStatus.OK:
                    status, severity = CheckStatus.WARN, Severity.medium
        else:
            y_pred_num = y_pred.astype(float)
            pred_std = float(np.std(y_pred_num))
            pred_unique_count = int(pd.Series(y_pred_num).nunique(dropna=True))
            metrics["pred_std"] = pred_std
            metrics["pred_unique_count"] = pred_unique_count
            if pred_unique_count <= 1:
                status, severity = CheckStatus.FAIL, Severity.high
            if cfg.regression_bounds is not None:
                low, high = cfg.regression_bounds
                out_of_bounds_share = float(((y_pred_num < low) | (y_pred_num > high)).mean())
                metrics["out_of_bounds_share"] = out_of_bounds_share
                evidence["bounds_used"] = [low, high]
                if out_of_bounds_share > 0:
                    status, severity = CheckStatus.FAIL, Severity.high

        message = "Грубых проблем в предсказаниях не обнаружено." if status == CheckStatus.OK else "Обнаружены подозрительные свойства предсказаний модели."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте пайплайн признаков, соответствие схемы train/test, обучение модели, "
            "кодирование классов и распределение предсказаний."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics=metrics,
            evidence=evidence,
            message=message,
            recommendation=recommendation,
        )


class ThresholdReportConfig(ModelQualityCheckConfig):
    thresholds: Sequence[float] = Field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    metrics: Sequence[MetricName] = Field(default_factory=lambda: ["precision", "recall", "f1"])
    average: Literal["binary", "macro", "weighted"] = "weighted"
    positive_label: Optional[Any] = None

    require_proba: bool = True

    warn_if_best_f1_below: Optional[float] = None
    fail_if_best_f1_below: Optional[float] = None


class ThresholdReportCheck(ModelQualityCheck):
    """
    Считает precision/recall/f1 при разных порогах.

    Работает для бинарной классификации с predict_proba.
    """
    check_id = "model.quality.threshold_report"
    check_name = "Отчет по порогам классификации"

    def __init__(self, config: Optional[ThresholdReportConfig] = None):
        super().__init__(config or ThresholdReportConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: ThresholdReportConfig = self.config
        if context.model is None:
            return self._not_applicable("Для threshold report требуется модель.", "Передайте model в ProfilingContext.")

        X_eval, y_eval, error = _get_eval_data(context, require_test_split=True)
        if error:
            return self._not_applicable(error, "Передайте тестовое разбиение в ProfilingContext.splits.")

        if not _is_classification_target(y_eval):
            return self._not_applicable("Threshold report применим только к классификации.")

        labels = _class_labels(context.model, y_eval)
        if len(labels) != 2:
            return self._not_applicable("Threshold report сейчас поддерживает только бинарную классификацию.")

        proba, notes = _predict_proba(context.model, X_eval)
        if proba is None:
            status = CheckStatus.WARN if cfg.require_proba else CheckStatus.OK
            return self._result(
                status=status,
                severity=Severity.low,
                metrics={},
                evidence={"notes": notes},
                message="Вероятности модели недоступны для threshold report.",
                recommendation="Используйте модель с predict_proba или отключите проверку.",
            )

        positive_label = _positive_label(context.model, y_eval, cfg.positive_label)
        positive = _positive_proba(context.model, y_eval, proba, positive_label)
        if positive is None:
            return self._not_applicable("Не удалось определить вероятность положительного класса.")

        negative_label = labels[0] if labels[1] == positive_label else labels[1]
        metric_by_threshold: dict[str, list[float]] = {metric: [] for metric in cfg.metrics}
        best_threshold = None
        best_f1 = -1.0

        for threshold in cfg.thresholds:
            y_pred = np.where(positive >= threshold, positive_label, negative_label)
            values: dict[str, float] = {}
            if "precision" in cfg.metrics:
                values["precision"] = float(precision_score(y_eval, y_pred, average=cfg.average, pos_label=positive_label, zero_division=0))
            if "recall" in cfg.metrics:
                values["recall"] = float(recall_score(y_eval, y_pred, average=cfg.average, pos_label=positive_label, zero_division=0))
            if "f1" in cfg.metrics:
                values["f1"] = float(f1_score(y_eval, y_pred, average=cfg.average, pos_label=positive_label, zero_division=0))
            for metric in cfg.metrics:
                metric_by_threshold[metric].append(values.get(metric, float("nan")))
            f1_value = values.get("f1")
            if f1_value is not None and f1_value > best_f1:
                best_f1 = f1_value
                best_threshold = float(threshold)

        status, severity = CheckStatus.OK, Severity.low
        if cfg.fail_if_best_f1_below is not None and best_f1 < cfg.fail_if_best_f1_below:
            status, severity = CheckStatus.FAIL, Severity.high
        elif cfg.warn_if_best_f1_below is not None and best_f1 < cfg.warn_if_best_f1_below:
            status, severity = CheckStatus.WARN, Severity.medium

        message = "Пороговый анализ выполнен, критичных проблем не обнаружено." if status == CheckStatus.OK else "Лучшее значение F1 по порогам ниже заданного уровня."
        recommendation = "" if status == CheckStatus.OK else (
            "Подберите рабочий порог под целевую метрику и цену ошибок. "
            "Дополнительно проверьте калибровку вероятностей, дисбаланс классов "
            "и качество признаков."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "best_threshold": best_threshold,
                "best_metric_value": best_f1,
                "metric_by_threshold": metric_by_threshold,
            },
            evidence={"thresholds": list(cfg.thresholds), "notes": notes},
            message=message,
            recommendation=recommendation,
        )


DEFAULT_MODEL_QUALITY_CHECKS: tuple[type[ModelQualityCheck], ...] = (
    BasicMetricsCheck,
    TrainTestGapCheck,
    BaselineComparisonCheck,
    PredictionSanityCheck,
    ThresholdReportCheck,
)
