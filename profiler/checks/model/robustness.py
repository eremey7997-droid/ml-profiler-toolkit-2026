from __future__ import annotations

from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.base import clone
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from profiler.checks.model.quality import (
    _calculate_metrics,
    _class_labels,
    _get_eval_data,
    _is_classification_target,
    _metric_direction,
    _normalize_metric,
    _positive_label,
    _positive_proba,
    _predict_proba,
    _resolve_task,
)
from profiler.core.base import Check
from profiler.core.context import ProfilingContext
from profiler.core.types import CheckResult, CheckStatus, Severity


class ModelRobustnessCheckConfig(BaseModel):
    """
    Базовый конфиг для проверок устойчивости модели.

    Используется как общий предок для конкретных robustness checks.
    """
    model_config = ConfigDict(extra="forbid")


class ModelRobustnessCheck(Check):
    """
    Базовый класс для model.robustness checks.

    Хранит config и собирает CheckResult в едином формате.
    """

    check_id: str = "model.robustness.base"
    check_name: str = "Проверка устойчивости модели"
    tags: tuple[str, ...] = ("model", "robustness")

    def __init__(self, config: Optional[ModelRobustnessCheckConfig] = None):
        self.config = config or ModelRobustnessCheckConfig()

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


def _sample_xy(X: pd.DataFrame, y: pd.Series, max_rows: Optional[int], random_state: int) -> tuple[pd.DataFrame, pd.Series]:
    if max_rows is None or len(X) <= max_rows:
        return X.copy(), y.copy()
    sampled_index = X.sample(n=max_rows, random_state=random_state).index
    return X.loc[sampled_index].copy(), y.loc[sampled_index].copy()


def _status_by_variability(value_std: float, value_range: float, warn_std: float, fail_std: float, warn_range: Optional[float] = None, fail_range: Optional[float] = None) -> tuple[CheckStatus, Severity]:
    range_warn = warn_range if warn_range is not None else float("inf")
    range_fail = fail_range if fail_range is not None else float("inf")
    if value_std >= fail_std or value_range >= range_fail:
        return CheckStatus.FAIL, Severity.high
    if value_std >= warn_std or value_range >= range_warn:
        return CheckStatus.WARN, Severity.medium
    return CheckStatus.OK, Severity.low


def _fit_predict_metric(
    *,
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    task: Literal["classification", "regression"],
    metric: str,
    average: Literal["binary", "macro", "weighted"],
) -> tuple[float, list[str]]:
    estimator = clone(model)
    estimator.fit(X_train, y_train)
    values, notes, _ = _calculate_metrics(
        model=estimator,
        X=X_eval,
        y=y_eval,
        task=task,
        metrics=[metric],
        average=average,
        use_proba_if_available=True,
    )
    if metric not in values:
        raise ValueError(f"Метрика {metric} не была рассчитана.")
    return float(values[metric]), notes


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


class CVStabilityConfig(ModelRobustnessCheckConfig):
    task: TaskType = "auto"
    metric: MetricName = "f1"

    cv_folds: int = 5
    shuffle: bool = True
    random_state: int = 42

    average: Literal["binary", "macro", "weighted"] = "weighted"

    warn_std: float = 0.03
    fail_std: float = 0.08

    warn_range: float = 0.10
    fail_range: float = 0.20

    max_rows: Optional[int] = 200_000
    require_y: bool = True


class CVStabilityCheck(ModelRobustnessCheck):
    """
    Проверяет стабильность метрики на кросс-валидации.

    Переобучает clone модели на каждом фолде и анализирует разброс метрики.
    """
    check_id = "model.robustness.cv_stability"
    check_name = "Стабильность на кросс-валидации"

    def __init__(self, config: Optional[CVStabilityConfig] = None):
        super().__init__(config or CVStabilityConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: CVStabilityConfig = self.config
        if context.model is None:
            return self._not_applicable("Для CV stability требуется модель.", "Передайте model в ProfilingContext.")
        if context.y is None:
            return self._not_applicable("Для CV stability требуется целевая переменная y.", "Передайте y в ProfilingContext.")

        X, y = _sample_xy(context.X, context.y, cfg.max_rows, cfg.random_state)
        if len(X) < 2:
            return self._not_applicable("Недостаточно строк для кросс-валидации.")

        task = _resolve_task(cfg.task, y)
        metric = _normalize_metric(cfg.metric, task)

        if task == "classification":
            class_counts = y.value_counts()
            folds = min(cfg.cv_folds, int(class_counts.min()))
            if folds < 2:
                return self._not_applicable("Недостаточно объектов в каждом классе для StratifiedKFold.")
            splitter = StratifiedKFold(n_splits=folds, shuffle=cfg.shuffle, random_state=cfg.random_state if cfg.shuffle else None)
            split_iter = splitter.split(X, y)
        else:
            folds = min(cfg.cv_folds, len(X))
            if folds < 2:
                return self._not_applicable("Недостаточно строк для KFold.")
            splitter = KFold(n_splits=folds, shuffle=cfg.shuffle, random_state=cfg.random_state if cfg.shuffle else None)
            split_iter = splitter.split(X)

        scores: list[float] = []
        notes: list[str] = []
        try:
            for train_idx, valid_idx in split_iter:
                score, local_notes = _fit_predict_metric(
                    model=context.model,
                    X_train=X.iloc[train_idx],
                    y_train=y.iloc[train_idx],
                    X_eval=X.iloc[valid_idx],
                    y_eval=y.iloc[valid_idx],
                    task=task,
                    metric=metric,
                    average=cfg.average,
                )
                scores.append(score)
                notes.extend(local_notes)
        except Exception as error:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={},
                evidence={"error_type": type(error).__name__, "details": str(error)},
                message="Не удалось выполнить CV stability.",
                recommendation="Проверьте, можно ли клонировать и переобучать модель на переданных данных.",
            )

        score_std = float(np.std(scores, ddof=0))
        score_range = float(max(scores) - min(scores)) if scores else 0.0
        status, severity = _status_by_variability(score_std, score_range, cfg.warn_std, cfg.fail_std, cfg.warn_range, cfg.fail_range)

        message = "Метрика на фолдах стабильна." if status == CheckStatus.OK else "Метрика заметно меняется между фолдами."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте стратификацию/разбиение, объем данных, выбросы, дисбаланс "
            "и устойчивость модели к составу выборки. Если data-причина не найдена, "
            "усильте регуляризацию или ограничьте сложность модели."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "cv_mean": float(np.mean(scores)),
                "cv_std": score_std,
                "cv_min": float(min(scores)),
                "cv_max": float(max(scores)),
                "cv_range": score_range,
                "n_used": int(len(X)),
                "folds": int(folds),
            },
            evidence={"scores": scores, "metric_name": metric, "task_resolved": task, "notes": notes[:10]},
            message=message,
            recommendation=recommendation,
        )


class BootstrapStabilityConfig(ModelRobustnessCheckConfig):
    task: TaskType = "auto"
    metric: MetricName = "f1"

    n_runs: int = 10
    test_size: float = 0.2
    random_state: int = 42

    average: Literal["binary", "macro", "weighted"] = "weighted"

    warn_std: float = 0.03
    fail_std: float = 0.08

    max_rows: Optional[int] = 200_000


class BootstrapStabilityCheck(ModelRobustnessCheck):
    """
    Проверяет стабильность на повторных случайных разбиениях.

    Модель переобучается на каждом split, затем анализируется разброс метрики.
    """
    check_id = "model.robustness.bootstrap_stability"
    check_name = "Стабильность на повторных разбиениях"

    def __init__(self, config: Optional[BootstrapStabilityConfig] = None):
        super().__init__(config or BootstrapStabilityConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: BootstrapStabilityConfig = self.config
        if context.model is None:
            return self._not_applicable("Для repeated split stability требуется модель.", "Передайте model в ProfilingContext.")
        if context.y is None:
            return self._not_applicable("Для repeated split stability требуется y.", "Передайте y в ProfilingContext.")

        X, y = _sample_xy(context.X, context.y, cfg.max_rows, cfg.random_state)
        if len(X) < 4:
            return self._not_applicable("Недостаточно строк для повторных разбиений.")

        task = _resolve_task(cfg.task, y)
        metric = _normalize_metric(cfg.metric, task)
        stratify = y if task == "classification" and y.value_counts().min() >= 2 else None

        scores: list[float] = []
        notes: list[str] = []
        try:
            for run_idx in range(cfg.n_runs):
                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=cfg.test_size,
                    random_state=cfg.random_state + run_idx,
                    stratify=stratify,
                )
                score, local_notes = _fit_predict_metric(
                    model=context.model,
                    X_train=X_train,
                    y_train=y_train,
                    X_eval=X_test,
                    y_eval=y_test,
                    task=task,
                    metric=metric,
                    average=cfg.average,
                )
                scores.append(score)
                notes.extend(local_notes)
        except Exception as error:
            return self._result(
                status=CheckStatus.FAIL,
                severity=Severity.high,
                metrics={},
                evidence={"error_type": type(error).__name__, "details": str(error)},
                message="Не удалось выполнить repeated split stability.",
                recommendation="Проверьте модель, данные и возможность переобучения.",
            )

        score_std = float(np.std(scores, ddof=0))
        score_range = float(max(scores) - min(scores)) if scores else 0.0
        status, severity = _status_by_variability(score_std, score_range, cfg.warn_std, cfg.fail_std)

        message = "Метрика на повторных разбиениях стабильна." if status == CheckStatus.OK else "Метрика заметно меняется на повторных разбиениях."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте достаточность объема данных, стратификацию и чувствительность "
            "к отдельным наблюдениям. Если data-дефекты не объясняют разброс, "
            "проверьте регуляризацию и стабильность алгоритма."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "mean": float(np.mean(scores)),
                "std": score_std,
                "min": float(min(scores)),
                "max": float(max(scores)),
                "range": score_range,
                "n_runs": int(cfg.n_runs),
            },
            evidence={"scores": scores, "test_size": cfg.test_size, "metric_name": metric, "notes": notes[:10]},
            message=message,
            recommendation=recommendation,
        )


class NoiseSensitivityConfig(ModelRobustnessCheckConfig):
    task: TaskType = "auto"
    metric: MetricName = "f1"

    numeric_columns: Optional[Sequence[str]] = None
    noise_mode: Literal["gaussian", "round"] = "gaussian"

    noise_scale: float = 0.01
    round_decimals: int = 2

    warn_drop: float = 0.03
    fail_drop: float = 0.08

    average: Literal["binary", "macro", "weighted"] = "weighted"
    require_test_split: bool = True

    max_cols_in_evidence: int = 50


class NoiseSensitivityCheck(ModelRobustnessCheck):
    """
    Проверяет чувствительность модели к небольшому изменению числовых признаков.

    Сравнивает метрику на исходных и зашумленных данных.
    """
    check_id = "model.robustness.noise_sensitivity"
    check_name = "Чувствительность к шуму"

    def __init__(self, config: Optional[NoiseSensitivityConfig] = None):
        super().__init__(config or NoiseSensitivityConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: NoiseSensitivityConfig = self.config
        if context.model is None:
            return self._not_applicable("Для noise sensitivity требуется модель.", "Передайте model в ProfilingContext.")

        X_eval, y_eval, error = _get_eval_data(context, require_test_split=cfg.require_test_split)
        if error:
            return self._not_applicable(error, "Передайте тестовое разбиение или отключите require_test_split.")

        task = _resolve_task(cfg.task, y_eval)
        metric = _normalize_metric(cfg.metric, task)
        direction = _metric_direction(metric, None)

        columns = list(cfg.numeric_columns) if cfg.numeric_columns else [
            column for column in X_eval.columns if pd.api.types.is_numeric_dtype(X_eval[column])
        ]
        missing = [column for column in columns if column not in X_eval.columns]
        if missing:
            raise ValueError(f"В numeric_columns указаны отсутствующие колонки: {missing}")
        if not columns:
            return self._not_applicable("В данных нет числовых колонок для добавления шума.")

        X_noisy = X_eval.copy()
        rng = np.random.default_rng(42)
        for column in columns:
            values = pd.to_numeric(X_noisy[column], errors="coerce")
            if cfg.noise_mode == "gaussian":
                std = float(values.std(ddof=0))
                scale = cfg.noise_scale * (std if std > 0 else 1.0)
                X_noisy[column] = values + rng.normal(0.0, scale, size=len(values))
            else:
                X_noisy[column] = values.round(cfg.round_decimals)

        try:
            original_score, original_notes = _score_existing_model(
                model=context.model,
                X=X_eval,
                y=y_eval,
                task=task,
                metric=metric,
                average=cfg.average,
            )
            noisy_score, noisy_notes = _score_existing_model(
                model=context.model,
                X=X_noisy,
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
                message="Не удалось рассчитать чувствительность к шуму.",
                recommendation="Проверьте модель, признаки и выбранную метрику.",
            )

        drop = original_score - noisy_score if direction == "higher_is_better" else noisy_score - original_score
        drop = max(float(drop), 0.0)
        if drop >= cfg.fail_drop:
            status, severity = CheckStatus.FAIL, Severity.high
        elif drop >= cfg.warn_drop:
            status, severity = CheckStatus.WARN, Severity.medium
        else:
            status, severity = CheckStatus.OK, Severity.low

        message = "Модель устойчива к небольшому шуму в числовых признаках." if status == CheckStatus.OK else "Качество модели заметно меняется после небольшого шума."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте масштабирование признаков, обработку выбросов, регуляризацию "
            "и устойчивость модели к малым изменениям входных данных."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "metric_original": original_score,
                "metric_noisy": noisy_score,
                "drop": drop,
                "n_used": int(len(X_eval)),
            },
            evidence={
                "noise_mode": cfg.noise_mode,
                "noise_params": {"noise_scale": cfg.noise_scale, "round_decimals": cfg.round_decimals},
                "columns_used": columns[: cfg.max_cols_in_evidence],
                "metric_name": metric,
                "notes": (original_notes + noisy_notes)[:10],
            },
            message=message,
            recommendation=recommendation,
        )


class SubgroupMetricsConfig(ModelRobustnessCheckConfig):
    task: TaskType = "auto"
    metric: MetricName = "f1"
    direction: Literal["higher_is_better", "lower_is_better"] = "higher_is_better"

    groupby_columns: Sequence[str] = Field(min_length=1)
    min_group_size: int = 50
    top_k_groups: int = 20

    warn_if_worst_below: Optional[float] = None
    fail_if_worst_below: Optional[float] = None

    warn_if_worst_above: Optional[float] = None
    fail_if_worst_above: Optional[float] = None

    average: Literal["binary", "macro", "weighted"] = "weighted"
    require_test_split: bool = True


class SubgroupMetricsCheck(ModelRobustnessCheck):
    """
    Считает метрику по подгруппам данных.

    Помогает найти сегменты, где модель работает заметно хуже.
    """
    check_id = "model.robustness.subgroup_metrics"
    check_name = "Метрики по подгруппам"

    def __init__(self, config: SubgroupMetricsConfig):
        super().__init__(config)

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: SubgroupMetricsConfig = self.config
        if context.model is None:
            return self._not_applicable("Для subgroup metrics требуется модель.", "Передайте model в ProfilingContext.")

        X_eval, y_eval, error = _get_eval_data(context, require_test_split=cfg.require_test_split)
        if error:
            return self._not_applicable(error, "Передайте тестовое разбиение или отключите require_test_split.")

        missing = [column for column in cfg.groupby_columns if column not in X_eval.columns]
        if missing:
            raise ValueError(f"В groupby_columns указаны отсутствующие колонки: {missing}")

        task = _resolve_task(cfg.task, y_eval)
        metric = _normalize_metric(cfg.metric, task)
        direction = _metric_direction(metric, cfg.direction if metric not in {"mae", "rmse", "log_loss"} else None)

        try:
            overall_score, notes = _score_existing_model(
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
                message="Не удалось рассчитать общую метрику для subgroup metrics.",
                recommendation="Проверьте модель и выбранную метрику.",
            )

        rows = X_eval.copy()
        rows["_target"] = y_eval.to_numpy()
        group_scores: list[dict[str, Any]] = []
        for group_key, group_df in rows.groupby(list(cfg.groupby_columns), dropna=False):
            if len(group_df) < cfg.min_group_size:
                continue
            X_group = group_df.drop(columns=["_target"])
            y_group = pd.Series(group_df["_target"].to_numpy(), index=X_group.index)
            score, local_notes = _score_existing_model(
                model=context.model,
                X=X_group,
                y=y_group,
                task=task,
                metric=metric,
                average=cfg.average,
            )
            notes.extend(local_notes)
            key_value = group_key if isinstance(group_key, tuple) else (group_key,)
            group_scores.append({
                "group_key": {column: value for column, value in zip(cfg.groupby_columns, key_value)},
                "size": int(len(group_df)),
                "metric": score,
            })

        if not group_scores:
            return self._not_applicable("Нет подгрупп достаточного размера для расчета метрик.")

        if direction == "higher_is_better":
            worst_group = min(group_scores, key=lambda item: item["metric"])
            worst_score = float(worst_group["metric"])
            if cfg.fail_if_worst_below is not None and worst_score < cfg.fail_if_worst_below:
                status, severity = CheckStatus.FAIL, Severity.high
            elif cfg.warn_if_worst_below is not None and worst_score < cfg.warn_if_worst_below:
                status, severity = CheckStatus.WARN, Severity.medium
            else:
                status, severity = CheckStatus.OK, Severity.low
            worst_groups = sorted(group_scores, key=lambda item: item["metric"])[: cfg.top_k_groups]
        else:
            worst_group = max(group_scores, key=lambda item: item["metric"])
            worst_score = float(worst_group["metric"])
            if cfg.fail_if_worst_above is not None and worst_score > cfg.fail_if_worst_above:
                status, severity = CheckStatus.FAIL, Severity.high
            elif cfg.warn_if_worst_above is not None and worst_score > cfg.warn_if_worst_above:
                status, severity = CheckStatus.WARN, Severity.medium
            else:
                status, severity = CheckStatus.OK, Severity.low
            worst_groups = sorted(group_scores, key=lambda item: item["metric"], reverse=True)[: cfg.top_k_groups]

        message = "Критично слабых подгрупп не обнаружено." if status == CheckStatus.OK else "Обнаружены подгруппы с заметно худшей метрикой."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте размер и представительность проблемных сегментов, качество данных "
            "в этих сегментах и необходимость отдельной настройки признаков или порога."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics={
                "overall_metric": overall_score,
                "worst_group_metric": worst_score,
                "worst_group_size": int(worst_group["size"]),
                "groups_evaluated": int(len(group_scores)),
            },
            evidence={"worst_groups": worst_groups, "groupby_columns": list(cfg.groupby_columns), "metric_name": metric, "notes": notes[:10]},
            message=message,
            recommendation=recommendation,
        )


class CalibrationCheckConfig(ModelRobustnessCheckConfig):
    method: Literal["brier", "ece", "both"] = "brier"
    n_bins: int = 10

    warn_brier: Optional[float] = None
    fail_brier: Optional[float] = None

    warn_ece: Optional[float] = None
    fail_ece: Optional[float] = None

    require_proba: bool = True
    require_test_split: bool = True


class CalibrationCheck(ModelRobustnessCheck):
    """
    Проверяет калибровку вероятностей бинарной классификации.

    Считает Brier score и/или ECE по вероятности положительного класса.
    """
    check_id = "model.robustness.calibration_check"
    check_name = "Калибровка вероятностей"

    def __init__(self, config: Optional[CalibrationCheckConfig] = None):
        super().__init__(config or CalibrationCheckConfig())

    def run(self, context: ProfilingContext) -> CheckResult:
        cfg: CalibrationCheckConfig = self.config
        if context.model is None:
            return self._not_applicable("Для проверки калибровки требуется модель.", "Передайте model в ProfilingContext.")

        X_eval, y_eval, error = _get_eval_data(context, require_test_split=cfg.require_test_split)
        if error:
            return self._not_applicable(error, "Передайте тестовое разбиение или отключите require_test_split.")
        if not _is_classification_target(y_eval):
            return self._not_applicable("Калибровка вероятностей применима только к классификации.")

        labels = _class_labels(context.model, y_eval)
        if len(labels) != 2:
            return self._not_applicable("Калибровка сейчас поддерживает только бинарную классификацию.")

        proba, notes = _predict_proba(context.model, X_eval)
        if proba is None:
            status = CheckStatus.WARN if cfg.require_proba else CheckStatus.OK
            return self._result(
                status=status,
                severity=Severity.low,
                metrics={},
                evidence={"notes": notes},
                message="Вероятности модели недоступны для проверки калибровки.",
                recommendation="Используйте модель с predict_proba или отключите проверку.",
            )

        positive_label = _positive_label(context.model, y_eval, None)
        positive = _positive_proba(context.model, y_eval, proba, positive_label)
        if positive is None:
            return self._not_applicable("Не удалось определить вероятность положительного класса.")

        y_binary = (pd.Series(y_eval).to_numpy() == positive_label).astype(int)
        metrics: dict[str, Any] = {"n_bins": cfg.n_bins, "n_used": int(len(y_binary))}

        if cfg.method in {"brier", "both"}:
            metrics["brier_score"] = float(brier_score_loss(y_binary, positive))

        if cfg.method in {"ece", "both"}:
            bins = np.linspace(0.0, 1.0, cfg.n_bins + 1)
            bin_ids = np.digitize(positive, bins[1:-1], right=True)
            ece = 0.0
            for bin_id in range(cfg.n_bins):
                mask = bin_ids == bin_id
                if not np.any(mask):
                    continue
                bin_confidence = float(np.mean(positive[mask]))
                bin_accuracy = float(np.mean(y_binary[mask]))
                ece += float(np.mean(mask)) * abs(bin_accuracy - bin_confidence)
            metrics["ece"] = float(ece)

        status, severity = CheckStatus.OK, Severity.low
        if "brier_score" in metrics:
            if cfg.fail_brier is not None and metrics["brier_score"] > cfg.fail_brier:
                status, severity = CheckStatus.FAIL, Severity.high
            elif cfg.warn_brier is not None and metrics["brier_score"] > cfg.warn_brier:
                status, severity = CheckStatus.WARN, Severity.medium
        if "ece" in metrics:
            if cfg.fail_ece is not None and metrics["ece"] > cfg.fail_ece:
                status, severity = CheckStatus.FAIL, Severity.high
            elif cfg.warn_ece is not None and metrics["ece"] > cfg.warn_ece and status == CheckStatus.OK:
                status, severity = CheckStatus.WARN, Severity.medium

        message = "Критичных проблем калибровки вероятностей не обнаружено." if status == CheckStatus.OK else "Вероятности модели выглядят плохо откалиброванными."
        recommendation = "" if status == CheckStatus.OK else (
            "Проверьте калибровочную выборку, дисбаланс классов и применимость "
            "calibration-процедур. После калибровки отдельно подберите рабочий порог."
        )

        return self._result(
            status=status,
            severity=severity,
            metrics=metrics,
            evidence={"notes": notes},
            message=message,
            recommendation=recommendation,
        )


DEFAULT_MODEL_ROBUSTNESS_CHECKS: tuple[type[ModelRobustnessCheck], ...] = (
    CVStabilityCheck,
    BootstrapStabilityCheck,
    NoiseSensitivityCheck,
    CalibrationCheck,
)
