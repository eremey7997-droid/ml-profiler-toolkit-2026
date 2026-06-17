from __future__ import annotations

from typing import Any, Optional, Sequence, Literal

from pydantic import ConfigDict

from profiler.core.base import Suite, SuiteConfig, run_checks_safely
from profiler.core.context import ProfilingContext
from profiler.report.run_report import RunReport

# Проверки качества модели
from profiler.checks.model.quality import (
    BasicMetricsCheck, BasicMetricsConfig,
    TrainTestGapCheck, TrainTestGapConfig,
    BaselineComparisonCheck, BaselineComparisonConfig,
    PredictionSanityCheck, PredictionSanityConfig,
    ThresholdReportCheck, ThresholdReportConfig,
)

# Проверки устойчивости модели
from profiler.checks.model.robustness import (
    CVStabilityCheck, CVStabilityConfig,
    BootstrapStabilityCheck, BootstrapStabilityConfig,
    NoiseSensitivityCheck, NoiseSensitivityConfig,
    SubgroupMetricsCheck, SubgroupMetricsConfig,
    CalibrationCheck, CalibrationCheckConfig,
)

# Проверки интерпретируемости модели
from profiler.checks.model.interpretability import (
    PermutationImportanceCheck, PermutationImportanceConfig,
    TopFeaturesSanityCheck, TopFeaturesSanityConfig,
    ErrorSlicesCheck, ErrorSlicesConfig,
    ResidualAnalysisCheck, ResidualAnalysisConfig,
)

class ModelSuiteBaseConfig(SuiteConfig):
    model_config = ConfigDict(extra="forbid")

    max_rows: Optional[int] = None
    sample_size: Optional[int] = None
    random_state: int = 42

    include_checks: Optional[Sequence[str]] = None
    exclude_checks: Optional[Sequence[str]] = None

    task: Literal["auto", "classification", "regression"] = "auto"


class ModelSuiteBasicConfig(ModelSuiteBaseConfig):
    """
    Конфиг базового сценария оценки модели.

    Дополнительно:
    - key_metric: по какой метрике определять status/severity (например f1 или roc_auc)
    - enable_threshold_report: включать ли threshold sweep (только для классификации)
    """
    key_metric: Optional[str] = None
    enable_threshold_report: bool = False

    warn_if_below: Optional[float] = None
    fail_if_below: Optional[float] = None

    gap_warn: float = 0.05
    gap_fail: float = 0.15

    improvement_warn: float = 0.01
    improvement_fail: float = 0.0


class ModelSuiteExtendedConfig(ModelSuiteBaseConfig):
    """
    Конфиг расширенного сценария оценки модели.

    Дополнительно:
    - enable_calibration: включать ли калибровку (только cls с proba)
    - enable_noise_sensitivity: включать ли шум (может быть дорогим)
    - subgroup_columns / slice_columns: если заданы, включаем subgroup/slices checks
    """
    key_metric: Optional[str] = None
    enable_threshold_report: bool = False
    warn_if_below: Optional[float] = None
    fail_if_below: Optional[float] = None

    gap_warn: float = 0.05
    gap_fail: float = 0.15

    improvement_warn: float = 0.01
    improvement_fail: float = 0.0

    enable_calibration: bool = True
    enable_noise_sensitivity: bool = True

    cv_folds: int = 5
    cv_warn_std: float = 0.03
    cv_fail_std: float = 0.08

    bootstrap_runs: int = 10
    bootstrap_warn_std: float = 0.03
    bootstrap_fail_std: float = 0.08

    perm_importance_top_n: int = 20
    perm_repeats: int = 3

    subgroup_columns: Optional[Sequence[str]] = None
    slice_columns: Optional[Sequence[str]] = None

def _filter_checks(checks: list[Any], include: Optional[Sequence[str]], exclude: Optional[Sequence[str]]) -> list[Any]:
    if include:
        include_set = set(include)
        checks = [c for c in checks if getattr(c, "check_id", "") in include_set]
    if exclude:
        exclude_set = set(exclude)
        checks = [c for c in checks if getattr(c, "check_id", "") not in exclude_set]
    return checks


def _build_report(*, suite_name: str, config: ModelSuiteBaseConfig, context: ProfilingContext, checks: list[Any]) -> RunReport:
    """
    Запускает проверки и собирает отчет model-suite.

    Принимает имя suite, конфиг, контекст и список checks. Возвращает RunReport.
    """
    results = run_checks_safely(checks, context)
    return RunReport.from_results(
        suite_name=suite_name,
        results=results,
        metadata={
            "suite_type": "model",
            "config": config.model_dump(mode="json"),
        },
    )

class ModelSuiteBasic(Suite):
    """
    ModelSuiteBasic: минимальный набор для ответа:
    - "качество модели в порядке?"
    - "есть ли переобучение (train-test gap)?"
    - "лучше ли модель, чем базовый baseline?"
    - "не сломан ли пайплайн предсказаний?"

    Пайплайн:
    - basic_metrics
    - train_vs_test_gap
    - baseline_comparison
    - prediction_sanity
    - threshold_report (опционально)
    """

    def __init__(self, config: Optional[ModelSuiteBasicConfig] = None):
        self.config = config or ModelSuiteBasicConfig()

    def build_checks(self) -> list[Any]:
        cfg = self.config

        checks: list[Any] = [
            BasicMetricsCheck(BasicMetricsConfig(
                task=cfg.task,
                key_metric=cfg.key_metric,
                warn_if_below=cfg.warn_if_below,
                fail_if_below=cfg.fail_if_below,
            )),
            TrainTestGapCheck(TrainTestGapConfig(
                task=cfg.task,
                warn_gap=cfg.gap_warn,
                fail_gap=cfg.gap_fail,
            )),
            BaselineComparisonCheck(BaselineComparisonConfig(
                task=cfg.task,
                min_improvement_warn=cfg.improvement_warn,
                min_improvement_fail=cfg.improvement_fail,
            )),
            PredictionSanityCheck(PredictionSanityConfig(
                task=cfg.task,
            )),
        ]

        if cfg.enable_threshold_report:
            checks.append(ThresholdReportCheck(ThresholdReportConfig()))

        return _filter_checks(checks, cfg.include_checks, cfg.exclude_checks)

    def run(self, context: ProfilingContext) -> RunReport:
        """
        Запускает базовый профиль модели.

        Принимает ProfilingContext. Возвращает RunReport с quality-проверками.
        """
        return _build_report(
            suite_name="model.basic",
            config=self.config,
            context=context,
            checks=self.build_checks(),
        )

class ModelSuiteExtended(Suite):
    """
    ModelSuiteExtended: расширенный профиль.
    Включает:
    - весь ModelSuiteBasic
    - checks устойчивости (CV/Bootstrap/Noise/Calibration/Subgroup)
    - checks интерпретируемости (важность признаков, срезы ошибок, остатки)

    Важно:
    - часть checks требует обязательных параметров (groupby/slice columns),
      поэтому включается только если такие колонки заданы в конфиге.
    """

    def __init__(self, config: Optional[ModelSuiteExtendedConfig] = None):
        self.config = config or ModelSuiteExtendedConfig()

    def build_checks(self) -> list[Any]:
        cfg = self.config

        basic_suite = ModelSuiteBasic(ModelSuiteBasicConfig(
            task=cfg.task,
            max_rows=cfg.max_rows,
            sample_size=cfg.sample_size,
            random_state=cfg.random_state,
            include_checks=None,
            exclude_checks=None,
            key_metric=cfg.key_metric,
            enable_threshold_report=cfg.enable_threshold_report,
            warn_if_below=cfg.warn_if_below,
            fail_if_below=cfg.fail_if_below,
            gap_warn=cfg.gap_warn,
            gap_fail=cfg.gap_fail,
            improvement_warn=cfg.improvement_warn,
            improvement_fail=cfg.improvement_fail,
        ))
        checks: list[Any] = basic_suite.build_checks()

        checks.extend([
            CVStabilityCheck(CVStabilityConfig(
                task=cfg.task,
                cv_folds=cfg.cv_folds,
                warn_std=cfg.cv_warn_std,
                fail_std=cfg.cv_fail_std,
                random_state=cfg.random_state,
                max_rows=cfg.max_rows,
            )),
            BootstrapStabilityCheck(BootstrapStabilityConfig(
                task=cfg.task,
                n_runs=cfg.bootstrap_runs,
                warn_std=cfg.bootstrap_warn_std,
                fail_std=cfg.bootstrap_fail_std,
                random_state=cfg.random_state,
                max_rows=cfg.max_rows,
            )),
        ])

        if cfg.enable_noise_sensitivity:
            checks.append(NoiseSensitivityCheck(NoiseSensitivityConfig(
                task=cfg.task,
                require_test_split=True,
            )))

        if cfg.enable_calibration:
            checks.append(CalibrationCheck(CalibrationCheckConfig(
                require_test_split=True,
                require_proba=True,
            )))

        if cfg.subgroup_columns:
            checks.append(SubgroupMetricsCheck(SubgroupMetricsConfig(
                task=cfg.task,
                groupby_columns=list(cfg.subgroup_columns),
            )))

        checks.append(PermutationImportanceCheck(PermutationImportanceConfig(
            task=cfg.task,
            n_repeats=cfg.perm_repeats,
            top_n=cfg.perm_importance_top_n,
            sample_size=cfg.sample_size,
        )))

        checks.append(TopFeaturesSanityCheck(TopFeaturesSanityConfig(
            top_n=cfg.perm_importance_top_n,
        )))

        if cfg.slice_columns:
            checks.append(ErrorSlicesCheck(ErrorSlicesConfig(
                task=cfg.task,
                slice_columns=list(cfg.slice_columns),
            )))

        checks.append(ResidualAnalysisCheck(ResidualAnalysisConfig(
            require_test_split=True,
        )))

        return _filter_checks(checks, cfg.include_checks, cfg.exclude_checks)

    def run(self, context: ProfilingContext) -> RunReport:
        """
        Запускает расширенный профиль модели.

        Принимает ProfilingContext. Возвращает RunReport с quality, robustness и interpretability проверками.
        """
        return _build_report(
            suite_name="model.extended",
            config=self.config,
            context=context,
            checks=self.build_checks(),
        )
