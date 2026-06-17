from __future__ import annotations

from typing import Any, Optional, Sequence, Literal

from pydantic import ConfigDict, Field

from profiler.core.base import Suite, SuiteConfig, run_checks_safely
from profiler.core.context import ProfilingContext
from profiler.report.run_report import RunReport

# Базовые проверки данных
from profiler.checks.data.basic import (
    SchemaOverviewCheck, SchemaOverviewConfig,
    MissingValuesCheck, MissingValuesConfig,
    DuplicateRowsCheck, DuplicateRowsConfig,
    DuplicateKeysCheck, DuplicateKeysConfig,
    TypeConsistencyCheck, TypeConsistencyConfig,
    FormatInconsistencyCheck, FormatInconsistencyConfig,
    LogicalInconsistencyCheck, LogicalInconsistencyConfig, Rule,
    DescriptiveStatsSanityCheck, DescriptiveStatsSanityConfig,
    CategoricalCardinalityCheck, CategoricalCardinalityConfig,
)
# Производные проверки данных
from profiler.checks.data.derived import (
    OutliersUnivariateCheck, OutliersUnivariateConfig,
    CorrelationPairsCheck, CorrelationPairsConfig,
    MulticollinearityVIFCheck, MulticollinearityVIFConfig,
    TargetImbalanceCheck, TargetImbalanceConfig,
    NumericDriftCheck, NumericDriftConfig,
    CategoricalDriftCheck, CategoricalDriftConfig,
    MissingnessPatternsCheck, MissingnessPatternsConfig,
    LeakageHeuristicsCheck, LeakageHeuristicsConfig,
)

class DataSuiteBaseConfig(SuiteConfig):
    """
    Общий конфиг для data suites.

    Важно:
    - Пороги не "истина". Это эвристика для алертов.
    - Все пороги должны быть конфигурируемыми.
    """
    model_config = ConfigDict(extra="forbid")

    max_rows: Optional[int] = None
    sample_size: Optional[int] = None
    random_state: int = 42

    include_checks: Optional[Sequence[str]] = None
    exclude_checks: Optional[Sequence[str]] = None


class DataSuiteBasicConfig(DataSuiteBaseConfig):
    """
    Конфиг для DataSuiteBasic.

    Дополнительные параметры:
    - key_columns: если заданы, включаем duplicate_keys
    - rules: если заданы, включаем logical_inconsistency
    """
    key_columns: Optional[Sequence[str]] = None
    rules: Sequence[Rule] = Field(default_factory=list)

    missing_warn: float = 0.05
    missing_fail: float = 0.20

    dup_rows_warn: float = 0.01
    dup_rows_fail: float = 0.05

    cat_warn_unique_ratio: float = 0.50
    cat_fail_unique_ratio: float = 0.90


class DataSuiteAdvancedConfig(DataSuiteBaseConfig):
    """
    Конфиг для DataSuiteAdvanced (basic + derived).

    Дополнительно:
    - include_vif: тяжелая проверка, можно выключить по умолчанию
    - require_target_checks: включать ли проверки, требующие y (imbalance, leakage)
      (если y отсутствует, такие checks должны быть пропущены suite-логикой)
    """
    key_columns: Optional[Sequence[str]] = None
    rules: Sequence[Rule] = Field(default_factory=list)

    include_vif: bool = False
    require_target_checks: bool = True

    corr_warn: float = 0.80
    corr_fail: float = 0.95

    outliers_warn_share: float = 0.01
    outliers_fail_share: float = 0.05


class DataSuiteDriftConfig(DataSuiteBaseConfig):
    """
    Конфиг для DataSuiteDrift (сравнение распределений).

    Требование:
    - Нужны splits (например train/test), иначе suite не сможет корректно работать.

    Параметры:
    - numeric_method: psi/ks
    - categorical_method: chi2/psi_cat
    - require_splits: если True -> suite должен падать/ошибаться без splits (мы решим позже),
      сейчас просто фиксируем намерение.
    """
    require_splits: bool = True

    numeric_method: Literal["psi", "ks"] = "psi"
    categorical_method: Literal["chi2", "psi_cat"] = "chi2"

    psi_warn: float = 0.10
    psi_fail: float = 0.25


def _filter_checks(checks: list[Any], include: Optional[Sequence[str]], exclude: Optional[Sequence[str]]) -> list[Any]:
    """
    include/exclude фильтруются по check_id.
    """
    if include:
        include_set = set(include)
        checks = [c for c in checks if getattr(c, "check_id", "") in include_set]
    if exclude:
        exclude_set = set(exclude)
        checks = [c for c in checks if getattr(c, "check_id", "") not in exclude_set]
    return checks


def _build_report(*, suite_name: str, config: DataSuiteBaseConfig, context: ProfilingContext, checks: list[Any]) -> RunReport:
    """
    Запускает проверки и собирает отчет data-suite.

    Принимает имя suite, конфиг, контекст и список checks. Возвращает RunReport.
    """
    results = run_checks_safely(checks, context)
    return RunReport.from_results(
        suite_name=suite_name,
        results=results,
        metadata={
            "suite_type": "data",
            "config": config.model_dump(mode="json"),
        },
    )

class DataSuiteBasic(Suite):
    """
    DataSuiteBasic: быстрый первичный контроль и "паспорт" данных.

    Пайплайн (порядок важен):
    - schema_overview
    - missing_values
    - duplicate_rows
    - duplicate_keys (если задан key_columns)
    - type_consistency
    - format_inconsistency
    - categorical_cardinality
    - descriptive_stats_sanity
    - logical_inconsistency (если задан rules)
    """

    def __init__(self, config: Optional[DataSuiteBasicConfig] = None):
        self.config = config or DataSuiteBasicConfig()

    def build_checks(self) -> list[Any]:
        cfg = self.config

        checks: list[Any] = [
            SchemaOverviewCheck(SchemaOverviewConfig()),
            MissingValuesCheck(MissingValuesConfig(
                warn_threshold=cfg.missing_warn,
                fail_threshold=cfg.missing_fail,
            )),
            DuplicateRowsCheck(DuplicateRowsConfig(
                warn_threshold=cfg.dup_rows_warn,
                fail_threshold=cfg.dup_rows_fail,
            )),
            TypeConsistencyCheck(TypeConsistencyConfig()),
            FormatInconsistencyCheck(FormatInconsistencyConfig(
                sample_size=cfg.sample_size or 5000,
            )),
            CategoricalCardinalityCheck(CategoricalCardinalityConfig(
                warn_unique_ratio_gt=cfg.cat_warn_unique_ratio,
                fail_unique_ratio_gt=cfg.cat_fail_unique_ratio,
                sample_size=cfg.sample_size,
            )),
            DescriptiveStatsSanityCheck(DescriptiveStatsSanityConfig(
                sample_size=cfg.sample_size,
            )),
        ]

        if cfg.key_columns:
            checks.insert(
                3,  # после duplicate_rows
                DuplicateKeysCheck(DuplicateKeysConfig(key_columns=list(cfg.key_columns))),
            )

        if cfg.rules:
            checks.append(LogicalInconsistencyCheck(LogicalInconsistencyConfig(rules=list(cfg.rules))))

        return _filter_checks(checks, cfg.include_checks, cfg.exclude_checks)

    def run(self, context: ProfilingContext) -> RunReport:
        """
        Запускает базовый профиль данных.

        Принимает ProfilingContext. Возвращает RunReport с результатами проверок.
        """
        return _build_report(
            suite_name="data.basic",
            config=self.config,
            context=context,
            checks=self.build_checks(),
        )

class DataSuiteAdvanced(Suite):
    """
    DataSuiteAdvanced: углубленная диагностика.

    Включает:
    - весь DataSuiteBasic
    - + derived checks:
      outliers_univariate, correlation_pairs, (vif optional),
      missingness_patterns,
      target_imbalance (если y есть и require_target_checks=True),
      leakage_heuristics (если y есть и require_target_checks=True)
    """

    def __init__(self, config: Optional[DataSuiteAdvancedConfig] = None):
        self.config = config or DataSuiteAdvancedConfig()

    def build_checks(self) -> list[Any]:
        cfg = self.config

        basic_suite = DataSuiteBasic(DataSuiteBasicConfig(
            max_rows=cfg.max_rows,
            sample_size=cfg.sample_size,
            random_state=cfg.random_state,
            include_checks=None,
            exclude_checks=None,
            key_columns=cfg.key_columns,
            rules=cfg.rules,
        ))
        checks: list[Any] = basic_suite.build_checks()

        checks.extend([
            OutliersUnivariateCheck(OutliersUnivariateConfig(
                warn_outlier_share=cfg.outliers_warn_share,
                fail_outlier_share=cfg.outliers_fail_share,
                sample_size=cfg.sample_size or 200_000,
            )),
            CorrelationPairsCheck(CorrelationPairsConfig(
                abs_threshold_warn=cfg.corr_warn,
                abs_threshold_fail=cfg.corr_fail,
                sample_size=cfg.sample_size or 200_000,
            )),
            MissingnessPatternsCheck(MissingnessPatternsConfig(
                sample_size=cfg.sample_size or 200_000,
            )),
        ])

        if cfg.include_vif:
            checks.append(MulticollinearityVIFCheck(MulticollinearityVIFConfig(
                sample_size=cfg.sample_size or 100_000,
            )))

        if cfg.require_target_checks:
            checks.extend([
                TargetImbalanceCheck(TargetImbalanceConfig()),
                LeakageHeuristicsCheck(LeakageHeuristicsConfig()),
            ])

        return _filter_checks(checks, cfg.include_checks, cfg.exclude_checks)

    def run(self, context: ProfilingContext) -> RunReport:
        """
        Запускает расширенный профиль данных.

        Принимает ProfilingContext. Возвращает RunReport с базовыми и производными проверками.
        """
        return _build_report(
            suite_name="data.advanced",
            config=self.config,
            context=context,
            checks=self.build_checks(),
        )

class DataSuiteDrift(Suite):
    """
    DataSuiteDrift: сравнение распределений (поддержка повторяемости/сравнения).

    Требует:
    - context.splits (например X_train/X_test)

    Пайплайн:
    - schema_overview (опционально, как контекст)
    - drift_numeric
    - drift_categorical
    """

    def __init__(self, config: Optional[DataSuiteDriftConfig] = None):
        self.config = config or DataSuiteDriftConfig()

    def build_checks(self) -> list[Any]:
        cfg = self.config

        checks: list[Any] = [
            SchemaOverviewCheck(SchemaOverviewConfig()),
            NumericDriftCheck(NumericDriftConfig(
                method=cfg.numeric_method,
                warn_threshold=cfg.psi_warn if cfg.numeric_method == "psi" else 0.0,
                fail_threshold=cfg.psi_fail if cfg.numeric_method == "psi" else 0.0,
                require_splits=cfg.require_splits,
                sample_size=cfg.sample_size or 200_000,
            )),
            CategoricalDriftCheck(CategoricalDriftConfig(
                method=cfg.categorical_method,
                require_splits=cfg.require_splits,
                sample_size=cfg.sample_size or 200_000,
            )),
        ]

        return _filter_checks(checks, cfg.include_checks, cfg.exclude_checks)

    def run(self, context: ProfilingContext) -> RunReport:
        """
        Запускает профиль сравнения распределений.

        Принимает ProfilingContext со splits. Возвращает RunReport по drift-проверкам.
        """
        return _build_report(
            suite_name="data.drift",
            config=self.config,
            context=context,
            checks=self.build_checks(),
        )
