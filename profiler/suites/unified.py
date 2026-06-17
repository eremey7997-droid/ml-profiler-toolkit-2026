from __future__ import annotations

from typing import Optional, Sequence, Literal, Any

from pydantic import BaseModel, ConfigDict, Field

from profiler.core.base import Suite, SuiteConfig
from profiler.core.context import ProfilingContext
from profiler.core.types import CheckResult, CheckStatus, Severity
from profiler.report.run_report import RunReport

from profiler.suites.data import (
    DataSuiteBasic,
    DataSuiteBasicConfig,
    DataSuiteAdvanced,
    DataSuiteAdvancedConfig,
    DataSuiteDrift,
    DataSuiteDriftConfig,
)

from profiler.suites.model import (
    ModelSuiteBasic,
    ModelSuiteBasicConfig,
    ModelSuiteExtended,
    ModelSuiteExtendedConfig,
)

from profiler.checks.unified.link_rules import (
    LinkRule,
    LinkRuleConfig,
    LinkRuleExecution,
    LinkRulesOutput,
    DEFAULT_LINK_RULES,
    apply_link_rules,
)

class UnifiedSummary(BaseModel):
    """
    Агрегированная сводка по результатам unified suite.

    Это удобный слой для вывода в консоль/HTML и для дипломной демонстрации:
    - сколько всего checks
    - сколько WARN/FAIL
    - сколько unified alerts
    """
    model_config = ConfigDict(extra="forbid")

    total_checks: int = 0
    total_data_checks: int = 0
    total_model_checks: int = 0
    total_unified_checks: int = 0

    ok_count: int = 0
    warn_count: int = 0
    fail_count: int = 0

    severity_low_count: int = 0
    severity_medium_count: int = 0
    severity_high_count: int = 0

    top_risks: list[str] = Field(default_factory=list)


class UnifiedSuiteOutput(BaseModel):
    """
    Выход unified suite (единый результат прогона).

    Содержит:
    - исходные результаты data/model suites
    - unified-результаты из link_rules
    - patched_results (если link_rules повышали приоритеты/добавляли рекомендации)
    - all_results (объединенный список)
    - executions: журнал срабатывания link rules
    - summary: агрегированная сводка
    """
    model_config = ConfigDict(extra="forbid")

    suite_name: str
    suite_version: str = "0.1.0"

    data_results: list[CheckResult] = Field(default_factory=list)
    model_results: list[CheckResult] = Field(default_factory=list)

    unified_results: list[CheckResult] = Field(default_factory=list)

    patched_results: list[CheckResult] = Field(default_factory=list)

    all_results: list[CheckResult] = Field(default_factory=list)

    rule_executions: list[LinkRuleExecution] = Field(default_factory=list)

    summary: UnifiedSummary = Field(default_factory=UnifiedSummary)

    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_run_report(self) -> RunReport:
        """
        Преобразует unified output в общий RunReport.

        Возвращает отчет с all_results, пригодный для JSON-сохранения и console-render.
        """
        return RunReport.from_results(
            suite_name=self.suite_name,
            suite_version=self.suite_version,
            results=self.all_results,
            metadata={
                **self.metadata,
                "summary_unified": self.summary.model_dump(mode="json"),
                "rule_executions": [
                    execution.model_dump(mode="json")
                    for execution in self.rule_executions
                ],
            },
        )

    def to_json_text(self, *, indent: int = 2) -> str:
        """
        Возвращает unified output в формате JSON через общий RunReport.
        """
        return self.to_run_report().to_json_text(indent=indent)

class UnifiedSuiteBaseConfig(SuiteConfig):
    """
    Базовый конфиг unified suites.

    Общие принципы:
    - link_rules включены по умолчанию (это суть unified слоя)
    - можно отключить часть правил/действий для экспериментов и демонстрации
    """
    model_config = ConfigDict(extra="forbid")

    enable_link_rules: bool = True
    link_rules_config: LinkRuleConfig = Field(default_factory=LinkRuleConfig)

    custom_link_rules: Optional[Sequence[LinkRule]] = None

    use_patched_results_in_all: bool = True

    random_state: int = 42
    run_label: Optional[str] = None


class UnifiedSuiteQuickConfig(UnifiedSuiteBaseConfig):
    """
    Быстрый комплексный профиль:
    - DataSuiteBasic
    - ModelSuiteBasic
    - link_rules

    Задача:
    - быстро получить базовую оценку состояния данных и модели
    - получить первичные unified-гипотезы (drift/leakage/generalization risk)
    """
    data_config: DataSuiteBasicConfig = Field(default_factory=DataSuiteBasicConfig)
    model_config_profile: ModelSuiteBasicConfig = Field(default_factory=ModelSuiteBasicConfig)

    run_data: bool = True
    run_model: bool = True


class UnifiedSuiteDiagnosticConfig(UnifiedSuiteBaseConfig):
    """
    Расширенный диагностический профиль:
    - DataSuiteAdvanced
    - ModelSuiteExtended
    - полный link_rules

    Задача:
    - углубленная диагностика причин проблем
    - интерпретируемые связки между data и model дефектами
    """
    data_config: DataSuiteAdvancedConfig = Field(default_factory=DataSuiteAdvancedConfig)
    model_config_profile: ModelSuiteExtendedConfig = Field(default_factory=ModelSuiteExtendedConfig)

    run_data: bool = True
    run_model: bool = True

    enable_heavy_checks_hint: bool = True


class UnifiedSuiteComparisonConfig(UnifiedSuiteBaseConfig):
    """
    Сценарий сравнения/повторяемости:
    - DataSuiteDrift
    - ModelSuiteBasic (или его подмножество)
    - link_rules с акцентом на drift-related гипотезы

    Задача:
    - понять, сопровождается ли сдвиг данных ухудшением качества модели
    """
    data_config: DataSuiteDriftConfig = Field(default_factory=DataSuiteDriftConfig)
    model_config_profile: ModelSuiteBasicConfig = Field(default_factory=ModelSuiteBasicConfig)

    run_data: bool = True
    run_model: bool = True

    allow_data_only_mode: bool = True

def _merge_results(
    *,
    suite_name: str,
    data_results: Sequence[CheckResult],
    model_results: Sequence[CheckResult],
    link_output: Optional[LinkRulesOutput],
    use_patched_results_in_all: bool,
    metadata: Optional[dict[str, Any]] = None,
) -> UnifiedSuiteOutput:
    """
    Собрать UnifiedSuiteOutput из частей.

    Принимает результаты data/model suites и выход link_rules. Возвращает единый объект.
    """
    raw_results = [*data_results, *model_results]
    if link_output is None:
        patched_results = [result.model_copy(deep=True) for result in raw_results]
        unified_results: list[CheckResult] = []
        executions: list[LinkRuleExecution] = []
    else:
        patched_results = link_output.patched_results
        unified_results = link_output.unified_results
        executions = link_output.executions

    base_results = patched_results if use_patched_results_in_all else raw_results
    all_results = [*base_results, *unified_results]

    return UnifiedSuiteOutput(
        suite_name=suite_name,
        data_results=list(data_results),
        model_results=list(model_results),
        unified_results=unified_results,
        patched_results=patched_results,
        all_results=all_results,
        rule_executions=executions,
        summary=_build_summary(all_results),
        metadata=metadata or {},
    )


def _build_summary(results: Sequence[CheckResult]) -> UnifiedSummary:
    """
    Построить агрегированную сводку по списку CheckResult.

    Принимает список CheckResult. Возвращает счетчики и главные WARN/FAIL риски.
    """
    result_list = list(results)
    top_risks = [
        f"{result.check_id}: {result.message or result.check_name}"
        for result in result_list
        if result.status in {CheckStatus.WARN, CheckStatus.FAIL}
    ][:10]

    return UnifiedSummary(
        total_checks=len(result_list),
        total_data_checks=sum(result.check_id.startswith("data.") for result in result_list),
        total_model_checks=sum(result.check_id.startswith("model.") for result in result_list),
        total_unified_checks=sum(result.check_id.startswith("unified.") for result in result_list),
        ok_count=sum(result.status == CheckStatus.OK for result in result_list),
        warn_count=sum(result.status == CheckStatus.WARN for result in result_list),
        fail_count=sum(result.status == CheckStatus.FAIL for result in result_list),
        severity_low_count=sum(result.severity == Severity.low for result in result_list),
        severity_medium_count=sum(result.severity == Severity.medium for result in result_list),
        severity_high_count=sum(result.severity == Severity.high for result in result_list),
        top_risks=top_risks,
    )


def _resolve_link_rules(config: UnifiedSuiteBaseConfig) -> Sequence[LinkRule]:
    """
    Вернуть набор link rules:
    - custom_link_rules, если переданы
    - иначе DEFAULT_LINK_RULES
    """
    return config.custom_link_rules or DEFAULT_LINK_RULES


def _apply_rules_if_enabled(config: UnifiedSuiteBaseConfig, results: Sequence[CheckResult]) -> Optional[LinkRulesOutput]:
    if not config.enable_link_rules:
        return None
    return apply_link_rules(
        results,
        rules=_resolve_link_rules(config),
        config=config.link_rules_config,
    )

class UnifiedSuiteQuick(Suite):
    """
    Быстрый комплексный сценарий.

    Включает:
    - DataSuiteBasic
    - ModelSuiteBasic
    - apply_link_rules(...)

    Использование:
    - первичная диагностика
    - быстрый прогон в notebook / при разработке
    - демонстрация базовой ценности unified подхода
    """

    suite_name: str = "unified.quick"

    def __init__(self, config: Optional[UnifiedSuiteQuickConfig] = None):
        self.config = config or UnifiedSuiteQuickConfig()

    def run(self, context: ProfilingContext) -> UnifiedSuiteOutput:
        """
        Запускает быстрый комплексный профиль.

        Принимает ProfilingContext. Возвращает UnifiedSuiteOutput с data, model и unified результатами.
        """
        cfg = self.config
        data_report = DataSuiteBasic(cfg.data_config).run(context) if cfg.run_data else None
        model_report = ModelSuiteBasic(cfg.model_config_profile).run(context) if cfg.run_model else None

        data_results = data_report.results if data_report else []
        model_results = model_report.results if model_report else []
        raw_results = [*data_results, *model_results]
        link_output = _apply_rules_if_enabled(cfg, raw_results)

        return _merge_results(
            suite_name=self.suite_name,
            data_results=data_results,
            model_results=model_results,
            link_output=link_output,
            use_patched_results_in_all=cfg.use_patched_results_in_all,
            metadata={
                "suite_type": "unified",
                "config": cfg.model_dump(mode="json"),
                "data_suite": data_report.suite_name if data_report else None,
                "model_suite": model_report.suite_name if model_report else None,
            },
        )

class UnifiedSuiteDiagnostic(Suite):
    """
    Расширенный диагностический сценарий.

    Включает:
    - DataSuiteAdvanced
    - ModelSuiteExtended
    - apply_link_rules(...)

    Использование:
    - детальный разбор проблем модели
    - демонстрация "единого контура" data+model
    - анализ причин деградации качества
    """

    suite_name: str = "unified.diagnostic"

    def __init__(self, config: Optional[UnifiedSuiteDiagnosticConfig] = None):
        self.config = config or UnifiedSuiteDiagnosticConfig()

    def run(self, context: ProfilingContext) -> UnifiedSuiteOutput:
        """
        Запускает расширенный комплексный профиль.

        Принимает ProfilingContext. Возвращает UnifiedSuiteOutput с углубленной диагностикой.
        """
        cfg = self.config
        data_report = DataSuiteAdvanced(cfg.data_config).run(context) if cfg.run_data else None
        model_report = ModelSuiteExtended(cfg.model_config_profile).run(context) if cfg.run_model else None

        data_results = data_report.results if data_report else []
        model_results = model_report.results if model_report else []
        raw_results = [*data_results, *model_results]
        link_output = _apply_rules_if_enabled(cfg, raw_results)

        return _merge_results(
            suite_name=self.suite_name,
            data_results=data_results,
            model_results=model_results,
            link_output=link_output,
            use_patched_results_in_all=cfg.use_patched_results_in_all,
            metadata={
                "suite_type": "unified",
                "config": cfg.model_dump(mode="json"),
                "data_suite": data_report.suite_name if data_report else None,
                "model_suite": model_report.suite_name if model_report else None,
            },
        )

class UnifiedSuiteComparison(Suite):
    """
    Сценарий повторяемости/сравнения.

    Включает:
    - DataSuiteDrift
    - ModelSuiteBasic (если доступна модельная часть)
    - apply_link_rules(...)

    Основная идея:
    - выявить drift данных
    - проверить, сопровождается ли drift ухудшением качества/обобщения модели
    - сформировать unified гипотезу о влиянии сдвига (data_shift_impact)
    """

    suite_name: str = "unified.comparison"

    def __init__(self, config: Optional[UnifiedSuiteComparisonConfig] = None):
        self.config = config or UnifiedSuiteComparisonConfig()

    def run(self, context: ProfilingContext) -> UnifiedSuiteOutput:
        """
        Запускает профиль сравнения распределений и качества модели.

        Принимает ProfilingContext. Возвращает UnifiedSuiteOutput для drift/comparison сценария.
        """
        cfg = self.config
        data_report = DataSuiteDrift(cfg.data_config).run(context) if cfg.run_data else None
        should_run_model = cfg.run_model and (context.model is not None or not cfg.allow_data_only_mode)
        model_report = ModelSuiteBasic(cfg.model_config_profile).run(context) if should_run_model else None

        data_results = data_report.results if data_report else []
        model_results = model_report.results if model_report else []
        raw_results = [*data_results, *model_results]
        link_output = _apply_rules_if_enabled(cfg, raw_results)

        return _merge_results(
            suite_name=self.suite_name,
            data_results=data_results,
            model_results=model_results,
            link_output=link_output,
            use_patched_results_in_all=cfg.use_patched_results_in_all,
            metadata={
                "suite_type": "unified",
                "config": cfg.model_dump(mode="json"),
                "data_suite": data_report.suite_name if data_report else None,
                "model_suite": model_report.suite_name if model_report else None,
                "data_only_mode": model_report is None,
            },
        )
