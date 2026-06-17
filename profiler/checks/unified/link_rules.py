from __future__ import annotations

"""
Правила, которые связывают симптомы модели с вероятными причинами в данных.
"""

from enum import Enum
from typing import Any, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from profiler.core.types import CheckResult, CheckStatus, Severity


_SEVERITY_ORDER: dict[Severity, int] = {
    Severity.low: 0,
    Severity.medium: 1,
    Severity.high: 2,
}

_ORDER_TO_SEVERITY: dict[int, Severity] = {
    value: key
    for key, value in _SEVERITY_ORDER.items()
}


def _severity_max(left: Severity, right: Severity) -> Severity:
    return left if _SEVERITY_ORDER[left] >= _SEVERITY_ORDER[right] else right


def _severity_bump(value: Severity) -> Severity:
    return _ORDER_TO_SEVERITY[min(_SEVERITY_ORDER[value] + 1, _SEVERITY_ORDER[Severity.high])]


def _append_text(existing: str, text: Optional[str]) -> str:
    if not text:
        return existing
    if not existing:
        return text
    if text in existing:
        return existing
    return f"{existing}\n{text}"


def _metric_value(result: CheckResult, metric_key: Optional[str]) -> Optional[float]:
    if not metric_key:
        return None

    current: Any = result.metrics
    for part in metric_key.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None

    try:
        return float(current)
    except (TypeError, ValueError):
        return None


def _as_column_name(value: Any) -> Optional[str]:
    if isinstance(value, str) and value:
        return value
    return None


def _add_column_from_record(columns: set[str], record: dict[str, Any]) -> None:
    for key in ("name", "column", "feature", "col", "col_a", "col_b", "feature_a", "feature_b"):
        name = _as_column_name(record.get(key))
        if name is not None:
            columns.add(name)

    for key in ("key", "slice_key", "group_key"):
        value = record.get(key)
        if isinstance(value, dict):
            for name in value:
                normalized = _as_column_name(name)
                if normalized is not None:
                    columns.add(normalized)


def _add_columns_from_value(columns: set[str], value: Any) -> None:
    if isinstance(value, str):
        name = _as_column_name(value)
        if name is not None:
            columns.add(name)
        return

    if isinstance(value, dict):
        _add_column_from_record(columns, value)
        return

    if isinstance(value, (list, tuple, set)):
        for item in value:
            _add_columns_from_value(columns, item)


_ISSUE_COLUMN_KEYS = {
    "top_missing_cols",
    "top_inconsistent_cols",
    "columns_with_issues",
    "zero_variance_cols",
    "suspicious_cols",
    "top_outlier_cols",
    "top_pairs",
    "top_vif",
    "top_drift_cols",
    "top_missing_pairs",
    "suspicious_by_name",
    "suspicious_by_signal",
    "top_features",
    "suspicious_in_top",
    "worst_slices",
    "slice_columns",
    "worst_groups",
    "groupby_columns",
    "columns_used",
    "key_columns",
}


def _extract_columns(result: CheckResult) -> set[str]:
    columns: set[str] = set()
    for key in _ISSUE_COLUMN_KEYS:
        if key in result.evidence:
            _add_columns_from_value(columns, result.evidence[key])
    return columns


def _condition_check_ids(condition: "RuleCondition") -> set[str]:
    ids: set[str] = set()
    if condition.check_id:
        ids.add(condition.check_id)
    if condition.left_check_id:
        ids.add(condition.left_check_id)
    if condition.right_check_id:
        ids.add(condition.right_check_id)
    for child in condition.conditions:
        ids.update(_condition_check_ids(child))
    return ids


def _collect_column_intersections(condition: "RuleCondition", index: "ResultsIndex") -> list[dict[str, Any]]:
    intersections: list[dict[str, Any]] = []
    if condition.op == ConditionOp.COLUMNS_INTERSECT and condition.left_check_id and condition.right_check_id:
        left_columns = index.columns_for(condition.left_check_id)
        right_columns = index.columns_for(condition.right_check_id)
        intersections.append({
            "left_check_id": condition.left_check_id,
            "right_check_id": condition.right_check_id,
            "left_columns": sorted(left_columns),
            "right_columns": sorted(right_columns),
            "matched_columns": sorted(left_columns & right_columns),
            "min_intersection": condition.min_intersection,
        })

    for child in condition.conditions:
        intersections.extend(_collect_column_intersections(child, index))
    return intersections


def _collect_facts(condition: "RuleCondition", index: "ResultsIndex") -> dict[str, Any]:
    facts: dict[str, Any] = {}
    for check_id in sorted(_condition_check_ids(condition)):
        result = index.get(check_id)
        if result is None:
            facts[check_id] = {"exists": False}
            continue
        facts[check_id] = {
            "exists": True,
            "status": result.status.value,
            "severity": result.severity.value,
            "metrics": result.metrics,
            "tags": list(result.tags),
            "columns": sorted(index.columns_for(check_id)),
        }
    intersections = _collect_column_intersections(condition, index)
    if intersections:
        facts["column_intersections"] = intersections
    return facts


def _record_action(result: CheckResult, execution: "LinkRuleExecution", action: "RuleAction") -> None:
    evidence = dict(result.evidence)
    linked_actions = list(evidence.get("linked_rule_actions", []))
    linked_actions.append({
        "rule_id": execution.rule_id,
        "action_type": action.action_type.value,
        "reason": action.reason,
    })
    evidence["linked_rule_actions"] = linked_actions
    result.evidence = evidence


class ResultsIndex(BaseModel):
    """
    Индекс результатов checks.

    Хранит исходный список результатов и быстрый доступ по check_id.
    """
    model_config = ConfigDict(extra="forbid")

    results: list[CheckResult]
    by_check_id: dict[str, CheckResult] = Field(default_factory=dict)

    @classmethod
    def from_results(cls, results: Sequence[CheckResult]) -> "ResultsIndex":
        """Создает индекс из списка результатов checks."""
        result_list = list(results)
        return cls(
            results=result_list,
            by_check_id={result.check_id: result for result in result_list},
        )

    def get(self, check_id: str) -> Optional[CheckResult]:
        """Вернуть результат check по check_id или None."""
        return self.by_check_id.get(check_id)

    def has(self, check_id: str) -> bool:
        """Есть ли результат с данным check_id."""
        return check_id in self.by_check_id

    def columns_for(self, check_id: str) -> set[str]:
        """Вернуть проблемные/важные колонки, найденные в evidence результата."""
        result = self.get(check_id)
        return _extract_columns(result) if result is not None else set()

    def column_intersection(self, left_check_id: str, right_check_id: str) -> set[str]:
        """Вернуть пересечение колонок между двумя результатами checks."""
        return self.columns_for(left_check_id) & self.columns_for(right_check_id)


class RuleActionType(str, Enum):
    """Тип действия, которое правило применяет к результатам checks."""
    ADD_UNIFIED_RESULT = "ADD_UNIFIED_RESULT"
    BUMP_SEVERITY = "BUMP_SEVERITY"
    APPEND_RECOMMENDATION = "APPEND_RECOMMENDATION"
    APPEND_MESSAGE = "APPEND_MESSAGE"
    TAG_RESULT = "TAG_RESULT"


class UnifiedResultSpec(BaseModel):
    """Описание unified-результата, который будет превращен в CheckResult."""
    model_config = ConfigDict(extra="forbid")

    check_id: str
    check_name: str

    status: CheckStatus
    severity: Severity

    metrics: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)

    message: str = ""
    recommendation: str = ""

    tags: tuple[str, ...] = ("unified", "link_rule")


class RuleAction(BaseModel):
    """Декларативное действие link rule."""
    model_config = ConfigDict(extra="forbid")

    action_type: RuleActionType

    target_check_id: Optional[str] = None

    new_severity: Optional[Severity] = None
    bump_by_one_level: bool = False

    text: Optional[str] = None

    tags_to_add: tuple[str, ...] = ()

    unified_result: Optional[UnifiedResultSpec] = None

    reason: str = ""


class LinkRuleExecution(BaseModel):
    """Журнал срабатывания одного link rule."""
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    fired: bool

    reason: str = ""
    facts: dict[str, Any] = Field(default_factory=dict)

    actions: list[RuleAction] = Field(default_factory=list)


class ConditionOp(str, Enum):
    """Операции для декларативных условий link rules."""
    EXISTS = "EXISTS"
    STATUS_IN = "STATUS_IN"
    SEVERITY_IN = "SEVERITY_IN"

    METRIC_GT = "METRIC_GT"
    METRIC_GE = "METRIC_GE"
    METRIC_LT = "METRIC_LT"
    METRIC_LE = "METRIC_LE"
    METRIC_EQ = "METRIC_EQ"

    TAG_CONTAINS = "TAG_CONTAINS"

    COLUMNS_INTERSECT = "COLUMNS_INTERSECT"

    ANY_OF = "ANY_OF"
    ALL_OF = "ALL_OF"


class RuleCondition(BaseModel):
    """Декларативное условие, по которому срабатывает link rule."""
    model_config = ConfigDict(extra="forbid")

    op: ConditionOp

    check_id: Optional[str] = None
    statuses: Optional[tuple[CheckStatus, ...]] = None
    severities: Optional[tuple[Severity, ...]] = None

    metric_key: Optional[str] = None
    metric_value: Optional[float] = None

    tag: Optional[str] = None

    left_check_id: Optional[str] = None
    right_check_id: Optional[str] = None
    min_intersection: int = 1

    conditions: tuple["RuleCondition", ...] = ()

    def evaluate(self, index: ResultsIndex) -> bool:
        """Проверяет условие на индексе результатов."""
        if self.op == ConditionOp.EXISTS:
            return bool(self.check_id and index.has(self.check_id))

        if self.op == ConditionOp.STATUS_IN:
            result = index.get(self.check_id or "")
            return bool(result and self.statuses and result.status in self.statuses)

        if self.op == ConditionOp.SEVERITY_IN:
            result = index.get(self.check_id or "")
            return bool(result and self.severities and result.severity in self.severities)

        if self.op in {
            ConditionOp.METRIC_GT,
            ConditionOp.METRIC_GE,
            ConditionOp.METRIC_LT,
            ConditionOp.METRIC_LE,
            ConditionOp.METRIC_EQ,
        }:
            result = index.get(self.check_id or "")
            actual = _metric_value(result, self.metric_key) if result else None
            expected = self.metric_value
            if actual is None or expected is None:
                return False
            if self.op == ConditionOp.METRIC_GT:
                return actual > expected
            if self.op == ConditionOp.METRIC_GE:
                return actual >= expected
            if self.op == ConditionOp.METRIC_LT:
                return actual < expected
            if self.op == ConditionOp.METRIC_LE:
                return actual <= expected
            return actual == expected

        if self.op == ConditionOp.TAG_CONTAINS:
            result = index.get(self.check_id or "")
            return bool(result and self.tag and self.tag in result.tags)

        if self.op == ConditionOp.COLUMNS_INTERSECT:
            if not self.left_check_id or not self.right_check_id:
                return False
            return len(index.column_intersection(self.left_check_id, self.right_check_id)) >= self.min_intersection

        if self.op == ConditionOp.ANY_OF:
            return any(condition.evaluate(index) for condition in self.conditions)

        if self.op == ConditionOp.ALL_OF:
            return all(condition.evaluate(index) for condition in self.conditions)

        return False


RuleCondition.model_rebuild()


class LinkRuleConfig(BaseModel):
    """Настройки применения link rules."""
    model_config = ConfigDict(extra="forbid")

    enable_severity_bumps: bool = True
    enable_append_messages: bool = True
    emit_unified_results: bool = True

    stop_on_first_match: bool = False


class LinkRule(BaseModel):
    """Правило, которое связывает готовые data/model результаты."""
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    name: str
    description: str
    rationale: str

    condition: RuleCondition
    actions: list[RuleAction] = Field(default_factory=list)

    enabled: bool = True
    priority: int = 100

    def evaluate(self, index: ResultsIndex) -> LinkRuleExecution:
        """Проверяет условие правила и возвращает журнал срабатывания."""
        if not self.enabled:
            return LinkRuleExecution(
                rule_id=self.rule_id,
                fired=False,
                reason="Правило отключено.",
                facts={},
                actions=[],
            )

        facts = _collect_facts(self.condition, index)
        fired = self.condition.evaluate(index)
        return LinkRuleExecution(
            rule_id=self.rule_id,
            fired=fired,
            reason=self.rationale if fired else "Условие правила не выполнено.",
            facts=facts,
            actions=list(self.actions) if fired else [],
        )


class LinkRulesOutput(BaseModel):
    """Результат применения link rules к набору CheckResult."""
    model_config = ConfigDict(extra="forbid")

    unified_results: list[CheckResult] = Field(default_factory=list)
    patched_results: list[CheckResult] = Field(default_factory=list)
    executions: list[LinkRuleExecution] = Field(default_factory=list)


def apply_link_rules(
    results: Sequence[CheckResult],
    *,
    rules: Optional[Sequence[LinkRule]] = None,
    config: Optional[LinkRuleConfig] = None,
) -> LinkRulesOutput:
    """
    Применить link rules к результатам data/model checks.

    Принимает список CheckResult, набор правил и конфиг. Возвращает unified-результаты,
    измененные копии исходных результатов и журнал срабатываний.
    """
    cfg = config or LinkRuleConfig()
    active_rules = sorted(rules or DEFAULT_LINK_RULES, key=lambda rule: rule.priority)

    patched_results = [result.model_copy(deep=True) for result in results]
    unified_results: list[CheckResult] = []
    executions: list[LinkRuleExecution] = []

    index = ResultsIndex.from_results(patched_results)
    for rule in active_rules:
        execution = rule.evaluate(index)
        executions.append(execution)
        if not execution.fired:
            continue

        for action in execution.actions:
            if action.action_type == RuleActionType.ADD_UNIFIED_RESULT:
                if not cfg.emit_unified_results or action.unified_result is None:
                    continue
                spec = action.unified_result
                evidence = dict(spec.evidence)
                evidence.setdefault("source_rule_id", execution.rule_id)
                evidence.setdefault("rule_reason", action.reason)
                evidence.setdefault("rule_facts", execution.facts)
                unified_results.append(CheckResult(
                    check_id=spec.check_id,
                    check_name=spec.check_name,
                    status=spec.status,
                    severity=spec.severity,
                    metrics=dict(spec.metrics),
                    evidence=evidence,
                    message=spec.message,
                    recommendation=spec.recommendation,
                    tags=spec.tags,
                ))
                continue

            target = index.get(action.target_check_id or "")
            if target is None:
                continue

            if action.action_type == RuleActionType.BUMP_SEVERITY and cfg.enable_severity_bumps:
                proposed = target.severity
                if action.new_severity is not None:
                    proposed = _severity_max(proposed, action.new_severity)
                if action.bump_by_one_level:
                    proposed = _severity_max(proposed, _severity_bump(target.severity))
                if proposed != target.severity:
                    target.severity = proposed
                    _record_action(target, execution, action)

            elif action.action_type == RuleActionType.APPEND_RECOMMENDATION and cfg.enable_append_messages:
                updated = _append_text(target.recommendation, action.text)
                if updated != target.recommendation:
                    target.recommendation = updated
                    _record_action(target, execution, action)

            elif action.action_type == RuleActionType.APPEND_MESSAGE and cfg.enable_append_messages:
                updated = _append_text(target.message, action.text)
                if updated != target.message:
                    target.message = updated
                    _record_action(target, execution, action)

            elif action.action_type == RuleActionType.TAG_RESULT:
                merged_tags = tuple(dict.fromkeys((*target.tags, *action.tags_to_add)))
                if merged_tags != target.tags:
                    target.tags = merged_tags
                    _record_action(target, execution, action)

        index = ResultsIndex.from_results(patched_results)
        if cfg.stop_on_first_match:
            break

    return LinkRulesOutput(
        unified_results=unified_results,
        patched_results=patched_results,
        executions=executions,
    )


def cond_exists(check_id: str) -> RuleCondition:
    return RuleCondition(op=ConditionOp.EXISTS, check_id=check_id)


def cond_status_in(check_id: str, statuses: Sequence[CheckStatus]) -> RuleCondition:
    return RuleCondition(op=ConditionOp.STATUS_IN, check_id=check_id, statuses=tuple(statuses))


def cond_severity_in(check_id: str, severities: Sequence[Severity]) -> RuleCondition:
    return RuleCondition(op=ConditionOp.SEVERITY_IN, check_id=check_id, severities=tuple(severities))


def cond_metric_gt(check_id: str, metric_key: str, value: float) -> RuleCondition:
    return RuleCondition(
        op=ConditionOp.METRIC_GT,
        check_id=check_id,
        metric_key=metric_key,
        metric_value=value,
    )


def cond_columns_intersect(
    left_check_id: str,
    right_check_id: str,
    *,
    min_intersection: int = 1,
) -> RuleCondition:
    return RuleCondition(
        op=ConditionOp.COLUMNS_INTERSECT,
        left_check_id=left_check_id,
        right_check_id=right_check_id,
        min_intersection=min_intersection,
    )


def cond_all(*conditions: RuleCondition) -> RuleCondition:
    return RuleCondition(op=ConditionOp.ALL_OF, conditions=tuple(conditions))


def cond_any(*conditions: RuleCondition) -> RuleCondition:
    return RuleCondition(op=ConditionOp.ANY_OF, conditions=tuple(conditions))


def action_add_unified_result(
    *,
    check_id: str,
    check_name: str,
    status: CheckStatus,
    severity: Severity,
    message: str,
    recommendation: str,
    reason: str,
    metrics: Optional[dict[str, Any]] = None,
    evidence: Optional[dict[str, Any]] = None,
    tags: tuple[str, ...] = ("unified", "link_rule"),
) -> RuleAction:
    return RuleAction(
        action_type=RuleActionType.ADD_UNIFIED_RESULT,
        unified_result=UnifiedResultSpec(
            check_id=check_id,
            check_name=check_name,
            status=status,
            severity=severity,
            metrics=metrics or {},
            evidence=evidence or {},
            message=message,
            recommendation=recommendation,
            tags=tags,
        ),
        reason=reason,
    )


def action_bump_severity(
    *,
    target_check_id: str,
    reason: str,
    new_severity: Optional[Severity] = None,
    bump_by_one_level: bool = True,
) -> RuleAction:
    return RuleAction(
        action_type=RuleActionType.BUMP_SEVERITY,
        target_check_id=target_check_id,
        new_severity=new_severity,
        bump_by_one_level=bump_by_one_level,
        reason=reason,
    )


def action_append_recommendation(
    *,
    target_check_id: str,
    text: str,
    reason: str,
) -> RuleAction:
    return RuleAction(
        action_type=RuleActionType.APPEND_RECOMMENDATION,
        target_check_id=target_check_id,
        text=text,
        reason=reason,
    )


def diagnostic_relation_evidence(
    *,
    relation_type: str,
    model_symptom: str,
    likely_cause: str,
    confidence: str,
    data_check_ids: Sequence[str] = (),
    model_check_ids: Sequence[str] = (),
    why: str,
    validation_steps: Sequence[str],
) -> dict[str, Any]:
    return {
        "diagnostic_relation": {
            "relation_type": relation_type,
            "model_symptom": model_symptom,
            "likely_cause": likely_cause,
            "confidence": confidence,
            "data_check_ids": list(data_check_ids),
            "model_check_ids": list(model_check_ids),
            "why": why,
            "validation_steps": list(validation_steps),
        }
    }


_IMPORTANT_FEATURE_CHECK_ID = "model.interpretability.permutation_importance"


def _important_feature_data_cause_rule(
    *,
    rule_id: str,
    data_check_id: str,
    model_check_ids: Sequence[str],
    unified_check_id: str,
    name: str,
    check_name: str,
    description: str,
    rationale: str,
    model_symptom: str,
    likely_cause: str,
    why: str,
    validation_steps: Sequence[str],
    message: str,
    recommendation: str,
    target_recommendation: str,
    priority: int,
    status: CheckStatus = CheckStatus.WARN,
    severity: Severity = Severity.high,
    confidence: str = "medium",
    tags: tuple[str, ...] = ("important_feature",),
    extra_conditions: tuple[RuleCondition, ...] = (),
) -> LinkRule:
    condition = cond_all(
        cond_exists(_IMPORTANT_FEATURE_CHECK_ID),
        cond_status_in(data_check_id, [CheckStatus.WARN, CheckStatus.FAIL]),
        cond_columns_intersect(_IMPORTANT_FEATURE_CHECK_ID, data_check_id),
        *extra_conditions,
    )

    return LinkRule(
        rule_id=rule_id,
        name=name,
        description=description,
        rationale=rationale,
        condition=condition,
        actions=[
            action_add_unified_result(
                check_id=unified_check_id,
                check_name=check_name,
                status=status,
                severity=severity,
                message=message,
                recommendation=recommendation,
                reason="Проверка данных пересекается с важными признаками модели",
                evidence=diagnostic_relation_evidence(
                    relation_type="data_issue_probably_explains_model_symptom",
                    model_symptom=model_symptom,
                    likely_cause=likely_cause,
                    confidence=confidence,
                    data_check_ids=[data_check_id],
                    model_check_ids=model_check_ids,
                    why=why,
                    validation_steps=validation_steps,
                ),
                tags=("unified", "link_rule", *tags),
            ),
            action_bump_severity(
                target_check_id=data_check_id,
                bump_by_one_level=True,
                reason="Проблема затрагивает важные признаки модели",
            ),
            action_append_recommendation(
                target_check_id=data_check_id,
                text=target_recommendation,
                reason="Проблема затрагивает важные признаки модели",
            ),
        ],
        priority=priority,
    )


def _data_issue_condition(check_id: str) -> RuleCondition:
    return cond_status_in(check_id, [CheckStatus.WARN, CheckStatus.FAIL])


DEFAULT_LINK_RULES: tuple[LinkRule, ...] = (
    LinkRule(
        rule_id="unified.rule.generalization_risk_from_train_test_gap",
        name="Риск обобщения по train/test gap",
        description=(
            "Если train-test gap высок, формируется unified-алерт о риске плохого "
            "обобщения и рекомендации проверить drift/leakage/duplicates."
        ),
        rationale=(
            "Большой разрыв качества между train и test является типовым симптомом "
            "переобучения, утечки или различия распределений между выборками."
        ),
        condition=cond_status_in(
            "model.quality.train_vs_test_gap",
            [CheckStatus.FAIL],
        ),
        actions=[
            action_add_unified_result(
                check_id="unified.generalization_risk",
                check_name="Риск обобщения",
                status=CheckStatus.FAIL,
                severity=Severity.high,
                message=(
                    "Обнаружен высокий разрыв качества между train и test. "
                    "Это указывает на риск плохого обобщения модели."
                ),
                recommendation=(
                    "Проверьте drift признаков (numeric/categorical), признаки утечки "
                    "таргета и наличие дубликатов/пересечения объектов между train и test."
                ),
                reason="train/test gap со статусом FAIL",
                evidence=diagnostic_relation_evidence(
                    relation_type="model_symptom_requires_cause_analysis",
                    model_symptom="Train/test gap: модель заметно лучше работает на train, чем на test.",
                    likely_cause=(
                        "Переобучение, leakage, drift, дубликаты или некорректное разбиение."
                    ),
                    confidence="medium",
                    model_check_ids=["model.quality.train_vs_test_gap"],
                    why=(
                        "Сам gap не доказывает data-причину, но показывает, что качество "
                        "не переносится на test и требует поиска причины."
                    ),
                    validation_steps=[
                        "Проверить leakage, drift и дубликаты.",
                        "Ограничить сложность модели или усилить регуляризацию.",
                        "Повторить train/test gap после исправлений.",
                    ],
                ),
                tags=("unified", "link_rule", "generalization"),
            ),
            action_append_recommendation(
                target_check_id="model.quality.train_vs_test_gap",
                text=(
                    "Рекомендуется дополнительно проверить data.derived.drift_numeric, "
                    "data.derived.drift_categorical, data.derived.leakage_heuristics, "
                    "а также data.basic.duplicate_rows / duplicate_keys."
                ),
                reason="Связка разрыва качества с диагностикой данных",
            ),
        ],
        priority=10,
    ),

    LinkRule(
        rule_id="unified.rule.low_signal_or_bad_label",
        name="Гипотеза слабого сигнала или проблемной разметки",
        description=(
            "Если качество модели низкое и модель почти не лучше baseline, создается "
            "гипотеза о слабом сигнале в признаках или проблемах разметки."
        ),
        rationale=(
            "Сочетание низкого качества и слабого улучшения над baseline часто указывает "
            "на низкую информативность признаков, шумную разметку или базовые дефекты данных."
        ),
        condition=cond_all(
            cond_status_in("model.quality.basic_metrics", [CheckStatus.WARN, CheckStatus.FAIL]),
            cond_status_in("model.quality.baseline_comparison", [CheckStatus.WARN, CheckStatus.FAIL]),
        ),
        actions=[
            action_add_unified_result(
                check_id="unified.low_signal_or_bad_label",
                check_name="Слабый сигнал или проблемная разметка",
                status=CheckStatus.WARN,
                severity=Severity.medium,
                message=(
                    "Модель показывает низкое качество и слабый выигрыш над baseline. "
                    "Возможны слабая информативность признаков или проблемы качества разметки."
                ),
                recommendation=(
                    "Проверьте дисбаланс таргета, корректность разметки и базовое качество "
                    "признаков (типы, форматы, пропуски, категориальная кардинальность)."
                ),
                reason="Базовые метрики и сравнение с baseline",
                evidence=diagnostic_relation_evidence(
                    relation_type="model_symptom_requires_cause_analysis",
                    model_symptom="Модель слабо работает и почти не превосходит baseline.",
                    likely_cause=(
                        "Слабый сигнал в признаках, проблемная разметка, неподходящая модель "
                        "или существенные дефекты данных."
                    ),
                    confidence="medium",
                    model_check_ids=[
                        "model.quality.basic_metrics",
                        "model.quality.baseline_comparison",
                    ],
                    why=(
                        "Если модель не лучше простого baseline, проблема может быть не в "
                        "тонкой настройке, а в сигнале, target или постановке задачи."
                    ),
                    validation_steps=[
                        "Проверить разметку и распределение target.",
                        "Сравнить несколько простых моделей и feature sets.",
                        "Проверить data checks, которые могут объяснять слабый сигнал.",
                    ],
                ),
                tags=("unified", "link_rule", "signal_quality"),
            ),
        ],
        priority=20,
    ),

    LinkRule(
        rule_id="unified.rule.pipeline_or_feature_breakage",
        name="Подозрение на ошибку пайплайна или признаков",
        description=(
            "Если sanity-check предсказаний провален, формируется алерт о возможной "
            "поломке пайплайна предобработки или признаков."
        ),
        rationale=(
            "Константные предсказания, NaN/inf или доминирование одного класса обычно "
            "связаны с ошибками данных/фичей/предобработки, а не с тонкими аспектами модели."
        ),
        condition=cond_status_in("model.quality.prediction_sanity", [CheckStatus.FAIL]),
        actions=[
            action_add_unified_result(
                check_id="unified.pipeline_or_feature_breakage",
                check_name="Подозрение на ошибку пайплайна или признаков",
                status=CheckStatus.FAIL,
                severity=Severity.high,
                message=(
                    "Обнаружены признаки некорректного поведения предсказаний "
                    "(например, константные/аномальные значения)."
                ),
                recommendation=(
                    "Проверьте схему и типы данных, форматирование признаков, "
                    "константные признаки и корректность предобработки."
                ),
                reason="Проверка предсказаний со статусом FAIL",
                evidence=diagnostic_relation_evidence(
                    relation_type="model_issue_likely_training_or_pipeline",
                    model_symptom="Предсказания модели выглядят некорректно или вырождено.",
                    likely_cause=(
                        "Ошибка пайплайна признаков, кодирования классов, обучения модели "
                        "или схемы входных данных."
                    ),
                    confidence="high",
                    model_check_ids=["model.quality.prediction_sanity"],
                    why=(
                        "Константные, NaN/inf или сильно вырожденные предсказания обычно "
                        "связаны с грубой ошибкой подготовки данных или модели."
                    ),
                    validation_steps=[
                        "Проверить схему входных признаков на train и test.",
                        "Проверить кодирование target/classes и fit/predict пайплайн.",
                        "Запустить type/format/schema data checks.",
                    ],
                ),
                tags=("unified", "link_rule", "pipeline_breakage"),
            ),
        ],
        priority=5,
    ),

    LinkRule(
        rule_id="unified.rule.training_instability_cv",
        name="Нестабильность обучения по CV",
        description=(
            "Если качество сильно меняется на фолдах, формируется алерт о нестабильности "
            "обучения и рекомендации проверить статистические дефекты данных."
        ),
        rationale=(
            "Высокий разброс метрик на CV часто связан с выбросами, дисбалансом таргета, "
            "системными пропусками или неоднородностью данных."
        ),
        condition=cond_status_in("model.robustness.cv_stability", [CheckStatus.FAIL]),
        actions=[
            action_add_unified_result(
                check_id="unified.training_instability",
                check_name="Нестабильность обучения",
                status=CheckStatus.FAIL,
                severity=Severity.high,
                message=(
                    "Метрика качества существенно варьируется между фолдами CV, "
                    "что указывает на нестабильность модели."
                ),
                recommendation=(
                    "Проверьте выбросы, дисбаланс таргета, паттерны пропусков и дубликаты. "
                    "При необходимости пересмотрите разбиение и подготовку данных."
                ),
                reason="CV-устойчивость со статусом FAIL",
                evidence=diagnostic_relation_evidence(
                    relation_type="model_symptom_requires_cause_analysis",
                    model_symptom="Качество модели сильно меняется между CV-фолдами.",
                    likely_cause=(
                        "Неоднородные данные, выбросы, дисбаланс, связанные пропуски, "
                        "малый объем данных или нестабильный алгоритм."
                    ),
                    confidence="medium",
                    model_check_ids=["model.robustness.cv_stability"],
                    why=(
                        "Разброс на фолдах показывает, что оценка качества зависит от состава "
                        "выборки и требует поиска источника нестабильности."
                    ),
                    validation_steps=[
                        "Проверить outliers, imbalance и missingness patterns.",
                        "Проверить стратификацию или group-aware split.",
                        "Сравнить устойчивость после исправления найденных data-причин.",
                    ],
                ),
                tags=("unified", "link_rule", "stability"),
            ),
        ],
        priority=15,
    ),

    LinkRule(
        rule_id="unified.rule.training_instability_bootstrap",
        name="Нестабильность оценки по repeated split",
        description=(
            "Если repeated split / bootstrap дает высокий разброс качества, "
            "формируется алерт о нестабильности оценки."
        ),
        rationale=(
            "Повторные случайные разбиения являются независимым подтверждением "
            "нестабильности оценки качества модели."
        ),
        condition=cond_status_in("model.robustness.bootstrap_stability", [CheckStatus.FAIL]),
        actions=[
            action_add_unified_result(
                check_id="unified.estimate_instability",
                check_name="Нестабильность оценки",
                status=CheckStatus.FAIL,
                severity=Severity.high,
                message=(
                    "Оценка качества модели нестабильна на повторных случайных разбиениях."
                ),
                recommendation=(
                    "Проверьте объем и однородность данных, наличие выбросов, "
                    "дисбаланс таргета и чувствительность к составу выборки."
                ),
                reason="Bootstrap-устойчивость со статусом FAIL",
                evidence=diagnostic_relation_evidence(
                    relation_type="model_symptom_requires_cause_analysis",
                    model_symptom="Качество модели нестабильно на повторных разбиениях.",
                    likely_cause=(
                        "Недостаточный объем данных, неоднородность выборки, выбросы "
                        "или чувствительность алгоритма к отдельным наблюдениям."
                    ),
                    confidence="medium",
                    model_check_ids=["model.robustness.bootstrap_stability"],
                    why=(
                        "Если повторные разбиения дают разное качество, итоговая оценка "
                        "модели может быть ненадежной."
                    ),
                    validation_steps=[
                        "Проверить объем и представительность данных.",
                        "Проверить outliers/imbalance и влияние отдельных сегментов.",
                        "Повторить bootstrap stability после исправлений.",
                    ],
                ),
                tags=("unified", "link_rule", "stability"),
            ),
        ],
        priority=16,
    ),

    LinkRule(
        rule_id="unified.rule.leakage_suspected_from_top_features",
        name="Подозрение на утечку по важным признакам",
        description=(
            "Если среди наиболее важных признаков есть подозрительные по имени "
            "(id/target/status-подобные), формируется гипотеза об утечке."
        ),
        rationale=(
            "Подозрительные признаки в топе важности являются типовым маркером "
            "утечки таргета или некорректно сформированных признаков."
        ),
        condition=cond_status_in(
            "model.interpretability.top_features_sanity",
            [CheckStatus.WARN, CheckStatus.FAIL],
        ),
        actions=[
            action_add_unified_result(
                check_id="unified.leakage_suspected",
                check_name="Подозрение на утечку",
                status=CheckStatus.WARN,
                severity=Severity.high,
                message=(
                    "Обнаружены подозрительные признаки среди наиболее важных для модели. "
                    "Возможна утечка таргета."
                ),
                recommendation=(
                    "Проверьте состав признаков, исключите target/status/result/id-подобные "
                    "поля и выполните data.derived.leakage_heuristics."
                ),
                reason="Проверка важных признаков дала WARN или FAIL",
                evidence=diagnostic_relation_evidence(
                    relation_type="model_symptom_probably_explained_by_data_issue",
                    model_symptom="Модель опирается на подозрительные top features.",
                    likely_cause="Возможная утечка target через служебные или post-event признаки.",
                    confidence="medium",
                    model_check_ids=["model.interpretability.top_features_sanity"],
                    why=(
                        "Если target/status/id-подобный признак находится среди важных, "
                        "модель может использовать информацию, недоступную в реальном сценарии."
                    ),
                    validation_steps=[
                        "Проверить происхождение подозрительных признаков.",
                        "Исключить признаки и сравнить качество/важность повторно.",
                        "Запустить data.derived.leakage_heuristics.",
                    ],
                ),
                tags=("unified", "link_rule", "leakage"),
            ),
        ],
        priority=8,
    ),

    LinkRule(
        rule_id="unified.rule.leakage_confirmed_by_multiple_signals",
        name="Подозрение на утечку усилено несколькими сигналами",
        description=(
            "Если есть алерты leakage_heuristics и одновременно модельные симптомы "
            "(например, train-test gap), усиливается риск утечки."
        ),
        rationale=(
            "Независимое подтверждение со стороны data-checks и model-checks делает "
            "гипотезу утечки более обоснованной."
        ),
        condition=cond_all(
            cond_status_in("data.derived.leakage_heuristics", [CheckStatus.WARN, CheckStatus.FAIL]),
            cond_any(
                cond_status_in("model.quality.train_vs_test_gap", [CheckStatus.FAIL]),
                cond_status_in("model.interpretability.top_features_sanity", [CheckStatus.WARN, CheckStatus.FAIL]),
            ),
        ),
        actions=[
            action_add_unified_result(
                check_id="unified.leakage_suspected_reinforced",
                check_name="Усиленное подозрение на утечку",
                status=CheckStatus.FAIL,
                severity=Severity.high,
                message=(
                    "Гипотеза утечки таргета подтверждается несколькими независимыми сигналами "
                    "из data и model профилирования."
                ),
                recommendation=(
                    "Проведите ревизию признаков и схемы разбиения данных. "
                    "Приоритизируйте устранение подозрительных признаков."
                ),
                reason="Leakage-эвристики и модельные симптомы сработали вместе",
                evidence=diagnostic_relation_evidence(
                    relation_type="data_issue_probably_explains_model_symptom",
                    model_symptom="Есть признаки переобучения или подозрительные top features.",
                    likely_cause="Возможная утечка target, найденная data-эвристиками.",
                    confidence="high",
                    data_check_ids=["data.derived.leakage_heuristics"],
                    model_check_ids=[
                        "model.quality.train_vs_test_gap",
                        "model.interpretability.top_features_sanity",
                    ],
                    why=(
                        "Data leakage одновременно подтверждается data-check и модельным "
                        "симптомом, поэтому это вероятная причина искаженного качества."
                    ),
                    validation_steps=[
                        "Исключить подозрительные признаки и переобучить модель.",
                        "Проверить train/test gap и top_features после исключения.",
                        "Проверить схему разбиения и момент доступности признаков.",
                    ],
                ),
                tags=("unified", "link_rule", "leakage", "reinforced"),
            ),
        ],
        priority=7,
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_missing_values",
        data_check_id="data.basic.missing_values",
        model_check_ids=[
            "model.quality.basic_metrics",
            "model.robustness.cv_stability",
            "model.robustness.bootstrap_stability",
            "model.robustness.subgroup_metrics",
            "model.interpretability.error_slices",
        ],
        unified_check_id="unified.important_feature_missing_values",
        name="Модельный симптом может объясняться пропусками в важных признаках",
        check_name="Симптом модели связан с пропусками",
        description=(
            "Если у модели есть слабое качество/нестабильность/слабые сегменты, "
            "а пропуски затрагивают важные признаки, создается связь data->model."
        ),
        rationale=(
            "Пропуски в важных признаках могут приводить к нестабильному обучению, "
            "плохим сегментам и деградации качества."
        ),
        model_symptom="Слабое качество, нестабильность или проблемные сегменты модели.",
        likely_cause="Пропуски в признаках, важных для текущей модели.",
        why=(
            "Модель опирается на признаки, в которых есть заметные пропуски; "
            "такие пропуски могут искажать обучение и поведение на отдельных сегментах."
        ),
        validation_steps=[
            "Сравнить качество до и после выбранной стратегии обработки пропусков.",
            "Проверить отдельный missing-indicator для совпавших признаков.",
            "Повторить unified прогон и сравнить отчет через compare_reports.",
        ],
        message=(
            "Пропуски в важных признаках являются вероятным объяснением "
            "наблюдаемого модельного симптома."
        ),
        recommendation=(
            "Проверьте совпавшие признаки: стратегию imputing, отдельный индикатор "
            "пропуска и устойчивость качества после исправления."
        ),
        target_recommendation=(
            "Приоритет выше: пропуски пересекаются с признаками, важными для модели."
        ),
        priority=21,
        tags=("important_feature", "missing_values"),
        extra_conditions=(cond_any(
            _data_issue_condition("model.quality.basic_metrics"),
            _data_issue_condition("model.robustness.cv_stability"),
            _data_issue_condition("model.robustness.bootstrap_stability"),
            _data_issue_condition("model.robustness.subgroup_metrics"),
            _data_issue_condition("model.interpretability.error_slices"),
        ),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_type_issue",
        data_check_id="data.basic.type_consistency",
        model_check_ids=["model.quality.prediction_sanity", "model.quality.basic_metrics"],
        unified_check_id="unified.important_feature_type_issue",
        name="Модельный симптом может объясняться типами важных признаков",
        check_name="Симптом модели связан с типами",
        description=(
            "Если sanity/качество модели проблемные, а важные признаки имеют ошибки "
            "типов или парсинга, создается связь data->model."
        ),
        rationale=(
            "Ошибки типов в ключевых признаках могут менять значения после парсинга "
            "и напрямую влиять на предсказания."
        ),
        model_symptom="Подозрительные предсказания или слабое качество модели.",
        likely_cause="Проблемы типов или парсинга в важных признаках.",
        why=(
            "Если важный признак некорректно приводится к типу, модель получает "
            "искаженное представление входных данных."
        ),
        validation_steps=[
            "Зафиксировать схему данных и исправить плохие значения в совпавших признаках.",
            "Повторить предсказания и проверить prediction_sanity.",
            "Сравнить качество модели до и после приведения типов.",
        ],
        message=(
            "Проблемы типов в важных признаках могут объяснять слабость или странное "
            "поведение модели."
        ),
        recommendation=(
            "Зафиксируйте ожидаемую схему, проверьте плохие значения и повторите "
            "профилирование после приведения типов."
        ),
        target_recommendation=(
            "Приоритет выше: проблемы типов пересекаются с важными признаками модели."
        ),
        priority=22,
        tags=("important_feature", "types"),
        extra_conditions=(cond_any(
            cond_status_in("model.quality.prediction_sanity", [CheckStatus.FAIL]),
            _data_issue_condition("model.quality.basic_metrics"),
        ),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_format_issue",
        data_check_id="data.basic.format_inconsistency",
        model_check_ids=["model.quality.prediction_sanity", "model.quality.basic_metrics"],
        unified_check_id="unified.important_feature_format_issue",
        name="Модельный симптом может объясняться форматами важных признаков",
        check_name="Симптом модели связан с форматами",
        description=(
            "Если модель работает слабо или странно, а важные категориальные признаки "
            "имеют неоднородные форматы, создается связь data->model."
        ),
        rationale=(
            "Разные написания одной категории в важном признаке могут создавать "
            "ложные категории и ухудшать переносимость модели."
        ),
        model_symptom="Слабое качество или подозрительные предсказания модели.",
        likely_cause="Неоднородные строковые форматы в важных признаках.",
        why=(
            "Одна и та же категория может попадать в модель как несколько разных значений, "
            "если важный признак не нормализован."
        ),
        validation_steps=[
            "Нормализовать совпавшие строковые признаки.",
            "Проверить кодирование категорий после нормализации.",
            "Сравнить качество и prediction_sanity после повторного прогона.",
        ],
        message=(
            "Форматные проблемы в важных признаках могут объяснять слабость или "
            "нестабильность предсказаний."
        ),
        recommendation=(
            "Нормализуйте регистр, пробелы и варианты написания совпавших признаков, "
            "затем сравните качество модели до и после очистки."
        ),
        target_recommendation=(
            "Приоритет выше: форматные проблемы затрагивают важные признаки модели."
        ),
        priority=23,
        tags=("important_feature", "format"),
        extra_conditions=(cond_any(
            cond_status_in("model.quality.prediction_sanity", [CheckStatus.FAIL]),
            _data_issue_condition("model.quality.basic_metrics"),
        ),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_high_cardinality",
        data_check_id="data.basic.categorical_cardinality",
        model_check_ids=["model.quality.train_vs_test_gap"],
        unified_check_id="unified.important_feature_high_cardinality",
        name="Переобучение может объясняться высококардинальным важным признаком",
        check_name="Train/test gap связан с кардинальностью",
        description=(
            "Если есть train/test gap, а важный категориальный признак имеет высокую "
            "кардинальность, создается связь data->model."
        ),
        rationale=(
            "Высокая кардинальность в важном признаке часто означает переобучение "
            "на идентификаторах, редких категориях или технических кодах."
        ),
        model_symptom="Заметный разрыв качества между train и test.",
        likely_cause="Высокая кардинальность важного категориального признака.",
        why=(
            "Модель может запоминать редкие категории или id-подобные значения, "
            "что хорошо работает на train и хуже переносится на test."
        ),
        validation_steps=[
            "Проверить, не является ли совпавший признак идентификатором.",
            "Сравнить качество после агрегации редких категорий или удаления признака.",
            "Повторить train/test gap check после изменения кодирования.",
        ],
        message=(
            "Высококардинальный важный признак может объяснять переобучение модели."
        ),
        recommendation=(
            "Проверьте, не является ли совпавший признак идентификатором. "
            "Рассмотрите агрегацию редких категорий или другую схему кодирования."
        ),
        target_recommendation=(
            "Приоритет выше: высококардинальные признаки используются моделью как важные."
        ),
        priority=24,
        tags=("important_feature", "cardinality"),
        extra_conditions=(cond_status_in("model.quality.train_vs_test_gap", [CheckStatus.FAIL]),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_zero_variance",
        data_check_id="data.basic.descriptive_stats_sanity",
        model_check_ids=["model.quality.prediction_sanity", "model.quality.basic_metrics"],
        unified_check_id="unified.important_feature_zero_variance",
        name="Модельный симптом может объясняться константным важным признаком",
        check_name="Симптом модели связан с константностью",
        description=(
            "Если модель работает слабо или странно, а важный признак выглядит "
            "константным, создается связь с возможной поломкой данных/пайплайна."
        ),
        rationale=(
            "Константный признак не должен иметь существенную важность на текущих данных; "
            "такое совпадение требует проверки схемы и этапов подготовки."
        ),
        model_symptom="Слабое качество или подозрительные предсказания модели.",
        likely_cause="Важный признак стал константным в проверяемых данных.",
        why=(
            "Если признак был важен, но в текущих данных не несет вариативности, "
            "модель может получать неполную или сломанную входную информацию."
        ),
        validation_steps=[
            "Проверить расчет совпавшего признака на train и test.",
            "Проверить, не потерялись ли значения при подготовке данных.",
            "Сравнить качество после восстановления вариативности признака.",
        ],
        message=(
            "Константность важного признака может объяснять слабое или странное "
            "поведение модели."
        ),
        recommendation=(
            "Проверьте, одинаково ли признак считается на train и test, "
            "и не потерялись ли значения на этапе подготовки данных."
        ),
        target_recommendation=(
            "Приоритет выше: константный признак пересекается со списком важных признаков."
        ),
        priority=24,
        tags=("important_feature", "zero_variance"),
        extra_conditions=(cond_any(
            cond_status_in("model.quality.prediction_sanity", [CheckStatus.FAIL]),
            _data_issue_condition("model.quality.basic_metrics"),
        ),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_outliers",
        data_check_id="data.derived.outliers_univariate",
        model_check_ids=[
            "model.robustness.noise_sensitivity",
            "model.robustness.cv_stability",
            "model.robustness.bootstrap_stability",
            "model.interpretability.residual_analysis",
        ],
        unified_check_id="unified.important_feature_outliers",
        name="Нестабильность модели может объясняться выбросами",
        check_name="Нестабильность связана с выбросами",
        description=(
            "Если модель нестабильна/чувствительна, а выбросы затрагивают важные "
            "признаки, создается связь data->model."
        ),
        rationale=(
            "Выбросы в признаках с высокой модельной важностью могут сильнее влиять "
            "на качество и устойчивость, чем выбросы в слабых признаках."
        ),
        model_symptom="Нестабильность качества, чувствительность к шуму или проблемные остатки.",
        likely_cause="Выбросы в признаках, важных для модели.",
        why=(
            "Модель опирается на признаки с выбросами; крайние значения могут менять "
            "границы решения, метрики на разбиениях и регрессионные остатки."
        ),
        validation_steps=[
            "Проверить природу выбросов в совпавших признаках.",
            "Сравнить качество после winsorization, robust scaling или удаления ошибок данных.",
            "Повторить checks устойчивости и residual analysis.",
        ],
        message=(
            "Выбросы в важных признаках являются вероятным объяснением "
            "нестабильности или чувствительности модели."
        ),
        recommendation=(
            "Проверьте природу выбросов в совпавших признаках и сравните модель "
            "после winsorization, robust scaling или фильтрации ошибок данных."
        ),
        target_recommendation=(
            "Приоритет выше: выбросы пересекаются с важными признаками модели."
        ),
        priority=25,
        tags=("important_feature", "outliers"),
        extra_conditions=(cond_any(
            _data_issue_condition("model.robustness.noise_sensitivity"),
            _data_issue_condition("model.robustness.cv_stability"),
            _data_issue_condition("model.robustness.bootstrap_stability"),
            _data_issue_condition("model.interpretability.residual_analysis"),
        ),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_correlation",
        data_check_id="data.derived.correlation_pairs",
        model_check_ids=[
            "model.quality.train_vs_test_gap",
            "model.robustness.cv_stability",
            "model.robustness.bootstrap_stability",
        ],
        unified_check_id="unified.important_feature_correlation",
        name="Нестабильность может объясняться коррелирующими важными признаками",
        check_name="Симптом модели связан с корреляциями",
        description=(
            "Если есть gap/нестабильность, а важные признаки сильно коррелируют, "
            "создается слабая, но полезная связь data->model."
        ),
        rationale=(
            "Высокая корреляция важных признаков может делать важность неустойчивой "
            "и усложнять выбор признаков для финального пайплайна."
        ),
        model_symptom="Train/test gap или нестабильность качества на разбиениях.",
        likely_cause="Сильно коррелирующие важные признаки.",
        why=(
            "Избыточные важные признаки могут усиливать переобучение и делать вклад "
            "признаков нестабильным между разбиениями."
        ),
        validation_steps=[
            "Проверить совпавшие коррелирующие пары.",
            "Сравнить качество после удаления или объединения избыточных признаков.",
            "Повторить train/test gap и stability checks.",
        ],
        message=(
            "Коррелирующие важные признаки могут частично объяснять gap или "
            "нестабильность модели."
        ),
        recommendation=(
            "Проверьте пары совпавших признаков и оцените качество после удаления "
            "или объединения избыточных признаков."
        ),
        target_recommendation=(
            "Приоритет выше: корреляции затрагивают признаки, важные для модели."
        ),
        priority=26,
        confidence="low",
        tags=("important_feature", "correlation"),
        extra_conditions=(cond_any(
            cond_status_in("model.quality.train_vs_test_gap", [CheckStatus.FAIL]),
            _data_issue_condition("model.robustness.cv_stability"),
            _data_issue_condition("model.robustness.bootstrap_stability"),
        ),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_vif",
        data_check_id="data.derived.multicollinearity_vif",
        model_check_ids=[
            "model.quality.train_vs_test_gap",
            "model.robustness.cv_stability",
            "model.robustness.bootstrap_stability",
        ],
        unified_check_id="unified.important_feature_vif",
        name="Нестабильность может объясняться мультиколлинеарностью",
        check_name="Симптом модели связан с VIF",
        description=(
            "Если есть gap/нестабильность, а высокий VIF затрагивает важные признаки, "
            "создается связь data->model."
        ),
        rationale=(
            "Мультиколлинеарность особенно опасна, когда затрагивает признаки, "
            "которые модель использует как ключевые."
        ),
        model_symptom="Train/test gap или нестабильность качества на разбиениях.",
        likely_cause="Мультиколлинеарность важных признаков.",
        why=(
            "Сильно зависимые признаки могут делать обучение и интерпретацию нестабильными, "
            "особенно для линейных моделей и моделей с регуляризацией."
        ),
        validation_steps=[
            "Проверить совпавшие признаки с высоким VIF.",
            "Сравнить качество после удаления/агрегации зависимых признаков.",
            "Повторить checks устойчивости и интерпретации.",
        ],
        message=(
            "Мультиколлинеарность важных признаков может частично объяснять "
            "gap или нестабильность модели."
        ),
        recommendation=(
            "Проверьте совпавшие признаки, удалите дублирующую информацию "
            "или используйте регуляризацию/отбор признаков."
        ),
        target_recommendation=(
            "Приоритет выше: мультиколлинеарность затрагивает важные признаки модели."
        ),
        priority=27,
        confidence="low",
        tags=("important_feature", "multicollinearity"),
        extra_conditions=(cond_any(
            cond_status_in("model.quality.train_vs_test_gap", [CheckStatus.FAIL]),
            _data_issue_condition("model.robustness.cv_stability"),
            _data_issue_condition("model.robustness.bootstrap_stability"),
        ),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_missingness_pattern",
        data_check_id="data.derived.missingness_patterns",
        model_check_ids=[
            "model.robustness.cv_stability",
            "model.robustness.bootstrap_stability",
            "model.robustness.subgroup_metrics",
            "model.interpretability.error_slices",
        ],
        unified_check_id="unified.important_feature_missingness_pattern",
        name="Сегментная слабость может объясняться паттернами пропусков",
        check_name="Симптом модели связан с паттернами пропусков",
        description=(
            "Если модель нестабильна или имеет слабые сегменты, а связанные пропуски "
            "затрагивают важные признаки, создается связь data->model."
        ),
        rationale=(
            "Связанные пропуски в важных признаках могут отражать неслучайный механизм "
            "пропусков и создавать разные режимы работы модели."
        ),
        model_symptom="Нестабильность или слабые сегменты модели.",
        likely_cause="Связанные паттерны пропусков в важных признаках.",
        why=(
            "Неслучайные пропуски могут выделять скрытые сегменты, на которых модель "
            "получает неполную информацию и ошибается чаще."
        ),
        validation_steps=[
            "Проверить качество отдельно для строк с совпавшими паттернами пропусков.",
            "Добавить индикаторы пропусков или изменить стратегию imputing.",
            "Повторить subgroup/error-slice checks после исправления.",
        ],
        message=(
            "Паттерны пропусков в важных признаках могут объяснять сегментную "
            "слабость или нестабильность модели."
        ),
        recommendation=(
            "Проверьте источник связанных пропусков и качество модели отдельно "
            "для сегментов с заполненными и пропущенными значениями."
        ),
        target_recommendation=(
            "Приоритет выше: связанные пропуски затрагивают важные признаки модели."
        ),
        priority=28,
        tags=("important_feature", "missingness"),
        extra_conditions=(cond_any(
            _data_issue_condition("model.robustness.cv_stability"),
            _data_issue_condition("model.robustness.bootstrap_stability"),
            _data_issue_condition("model.robustness.subgroup_metrics"),
            _data_issue_condition("model.interpretability.error_slices"),
        ),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_numeric_drift",
        data_check_id="data.derived.drift_numeric",
        model_check_ids=["model.quality.train_vs_test_gap", "model.quality.basic_metrics"],
        unified_check_id="unified.important_feature_numeric_drift",
        name="Проблема обобщения может объясняться drift важного числового признака",
        check_name="Симптом модели связан с numeric drift",
        description=(
            "Если качество/обобщение модели проблемное, а numeric drift затрагивает "
            "важные признаки, создается связь data->model."
        ),
        rationale=(
            "Drift в важных признаках сильнее связан с будущей деградацией качества, "
            "чем drift в слабо используемых колонках."
        ),
        model_symptom="Слабое качество или заметный train/test gap.",
        likely_cause="Drift числовых признаков, важных для модели.",
        why=(
            "Модель опирается на признаки, распределение которых изменилось между "
            "baseline/current или train/test выборками."
        ),
        validation_steps=[
            "Проверить совпавшие признаки на сдвиг источников данных.",
            "Сравнить качество отдельно на baseline и current выборках.",
            "Повторить обучение/адаптацию модели и сравнить report comparison.",
        ],
        message=(
            "Numeric drift в важных признаках является вероятным объяснением "
            "слабого качества или train/test gap."
        ),
        recommendation=(
            "Проверьте стабильность источников совпавших признаков и сравните качество "
            "на baseline/current выборках."
        ),
        target_recommendation=(
            "Приоритет выше: числовой drift затрагивает важные признаки модели."
        ),
        priority=29,
        tags=("important_feature", "drift"),
        extra_conditions=(cond_any(
            cond_status_in("model.quality.train_vs_test_gap", [CheckStatus.FAIL]),
            _data_issue_condition("model.quality.basic_metrics"),
        ),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_categorical_drift",
        data_check_id="data.derived.drift_categorical",
        model_check_ids=["model.quality.train_vs_test_gap", "model.quality.basic_metrics"],
        unified_check_id="unified.important_feature_categorical_drift",
        name="Проблема обобщения может объясняться drift важного категориального признака",
        check_name="Симптом модели связан с categorical drift",
        description=(
            "Если качество/обобщение модели проблемное, а categorical drift затрагивает "
            "важные признаки, создается связь data->model."
        ),
        rationale=(
            "Появление, исчезновение или перераспределение категорий в важных признаках "
            "может ломать закодированные моделью закономерности."
        ),
        model_symptom="Слабое качество или заметный train/test gap.",
        likely_cause="Drift категориальных признаков, важных для модели.",
        why=(
            "Модель опирается на категории, распределение которых изменилось; "
            "новые или исчезнувшие категории могут менять качество предсказаний."
        ),
        validation_steps=[
            "Проверить новые/исчезнувшие категории в совпавших признаках.",
            "Сравнить качество отдельно на baseline и current выборках.",
            "Проверить кодирование редких и неизвестных категорий.",
        ],
        message=(
            "Categorical drift в важных признаках является вероятным объяснением "
            "слабого качества или train/test gap."
        ),
        recommendation=(
            "Проверьте новые/исчезнувшие категории, кодирование редких значений "
            "и качество модели на текущем периоде."
        ),
        target_recommendation=(
            "Приоритет выше: категориальный drift затрагивает важные признаки модели."
        ),
        priority=30,
        tags=("important_feature", "drift"),
        extra_conditions=(cond_any(
            cond_status_in("model.quality.train_vs_test_gap", [CheckStatus.FAIL]),
            _data_issue_condition("model.quality.basic_metrics"),
        ),),
    ),

    _important_feature_data_cause_rule(
        rule_id="unified.rule.important_feature_leakage_signal",
        data_check_id="data.derived.leakage_heuristics",
        model_check_ids=[
            "model.quality.train_vs_test_gap",
            "model.interpretability.top_features_sanity",
        ],
        unified_check_id="unified.important_feature_leakage_signal",
        name="Модельный симптом может объясняться утечкой в важном признаке",
        check_name="Симптом модели связан с leakage",
        description=(
            "Если leakage-эвристики совпадают с важными признаками модели, "
            "и есть модельные признаки переобучения/подозрительной важности, "
            "создается сильная связь data->model."
        ),
        rationale=(
            "Признак, который одновременно похож на утечку и дает большой вклад "
            "в качество модели, требует первоочередной проверки."
        ),
        model_symptom="Train/test gap или подозрительные top features.",
        likely_cause="Возможная утечка таргета в важном признаке.",
        why=(
            "Модель, вероятно, опирается на признак, который содержит информацию "
            "о target или появляется после события."
        ),
        validation_steps=[
            "Временно исключить совпавшие признаки и переобучить модель.",
            "Сравнить качество, train/test gap и stability после исключения.",
            "Проверить происхождение признака и момент его доступности.",
        ],
        message=(
            "Утечка в важном признаке является сильным объяснением обнаруженного "
            "модельного симптома."
        ),
        recommendation=(
            "Временно исключите совпавшие признаки, переобучите модель и сравните "
            "качество, train/test gap и стабильность."
        ),
        target_recommendation=(
            "Приоритет критичный: leakage-сигнал пересекается с важными признаками модели."
        ),
        priority=9,
        status=CheckStatus.FAIL,
        severity=Severity.high,
        confidence="high",
        tags=("important_feature", "leakage"),
        extra_conditions=(cond_any(
            cond_status_in("model.quality.train_vs_test_gap", [CheckStatus.FAIL]),
            _data_issue_condition("model.interpretability.top_features_sanity"),
        ),),
    ),

    LinkRule(
        rule_id="unified.rule.missing_values_impact_escalation",
        name="Повышение приоритета пропусков по модельным симптомам",
        description=(
            "Если есть значимые пропуски и одновременно модель нестабильна/слаба, "
            "повышается приоритет проблемы пропусков."
        ),
        rationale=(
            "Пропуски могут быть допустимы сами по себе, но становятся более критичными, "
            "если модель уже демонстрирует низкое качество или нестабильность."
        ),
        condition=cond_all(
            cond_status_in("data.basic.missing_values", [CheckStatus.WARN, CheckStatus.FAIL]),
            cond_any(
                cond_status_in("model.robustness.cv_stability", [CheckStatus.WARN, CheckStatus.FAIL]),
                cond_status_in("model.quality.basic_metrics", [CheckStatus.WARN, CheckStatus.FAIL]),
            ),
        ),
        actions=[
            action_add_unified_result(
                check_id="unified.model_issue_explained_by_missing_values",
                check_name="Симптом модели связан с пропусками",
                status=CheckStatus.WARN,
                severity=Severity.high,
                message=(
                    "Пропуски являются вероятной data-причиной слабого качества "
                    "или нестабильности модели."
                ),
                recommendation=(
                    "Проверьте стратегию обработки пропусков, missing-indicators и "
                    "паттерны пропусков. После исправления сравните новый прогон с текущим."
                ),
                reason="Пропуски и модельные симптомы сработали вместе",
                evidence=diagnostic_relation_evidence(
                    relation_type="data_issue_probably_explains_model_symptom",
                    model_symptom="Слабое качество или нестабильность модели.",
                    likely_cause="Значимые пропуски в данных.",
                    confidence="medium",
                    data_check_ids=["data.basic.missing_values"],
                    model_check_ids=[
                        "model.robustness.cv_stability",
                        "model.quality.basic_metrics",
                    ],
                    why=(
                        "Пропуски могут менять доступность сигнала для модели и создавать "
                        "разные режимы предсказаний."
                    ),
                    validation_steps=[
                        "Проверить missingness_patterns.",
                        "Сравнить качество после imputing и missing-indicators.",
                        "Повторить model quality/stability checks после исправления.",
                    ],
                ),
                tags=("unified", "link_rule", "missing_values"),
            ),
            action_bump_severity(
                target_check_id="data.basic.missing_values",
                bump_by_one_level=True,
                reason="Пропуски подтверждаются модельными симптомами",
            ),
            action_append_recommendation(
                target_check_id="data.basic.missing_values",
                text=(
                    "Рекомендуется дополнительно проверить паттерны пропусков "
                    "(data.derived.missingness_patterns) и стратегию обработки пропусков."
                ),
                reason="Пропуски и модельные симптомы сработали вместе",
            ),
        ],
        priority=25,
    ),

    LinkRule(
        rule_id="unified.rule.duplicate_leak_risk",
        name="Риск утечки через дубликаты в разбиении",
        description=(
            "Если обнаружены дубликаты и модель показывает подозрительно хорошее качество, "
            "формируется риск утечки через пересечение train/test."
        ),
        rationale=(
            "Попадание одинаковых (или почти одинаковых) объектов в train и test может "
            "искусственно завышать качество модели."
        ),
        condition=cond_all(
            cond_any(
                cond_status_in("data.basic.duplicate_rows", [CheckStatus.WARN, CheckStatus.FAIL]),
                cond_status_in("data.basic.duplicate_keys", [CheckStatus.WARN, CheckStatus.FAIL]),
            ),
            cond_status_in("model.quality.basic_metrics", [CheckStatus.OK]),
        ),
        actions=[
            action_add_unified_result(
                check_id="unified.duplicate_leak_risk",
                check_name="Риск утечки через дубликаты",
                status=CheckStatus.WARN,
                severity=Severity.medium,
                message=(
                    "Обнаружены дубликаты при хорошем качестве модели. "
                    "Существует риск утечки через некорректное разбиение train/test."
                ),
                recommendation=(
                    "Проверьте отсутствие пересечения объектов между train и test, "
                    "особенно по ключевым идентификаторам."
                ),
                reason="Дубликаты обнаружены при хороших модельных метриках",
                evidence=diagnostic_relation_evidence(
                    relation_type="data_issue_may_explain_suspicious_model_quality",
                    model_symptom="Качество модели выглядит хорошим на фоне дубликатов.",
                    likely_cause="Возможное пересечение одинаковых объектов между train и test.",
                    confidence="medium",
                    data_check_ids=[
                        "data.basic.duplicate_rows",
                        "data.basic.duplicate_keys",
                    ],
                    model_check_ids=["model.quality.basic_metrics"],
                    why=(
                        "Дубликаты могут искусственно завышать качество, если похожие "
                        "объекты попадают и в обучение, и в тест."
                    ),
                    validation_steps=[
                        "Проверить пересечение объектов между train и test.",
                        "Удалить или сгруппировать дубликаты до разбиения.",
                        "Сравнить качество после корректного split.",
                    ],
                ),
                tags=("unified", "link_rule", "duplicates", "leakage"),
            ),
        ],
        priority=40,
    ),

    LinkRule(
        rule_id="unified.rule.data_shift_impact",
        name="Влияние сдвига данных на качество модели",
        description=(
            "Если выявлен сильный дрейф и одновременно наблюдаются проблемы качества "
            "или обобщения модели, формируется алерт о влиянии сдвига данных."
        ),
        rationale=(
            "Сам по себе дрейф важен, но диагностически наиболее ценен, когда он "
            "сопровождается ухудшением качества модели."
        ),
        condition=cond_all(
            cond_any(
                cond_status_in("data.derived.drift_numeric", [CheckStatus.FAIL]),
                cond_status_in("data.derived.drift_categorical", [CheckStatus.FAIL]),
            ),
            cond_any(
                cond_status_in("model.quality.basic_metrics", [CheckStatus.WARN, CheckStatus.FAIL]),
                cond_status_in("model.quality.train_vs_test_gap", [CheckStatus.FAIL]),
            ),
        ),
        actions=[
            action_add_unified_result(
                check_id="unified.data_shift_impact",
                check_name="Влияние сдвига данных",
                status=CheckStatus.FAIL,
                severity=Severity.high,
                message=(
                    "Сильный сдвиг распределений признаков сопровождается ухудшением "
                    "качества/обобщающей способности модели."
                ),
                recommendation=(
                    "Проверьте актуальность данных, стабильность пайплайна подготовки признаков "
                    "и рассмотрите переобучение/адаптацию модели на новых данных."
                ),
                reason="Drift сопровождается деградацией модели",
                evidence=diagnostic_relation_evidence(
                    relation_type="data_issue_probably_explains_model_symptom",
                    model_symptom="Слабое качество или плохое обобщение модели.",
                    likely_cause="Сильный drift распределений признаков.",
                    confidence="high",
                    data_check_ids=[
                        "data.derived.drift_numeric",
                        "data.derived.drift_categorical",
                    ],
                    model_check_ids=[
                        "model.quality.basic_metrics",
                        "model.quality.train_vs_test_gap",
                    ],
                    why=(
                        "Если распределения данных заметно изменились и модель одновременно "
                        "деградирует, drift является сильной вероятной причиной."
                    ),
                    validation_steps=[
                        "Сравнить качество на baseline/current выборках.",
                        "Проверить drift по важным признакам.",
                        "Переобучить или адаптировать модель и сравнить отчеты.",
                    ],
                ),
                tags=("unified", "link_rule", "drift"),
            ),
        ],
        priority=12,
    ),

    LinkRule(
        rule_id="unified.rule.imbalance_metric_misleading",
        name="Дисбаланс может объяснять модельные симптомы",
        description=(
            "Если обнаружен дисбаланс таргета и есть проблемы качества, порога, "
            "калибровки или устойчивости, формируется связь data->model."
        ),
        rationale=(
            "При дисбалансе таргета модель может хорошо угадывать большинство, "
            "но плохо работать по целевому меньшинству, порогам и вероятностям."
        ),
        condition=cond_all(
            cond_status_in("data.derived.target_imbalance", [CheckStatus.WARN, CheckStatus.FAIL]),
            cond_any(
                cond_status_in("model.quality.basic_metrics", [CheckStatus.WARN, CheckStatus.FAIL]),
                cond_status_in("model.quality.threshold_report", [CheckStatus.WARN, CheckStatus.FAIL]),
                cond_status_in("model.quality.baseline_comparison", [CheckStatus.WARN, CheckStatus.FAIL]),
                cond_status_in("model.robustness.calibration_check", [CheckStatus.WARN, CheckStatus.FAIL]),
                cond_status_in("model.robustness.cv_stability", [CheckStatus.WARN, CheckStatus.FAIL]),
            ),
        ),
        actions=[
            action_add_unified_result(
                check_id="unified.imbalance_metric_misleading",
                check_name="Симптом модели связан с дисбалансом",
                status=CheckStatus.WARN,
                severity=Severity.high,
                message=(
                    "Дисбаланс таргета является вероятным объяснением проблем "
                    "качества, порога, калибровки или устойчивости модели."
                ),
                recommendation=(
                    "Используйте метрики, чувствительные к меньшинству, стратифицированные "
                    "разбиения, class weights/балансировку и отдельный подбор порога."
                ),
                reason="Дисбаланс таргета и проблемное качество модели",
                evidence=diagnostic_relation_evidence(
                    relation_type="data_issue_probably_explains_model_symptom",
                    model_symptom=(
                        "Проблемные метрики, порог, калибровка, baseline comparison "
                        "или нестабильность оценки."
                    ),
                    likely_cause="Дисбаланс классов/target.",
                    confidence="high",
                    data_check_ids=["data.derived.target_imbalance"],
                    model_check_ids=[
                        "model.quality.basic_metrics",
                        "model.quality.threshold_report",
                        "model.quality.baseline_comparison",
                        "model.robustness.calibration_check",
                        "model.robustness.cv_stability",
                    ],
                    why=(
                        "При дисбалансе модель может оптимизироваться под большинство, "
                        "терять recall/F1 по меньшинству и давать плохо калиброванные вероятности."
                    ),
                    validation_steps=[
                        "Проверить confusion matrix/recall/F1 по классам.",
                        "Сравнить stratified split, class weights или resampling.",
                        "Подобрать threshold после балансировки и сравнить report comparison.",
                    ],
                ),
                tags=("unified", "link_rule", "imbalance"),
            ),
        ],
        priority=35,
    ),
)
