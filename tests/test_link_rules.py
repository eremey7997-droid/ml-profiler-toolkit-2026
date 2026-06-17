from __future__ import annotations

import unittest

from profiler.checks.unified.link_rules import (
    ConditionOp,
    LinkRule,
    LinkRuleConfig,
    ResultsIndex,
    RuleAction,
    RuleActionType,
    RuleCondition,
    action_add_unified_result,
    action_append_recommendation,
    action_bump_severity,
    apply_link_rules,
    cond_all,
    cond_columns_intersect,
    cond_metric_gt,
    cond_status_in,
)
from profiler.core.types import CheckResult, CheckStatus, Severity


def result(
    check_id: str,
    status: CheckStatus,
    *,
    severity: Severity = Severity.low,
    metrics: dict | None = None,
    evidence: dict | None = None,
    tags: tuple[str, ...] = (),
) -> CheckResult:
    return CheckResult(
        check_id=check_id,
        check_name=check_id,
        status=status,
        severity=severity,
        metrics=metrics or {},
        evidence=evidence or {},
        message=f"{check_id} message",
        recommendation="",
        tags=tags,
    )


class LinkRulesTest(unittest.TestCase):
    """
    Проверяет исполняемый слой link_rules.

    Условия и действия тестируются на искусственных CheckResult без запуска data/model suites.
    """

    def test_results_index_and_conditions(self):
        items = [
            result("model.quality.train_vs_test_gap", CheckStatus.FAIL, metrics={"gap": 0.25}, tags=("model",)),
            result("data.derived.drift_numeric", CheckStatus.WARN),
        ]
        index = ResultsIndex.from_results(items)

        self.assertTrue(index.has("model.quality.train_vs_test_gap"))
        self.assertTrue(cond_status_in("model.quality.train_vs_test_gap", [CheckStatus.FAIL]).evaluate(index))
        self.assertTrue(cond_metric_gt("model.quality.train_vs_test_gap", "gap", 0.20).evaluate(index))
        self.assertTrue(RuleCondition(
            op=ConditionOp.TAG_CONTAINS,
            check_id="model.quality.train_vs_test_gap",
            tag="model",
        ).evaluate(index))
        self.assertTrue(cond_all(
            cond_status_in("model.quality.train_vs_test_gap", [CheckStatus.FAIL]),
            cond_status_in("data.derived.drift_numeric", [CheckStatus.WARN]),
        ).evaluate(index))

    def test_column_intersection_condition_uses_evidence(self):
        items = [
            result(
                "model.interpretability.permutation_importance",
                CheckStatus.OK,
                evidence={
                    "top_features": [
                        {"feature": "income", "importance": 0.42},
                        {"feature": "age", "importance": 0.21},
                    ],
                },
            ),
            result(
                "data.basic.missing_values",
                CheckStatus.WARN,
                evidence={"top_missing_cols": [{"name": "income", "missing_share": 0.3}]},
            ),
        ]
        index = ResultsIndex.from_results(items)

        self.assertEqual(
            index.column_intersection(
                "model.interpretability.permutation_importance",
                "data.basic.missing_values",
            ),
            {"income"},
        )
        self.assertTrue(cond_columns_intersect(
            "model.interpretability.permutation_importance",
            "data.basic.missing_values",
        ).evaluate(index))

    def test_default_rules_add_important_feature_missing_values_alert(self):
        output = apply_link_rules([
            result(
                "model.interpretability.permutation_importance",
                CheckStatus.OK,
                evidence={"top_features": [{"feature": "income", "importance": 0.42}]},
            ),
            result(
                "data.basic.missing_values",
                CheckStatus.WARN,
                severity=Severity.medium,
                evidence={"top_missing_cols": [{"name": "income", "missing_share": 0.3}]},
            ),
            result("model.quality.basic_metrics", CheckStatus.WARN, severity=Severity.medium),
        ])

        unified_by_id = {item.check_id: item for item in output.unified_results}
        self.assertIn("unified.important_feature_missing_values", unified_by_id)

        alert = unified_by_id["unified.important_feature_missing_values"]
        intersections = alert.evidence["rule_facts"]["column_intersections"]
        self.assertEqual(intersections[0]["matched_columns"], ["income"])
        self.assertEqual(
            alert.evidence["diagnostic_relation"]["relation_type"],
            "data_issue_probably_explains_model_symptom",
        )
        self.assertIn("model.quality.basic_metrics", alert.evidence["diagnostic_relation"]["model_check_ids"])

        patched = next(item for item in output.patched_results if item.check_id == "data.basic.missing_values")
        self.assertEqual(patched.severity, Severity.high)
        self.assertIn("важными для модели", patched.recommendation)

    def test_default_rules_ignore_important_feature_rule_without_intersection(self):
        output = apply_link_rules([
            result(
                "model.interpretability.permutation_importance",
                CheckStatus.OK,
                evidence={"top_features": [{"feature": "age", "importance": 0.42}]},
            ),
            result(
                "data.basic.missing_values",
                CheckStatus.WARN,
                severity=Severity.medium,
                evidence={"top_missing_cols": [{"name": "income", "missing_share": 0.3}]},
            ),
            result("model.quality.basic_metrics", CheckStatus.WARN, severity=Severity.medium),
        ])

        unified_ids = {item.check_id for item in output.unified_results}
        self.assertNotIn("unified.important_feature_missing_values", unified_ids)
        self.assertIn("unified.model_issue_explained_by_missing_values", unified_ids)

        patched = next(item for item in output.patched_results if item.check_id == "data.basic.missing_values")
        self.assertEqual(patched.severity, Severity.high)

    def test_default_rules_explain_model_symptom_by_imbalance(self):
        output = apply_link_rules([
            result("data.derived.target_imbalance", CheckStatus.WARN, severity=Severity.medium),
            result("model.robustness.calibration_check", CheckStatus.FAIL, severity=Severity.high),
        ])

        unified_by_id = {item.check_id: item for item in output.unified_results}
        self.assertIn("unified.imbalance_metric_misleading", unified_by_id)

        relation = unified_by_id["unified.imbalance_metric_misleading"].evidence["diagnostic_relation"]
        self.assertEqual(relation["likely_cause"], "Дисбаланс классов/target.")
        self.assertIn("model.robustness.calibration_check", relation["model_check_ids"])

    def test_apply_link_rules_adds_unified_result_and_patches_source(self):
        rule = LinkRule(
            rule_id="unified.rule.test",
            name="Тестовое правило",
            description="Проверяет применение actions.",
            rationale="Нужно убедиться, что действия применяются к результатам.",
            condition=cond_status_in("data.basic.missing_values", [CheckStatus.WARN]),
            actions=[
                action_add_unified_result(
                    check_id="unified.test_alert",
                    check_name="Тестовый unified alert",
                    status=CheckStatus.WARN,
                    severity=Severity.high,
                    message="Найден связанный риск.",
                    recommendation="Проверьте источник риска.",
                    reason="missing_values=WARN",
                ),
                action_bump_severity(
                    target_check_id="data.basic.missing_values",
                    reason="Подтверждено unified-правилом.",
                ),
                action_append_recommendation(
                    target_check_id="data.basic.missing_values",
                    text="Дополнительно проверьте стратегию обработки пропусков.",
                    reason="missing_values=WARN",
                ),
                RuleAction(
                    action_type=RuleActionType.TAG_RESULT,
                    target_check_id="data.basic.missing_values",
                    tags_to_add=("linked",),
                    reason="Для проверки тегов.",
                ),
            ],
            priority=1,
        )

        output = apply_link_rules(
            [result("data.basic.missing_values", CheckStatus.WARN)],
            rules=[rule],
        )

        self.assertEqual(len(output.executions), 1)
        self.assertTrue(output.executions[0].fired)
        self.assertEqual(len(output.unified_results), 1)
        self.assertEqual(output.unified_results[0].check_id, "unified.test_alert")

        patched = output.patched_results[0]
        self.assertEqual(patched.severity, Severity.medium)
        self.assertIn("Дополнительно", patched.recommendation)
        self.assertIn("linked", patched.tags)
        self.assertIn("linked_rule_actions", patched.evidence)

    def test_disabled_action_groups_are_respected(self):
        rule = LinkRule(
            rule_id="unified.rule.disabled_actions",
            name="Тест отключения actions",
            description="Проверяет конфиг link_rules.",
            rationale="Нужно убедиться, что отключенные действия не применяются.",
            condition=cond_status_in("data.basic.missing_values", [CheckStatus.WARN]),
            actions=[
                action_add_unified_result(
                    check_id="unified.disabled",
                    check_name="Отключенный alert",
                    status=CheckStatus.WARN,
                    severity=Severity.high,
                    message="Не должен появиться.",
                    recommendation="",
                    reason="test",
                ),
                action_bump_severity(
                    target_check_id="data.basic.missing_values",
                    reason="test",
                ),
            ],
        )

        output = apply_link_rules(
            [result("data.basic.missing_values", CheckStatus.WARN)],
            rules=[rule],
            config=LinkRuleConfig(emit_unified_results=False, enable_severity_bumps=False),
        )

        self.assertEqual(output.unified_results, [])
        self.assertEqual(output.patched_results[0].severity, Severity.low)


if __name__ == "__main__":
    unittest.main()
