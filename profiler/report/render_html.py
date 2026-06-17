from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any, Iterable, Optional

from profiler.core.types import CheckResult, CheckStatus, Severity
from profiler.report.run_report import RunReport


def _text(value: Any) -> str:
    return escape(str(value)) if value is not None else ""


def _status_class(status: CheckStatus) -> str:
    return {
        CheckStatus.OK: "status-ok",
        CheckStatus.WARN: "status-warn",
        CheckStatus.FAIL: "status-fail",
    }[status]


def _severity_label(severity: Severity) -> str:
    return {
        Severity.low: "низкая",
        Severity.medium: "средняя",
        Severity.high: "высокая",
    }[severity]


def _risk_rank(result: CheckResult) -> tuple[int, int, str]:
    status_rank = {
        CheckStatus.FAIL: 0,
        CheckStatus.WARN: 1,
        CheckStatus.OK: 2,
    }[result.status]
    severity_rank = {
        Severity.high: 0,
        Severity.medium: 1,
        Severity.low: 2,
    }[result.severity]
    return status_rank, severity_rank, result.check_id


def _group_name(check_id: str) -> str:
    if check_id.startswith("data."):
        return "Данные"
    if check_id.startswith("model."):
        return "Модель"
    if check_id.startswith("unified."):
        return "Связи data -> model"
    return "Прочее"


def _short_json(value: Any, *, indent: int = 2) -> str:
    return json.dumps(value, ensure_ascii=False, indent=indent, default=str)


def _flatten_metrics(metrics: dict[str, Any], *, prefix: str = "") -> list[tuple[str, Any]]:
    rows: list[tuple[str, Any]] = []
    for key, value in metrics.items():
        metric_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            rows.extend(_flatten_metrics(value, prefix=metric_key))
        elif isinstance(value, (int, float, str, bool)) or value is None:
            rows.append((metric_key, value))
    return rows


def _format_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value)


def _relation(result: CheckResult) -> Optional[dict[str, Any]]:
    raw = result.evidence.get("diagnostic_relation")
    return raw if isinstance(raw, dict) else None


def _matched_columns(result: CheckResult) -> list[str]:
    facts = result.evidence.get("rule_facts")
    if not isinstance(facts, dict):
        return []

    columns: set[str] = set()
    intersections = facts.get("column_intersections", [])
    if isinstance(intersections, list):
        for item in intersections:
            if not isinstance(item, dict):
                continue
            for column in item.get("matched_columns", []):
                if isinstance(column, str):
                    columns.add(column)
    return sorted(columns)


def _pill(text: str, class_name: str = "") -> str:
    return f'<span class="pill {class_name}">{_text(text)}</span>'


def _section_title(title: str, subtitle: str = "") -> str:
    subtitle_html = f'<p class="section-subtitle">{_text(subtitle)}</p>' if subtitle else ""
    return f'<div class="section-head"><h2>{_text(title)}</h2>{subtitle_html}</div>'


def _summary_cards(report: RunReport) -> str:
    summary = report.summary
    cards = [
        ("Всего проверок", summary.total_checks, "neutral"),
        ("OK", summary.ok_count, "ok"),
        ("WARN", summary.warn_count, "warn"),
        ("FAIL", summary.fail_count, "fail"),
        ("Высокая критичность", summary.severity_high_count, "high"),
    ]
    return "".join(
        f"""
        <article class="metric-card metric-{kind}">
          <div class="metric-label">{_text(label)}</div>
          <div class="metric-value">{_text(value)}</div>
        </article>
        """
        for label, value, kind in cards
    )


def _top_risks(report: RunReport) -> str:
    risks = sorted(
        (result for result in report.results if result.status != CheckStatus.OK),
        key=_risk_rank,
    )[:8]

    if not risks:
        return '<p class="empty">Критичных рисков не обнаружено.</p>'

    items = []
    for result in risks:
        items.append(
            f"""
            <li>
              {_pill(result.status.value, _status_class(result.status))}
              <span class="risk-title">{_text(result.check_name or result.check_id)}</span>
              <span class="risk-message">{_text(result.message)}</span>
            </li>
            """
        )
    return f'<ol class="risk-list">{"".join(items)}</ol>'


def _relation_card(result: CheckResult) -> str:
    relation = _relation(result) or {}
    columns = _matched_columns(result)
    data_checks = relation.get("data_check_ids", [])
    model_checks = relation.get("model_check_ids", [])
    steps = relation.get("validation_steps", [])

    columns_html = ""
    if columns:
        columns_html = (
            '<div class="columns-row"><span>Совпавшие признаки:</span>'
            + "".join(_pill(column, "column-pill") for column in columns)
            + "</div>"
        )

    checks_html = ""
    if data_checks or model_checks:
        checks_html = (
            '<div class="source-checks">'
            f'<div><b>Data checks:</b> {_text(", ".join(data_checks) if data_checks else "-")}</div>'
            f'<div><b>Model checks:</b> {_text(", ".join(model_checks) if model_checks else "-")}</div>'
            "</div>"
        )

    steps_html = ""
    if isinstance(steps, list) and steps:
        steps_html = "<ul>" + "".join(f"<li>{_text(step)}</li>" for step in steps) + "</ul>"

    return f"""
    <article class="relation-card">
      <div class="relation-top">
        <div>
          <h3>{_text(result.check_name or result.check_id)}</h3>
          <p>{_text(result.message)}</p>
        </div>
        <div class="relation-badges">
          {_pill(result.status.value, _status_class(result.status))}
          {_pill(f"уверенность: {relation.get('confidence', '-')}", "confidence")}
        </div>
      </div>
      <div class="relation-grid">
        <div>
          <span class="field-label">Симптом модели</span>
          <p>{_text(relation.get("model_symptom", ""))}</p>
        </div>
        <div>
          <span class="field-label">Вероятная причина</span>
          <p>{_text(relation.get("likely_cause", ""))}</p>
        </div>
      </div>
      <div class="why-block">
        <span class="field-label">Почему это важно</span>
        <p>{_text(relation.get("why", ""))}</p>
      </div>
      {columns_html}
      {checks_html}
      <div class="steps-block">
        <span class="field-label">Как проверить</span>
        {steps_html}
      </div>
      <p class="recommendation">{_text(result.recommendation)}</p>
    </article>
    """


def _relations_section(results: Iterable[CheckResult]) -> str:
    relation_results = [
        result
        for result in results
        if result.check_id.startswith("unified.") and _relation(result) is not None
    ]

    if not relation_results:
        return ""

    cards = "".join(_relation_card(result) for result in sorted(relation_results, key=_risk_rank))
    return f"""
    <section class="panel relations-panel">
      {_section_title(
        "Диагностические связи",
        "Связи отвечают на вопрос: какая data-проблема вероятно объясняет симптом модели.",
    )}
      <div class="relations-grid">{cards}</div>
    </section>
    """


def _metrics_table(result: CheckResult, *, max_metrics: int) -> str:
    rows = _flatten_metrics(result.metrics)[:max_metrics]
    if not rows:
        return ""

    body = "".join(
        f"<tr><td>{_text(key)}</td><td>{_text(_format_metric(value))}</td></tr>"
        for key, value in rows
    )
    return f"""
    <table class="mini-table">
      <thead><tr><th>Метрика</th><th>Значение</th></tr></thead>
      <tbody>{body}</tbody>
    </table>
    """


def _check_card(result: CheckResult, *, max_metrics: int) -> str:
    tags = "".join(_pill(tag, "tag-pill") for tag in result.tags[:5])
    metrics_html = _metrics_table(result, max_metrics=max_metrics)
    evidence_json = _short_json(result.evidence)

    details = ""
    if metrics_html or result.evidence:
        details = f"""
        <details>
          <summary>Метрики и evidence</summary>
          {metrics_html}
          <pre>{_text(evidence_json)}</pre>
        </details>
        """

    return f"""
    <article class="check-card">
      <div class="check-top">
        <div>
          <div class="check-id">{_text(result.check_id)}</div>
          <h3>{_text(result.check_name or result.check_id)}</h3>
        </div>
        <div class="check-badges">
          {_pill(result.status.value, _status_class(result.status))}
          {_pill(f"severity: {_severity_label(result.severity)}", f"severity-{result.severity.value}")}
        </div>
      </div>
      <p class="message">{_text(result.message)}</p>
      {f'<p class="recommendation">{_text(result.recommendation)}</p>' if result.recommendation else ""}
      <div class="tags">{tags}</div>
      {details}
    </article>
    """


def _checks_section(report: RunReport, *, include_ok: bool, max_metrics: int) -> str:
    visible = [
        result
        for result in report.results
        if include_ok or result.status != CheckStatus.OK
    ]
    visible = sorted(visible, key=lambda result: (_group_name(result.check_id), *_risk_rank(result)))

    if not visible:
        return f"""
        <section class="panel">
          {_section_title("Результаты checks")}
          <p class="empty">Все видимые проверки имеют статус OK.</p>
        </section>
        """

    sections = []
    for group in ("Связи data -> model", "Модель", "Данные", "Прочее"):
        group_results = [result for result in visible if _group_name(result.check_id) == group]
        if not group_results:
            continue
        cards = "".join(_check_card(result, max_metrics=max_metrics) for result in group_results)
        sections.append(f'<section class="check-group"><h3>{_text(group)}</h3>{cards}</section>')

    return f"""
    <section class="panel">
      {_section_title("Результаты checks", "По умолчанию показаны WARN/FAIL. OK можно включить параметром include_ok=True.")}
      <div class="check-groups">{"".join(sections)}</div>
    </section>
    """


def _metadata_section(report: RunReport) -> str:
    if not report.metadata:
        return ""
    return f"""
    <section class="panel metadata-panel">
      {_section_title("Метаданные")}
      <pre>{_text(_short_json(report.metadata))}</pre>
    </section>
    """


def _style() -> str:
    return """
    :root {
      --bg: #f5f7fb;
      --surface: #ffffff;
      --surface-soft: #f9fbfc;
      --text: #1f2933;
      --muted: #64748b;
      --line: #d7dee8;
      --ok: #12805c;
      --ok-bg: #dff7ec;
      --warn: #b26a00;
      --warn-bg: #fff0c2;
      --fail: #c73636;
      --fail-bg: #ffe0e0;
      --accent: #176b87;
      --accent-soft: #dff3f8;
      --ink: #0f172a;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, Segoe UI, Roboto, Arial, sans-serif;
      line-height: 1.45;
    }
    .shell {
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 20px 56px;
    }
    .hero {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 18px;
      align-items: end;
      padding: 28px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: linear-gradient(180deg, #ffffff, #f7fbfc);
      box-shadow: 0 14px 36px rgba(15, 23, 42, 0.08);
    }
    .eyebrow {
      color: var(--accent);
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0;
      text-transform: uppercase;
    }
    h1, h2, h3, p { margin-top: 0; }
    h1 {
      margin-bottom: 8px;
      color: var(--ink);
      font-size: 34px;
      line-height: 1.1;
      letter-spacing: 0;
    }
    .hero p { max-width: 760px; margin-bottom: 0; color: var(--muted); }
    .meta-box {
      min-width: 260px;
      padding: 16px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--surface);
    }
    .meta-box div { display: flex; justify-content: space-between; gap: 16px; margin: 6px 0; }
    .meta-box span:first-child { color: var(--muted); }

    .summary-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin: 18px 0;
    }
    .metric-card {
      min-height: 96px;
      padding: 18px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--surface);
    }
    .metric-label { color: var(--muted); font-size: 13px; }
    .metric-value { margin-top: 8px; color: var(--ink); font-size: 34px; font-weight: 800; }
    .metric-ok { border-top: 4px solid var(--ok); }
    .metric-warn { border-top: 4px solid var(--warn); }
    .metric-fail, .metric-high { border-top: 4px solid var(--fail); }
    .metric-neutral { border-top: 4px solid var(--accent); }

    .panel {
      margin-top: 18px;
      padding: 22px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--surface);
    }
    .section-head {
      display: flex;
      justify-content: space-between;
      gap: 20px;
      align-items: start;
      margin-bottom: 16px;
      border-bottom: 1px solid var(--line);
      padding-bottom: 12px;
    }
    .section-head h2 { margin-bottom: 0; font-size: 22px; letter-spacing: 0; }
    .section-subtitle { max-width: 620px; color: var(--muted); margin-bottom: 0; }

    .risk-list {
      margin: 0;
      padding-left: 22px;
    }
    .risk-list li {
      margin: 10px 0;
      padding: 10px 0;
      border-bottom: 1px solid var(--line);
    }
    .risk-list li:last-child { border-bottom: 0; }
    .risk-title { margin-left: 8px; font-weight: 700; }
    .risk-message { display: block; margin-top: 4px; color: var(--muted); }

    .relations-grid {
      display: grid;
      gap: 14px;
    }
    .relation-card, .check-card {
      padding: 18px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--surface-soft);
    }
    .relation-top, .check-top {
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: start;
    }
    .relation-top h3, .check-top h3 { margin-bottom: 6px; font-size: 18px; letter-spacing: 0; }
    .relation-top p, .message { color: var(--muted); margin-bottom: 10px; }
    .relation-badges, .check-badges {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: end;
      min-width: 180px;
    }
    .relation-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin: 12px 0;
    }
    .relation-grid > div, .why-block, .steps-block, .source-checks {
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #ffffff;
    }
    .field-label {
      display: block;
      margin-bottom: 6px;
      color: var(--accent);
      font-size: 12px;
      font-weight: 800;
      text-transform: uppercase;
    }
    .columns-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin: 12px 0;
      color: var(--muted);
    }
    .source-checks {
      display: grid;
      gap: 6px;
      margin: 12px 0;
      color: var(--muted);
      font-size: 13px;
    }
    .steps-block ul { margin: 8px 0 0; padding-left: 20px; }
    .recommendation {
      margin: 12px 0 0;
      padding: 12px;
      border-left: 4px solid var(--accent);
      border-radius: 8px;
      background: var(--accent-soft);
    }

    .pill {
      display: inline-flex;
      align-items: center;
      min-height: 26px;
      padding: 4px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 800;
      white-space: nowrap;
    }
    .status-ok { color: var(--ok); background: var(--ok-bg); }
    .status-warn { color: var(--warn); background: var(--warn-bg); }
    .status-fail { color: var(--fail); background: var(--fail-bg); }
    .confidence, .column-pill, .tag-pill { color: var(--accent); background: var(--accent-soft); }
    .severity-low { color: var(--ok); background: var(--ok-bg); }
    .severity-medium { color: var(--warn); background: var(--warn-bg); }
    .severity-high { color: var(--fail); background: var(--fail-bg); }

    .check-group { margin-top: 18px; }
    .check-group > h3 {
      margin-bottom: 10px;
      color: var(--ink);
      font-size: 18px;
      border-bottom: 1px solid var(--line);
      padding-bottom: 8px;
    }
    .check-card { margin-bottom: 12px; }
    .check-id {
      margin-bottom: 4px;
      color: var(--muted);
      font-family: Consolas, Menlo, monospace;
      font-size: 12px;
    }
    .tags { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 10px; }
    details {
      margin-top: 12px;
      border-top: 1px solid var(--line);
      padding-top: 10px;
    }
    summary { cursor: pointer; color: var(--accent); font-weight: 700; }
    pre {
      overflow: auto;
      max-height: 320px;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #111827;
      color: #e5e7eb;
      font-size: 12px;
    }
    .mini-table {
      width: 100%;
      margin: 10px 0;
      border-collapse: collapse;
      font-size: 13px;
    }
    .mini-table th, .mini-table td {
      padding: 8px;
      border-bottom: 1px solid var(--line);
      text-align: left;
    }
    .mini-table th { color: var(--muted); font-weight: 700; }
    .empty { color: var(--muted); margin-bottom: 0; }

    @media (max-width: 860px) {
      .hero, .relation-grid { grid-template-columns: 1fr; }
      .summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .relation-top, .check-top, .section-head { flex-direction: column; }
      .relation-badges, .check-badges { justify-content: start; min-width: 0; }
    }
    @media (max-width: 520px) {
      .shell { padding: 16px 12px 32px; }
      .hero, .panel { padding: 16px; }
      h1 { font-size: 28px; }
      .summary-grid { grid-template-columns: 1fr; }
    }
    """


def render_html(
    report: RunReport,
    *,
    include_ok: bool = False,
    max_metrics_per_check: int = 12,
) -> str:
    """
    Формирует HTML-отчет по RunReport.

    Принимает отчет и настройки детализации. Возвращает готовую HTML-строку.
    """
    top_risks = _top_risks(report)
    relations = _relations_section(report.results)
    checks = _checks_section(report, include_ok=include_ok, max_metrics=max_metrics_per_check)
    metadata = _metadata_section(report)

    return f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ML Profiler Report - {_text(report.suite_name)}</title>
  <style>{_style()}</style>
</head>
<body>
  <main class="shell">
    <header class="hero">
      <div>
        <div class="eyebrow">ML Profiler Toolkit</div>
        <h1>Отчет профилирования</h1>
        <p>
          Сводка качества данных, поведения модели и диагностических связей между
          data-проблемами и модельными симптомами.
        </p>
      </div>
      <aside class="meta-box">
        <div><span>Suite</span><b>{_text(report.suite_name)}</b></div>
        <div><span>Версия</span><b>{_text(report.suite_version)}</b></div>
        <div><span>Создан</span><b>{_text(report.created_at)}</b></div>
      </aside>
    </header>

    <section class="summary-grid">
      {_summary_cards(report)}
    </section>

    <section class="panel">
      {_section_title("Главные риски")}
      {top_risks}
    </section>

    {relations}
    {checks}
    {metadata}
  </main>
</body>
</html>
"""


def save_report_html(
    report: RunReport,
    path: str | Path,
    *,
    include_ok: bool = False,
    max_metrics_per_check: int = 12,
) -> Path:
    """
    Сохраняет RunReport в HTML-файл.

    Принимает отчет, путь и настройки детализации. Возвращает итоговый Path.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_html(
            report,
            include_ok=include_ok,
            max_metrics_per_check=max_metrics_per_check,
        ),
        encoding="utf-8",
    )
    return output_path
