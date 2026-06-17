# ML Profiler Toolkit

Python-библиотека для комплексного профилирования табличных данных и sklearn-совместимых ML-моделей.

Цель модуля: быстро получить структурированный отчет о качестве данных, качестве модели и возможных связях между дефектами данных и поведением модели.

## Состав

- `core`: `ProfilingContext`, `DataSplits`, `CheckResult`, статусы `OK/WARN/FAIL`, безопасный запуск checks.
- `checks.data`: атомарные проверки данных.
- `checks.model`: атомарные проверки моделей.
- `checks.unified`: правила, которые связывают результаты data/model checks.
- `suites`: готовые сценарии запуска.
- `report`: JSON/HTML-сохранение, консольный вывод и сравнение прогонов.

## Статусы

- `OK`: проверка пройдена, существенных проблем нет.
- `WARN`: проблема или ограничение есть, но весь прогон не ломается.
- `FAIL`: критичная проблема в данных/модели или ошибка выполнения проверки.

## Проверки

`data.basic`:
схема, пропуски, дубликаты строк, дубликаты ключей, типы, форматы строк, логические правила, числовая статистика, кардинальность категорий.

`data.derived`:
выбросы, корреляции, VIF, дисбаланс таргета, numeric/categorical drift, паттерны пропусков, leakage-эвристики.

`model.quality`:
основные метрики, train/test gap, сравнение с baseline, sanity-check предсказаний, threshold report.

`model.robustness`:
CV stability, bootstrap stability, noise sensitivity, subgroup metrics, calibration.

`model.interpretability`:
permutation importance, проверка важных признаков, error slices, residual analysis.

## Suites

- `DataSuiteBasic`: быстрый первичный контроль данных.
- `DataSuiteAdvanced`: базовые + производные проверки данных.
- `DataSuiteDrift`: сравнение распределений между train/test или версиями данных.
- `ModelSuiteBasic`: базовая оценка модели.
- `ModelSuiteExtended`: качество + устойчивость + интерпретируемость.
- `UnifiedSuiteQuick`: `DataSuiteBasic` + `ModelSuiteBasic` + link rules.
- `UnifiedSuiteDiagnostic`: `DataSuiteAdvanced` + `ModelSuiteExtended` + link rules.
- `UnifiedSuiteComparison`: drift-сценарий + опциональная модельная часть.

## Unified rules

Правила `link_rules` работают поверх готовых `CheckResult` и не пересчитывают тяжелые метрики.

Главная задача слоя: связать симптом модели с вероятной причиной в данных и объяснить, почему на data-проблему не стоит закрывать глаза.

В unified evidence добавляются:

- `diagnostic_relation`: симптом модели, вероятная причина, уверенность и шаги проверки;
- `rule_facts`: исходные статусы, метрики, теги и совпавшие колонки.

Сейчас поддерживаются связи:

- train/test gap -> возможные drift, leakage, дубликаты, переобучение или плохое разбиение;
- слабые метрики + слабое превосходство над baseline -> слабый сигнал, проблемы target или неподходящая модель;
- плохой sanity-check предсказаний -> вероятная ошибка пайплайна, схемы данных или обучения;
- нестабильность CV/bootstrap -> выбросы, дисбаланс, связанные пропуски, объем данных или нестабильный алгоритм;
- подозрительные top features + leakage-эвристики -> вероятная утечка target;
- пропуски + слабое качество/нестабильность -> пропуски как возможная причина модельного симптома;
- проблемы типов/форматов/кардинальности/zero variance в важных признаках -> возможная причина слабого качества, странных предсказаний или train/test gap;
- выбросы/корреляции/VIF/паттерны пропусков в важных признаках -> возможная причина нестабильности, чувствительности или плохих сегментов;
- numeric/categorical drift в важных признаках -> возможная причина деградации качества или обобщения;
- дубликаты + подозрительно хорошее качество -> риск утечки через пересечение train/test;
- дисбаланс target + проблемы метрик/порога/калибровки/устойчивости -> дисбаланс как вероятная причина модельного симптома.

## Быстрый запуск

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from profiler import DataSplits, ProfilingContext, UnifiedSuiteDiagnostic

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)

context = ProfilingContext(
    X=X,
    y=pd.Series(y),
    model=model,
    splits=DataSplits(
        X_train=X_train,
        y_train=pd.Series(y_train),
        X_test=X_test,
        y_test=pd.Series(y_test),
    ),
)

output = UnifiedSuiteDiagnostic().run(context)
report = output.to_run_report()
```

## JSON и консоль

```python
from profiler import render_console, save_report_html, save_report_json

print(render_console(report))
save_report_json(report, "reports/diagnostic.json")
save_report_html(report, "reports/diagnostic.html")
```

HTML-отчет показывает сводку, главные риски, checks по группам и отдельные diagnostic relations из unified слоя: симптом модели, вероятную data-причину, уверенность, совпавшие признаки и шаги проверки.

## Сравнение прогонов

```python
from profiler import compare_reports, load_report_json

before = load_report_json("reports/before.json")
after = load_report_json("reports/after.json")

comparison = compare_reports(before, after)
print(comparison.to_json_text())
```

## Прямой запуск одной проверки

```python
from profiler import ProfilingContext
from profiler.checks.data import MissingValuesCheck

result = MissingValuesCheck().run(ProfilingContext(X=X))
print(result.status, result.metrics)
```

## Демо-ноутбук

`examples/demo_data_model_unified.ipynb` содержит воспроизводимый сценарий: синтетический credit-scoring датасет с заложенными data-проблемами, обучение LogisticRegression, отдельные data/model проверки, unified diagnostic и drift comparison, а также сохранение JSON/HTML отчетов.

## Ограничения текущей версии

- CLI не является обязательной частью MVP.
- Unified rules являются диагностическими эвристиками, а не доказательством причинно-следственной связи.
#   m l - p r o f i l e r - t o o l k i t - 2 0 2 6  
 