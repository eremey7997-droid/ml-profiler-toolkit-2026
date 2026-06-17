from __future__ import annotations

from pathlib import Path

from profiler.report.run_report import RunReport


def save_report_json(report: RunReport, path: str | Path) -> Path:
    """
    Сохраняет RunReport в JSON-файл.

    Принимает отчет и путь. Возвращает итоговый Path к записанному файлу.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.to_json_text(), encoding="utf-8")
    return output_path


def load_report_json(path: str | Path) -> RunReport:
    """
    Загружает RunReport из JSON-файла.

    Принимает путь к отчету. Возвращает восстановленный RunReport.
    """
    input_path = Path(path)
    return RunReport.model_validate_json(input_path.read_text(encoding="utf-8"))
