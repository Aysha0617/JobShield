"""Evaluate JobShield predictions across one or more labeled CSV datasets."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predict import predict_offer

DEFAULT_DATASETS: tuple[str, ...] = (
    "tests/unseen_messages.csv",
    "tests/holdout_messages.csv",
    "tests/fresh_messages.csv",
)


def _is_caught_as_scam(risk_score: int, risk_level: str) -> bool:
    """Count Borderline and High Risk as caught."""
    return risk_level in {"Borderline", "High Risk"}


def _compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "count": 0,
            "accuracy": 0.0,
            "precision_fake": 0.0,
            "recall_fake": 0.0,
            "f1_fake": 0.0,
            "confusion_matrix": [[0, 0], [0, 0]],
        }
    y_true = [r["label"] for r in records]
    y_pred = [1 if _is_caught_as_scam(r["risk_score"], r["risk_level"]) else 0 for r in records]
    return {
        "count": len(records),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_fake": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_fake": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_fake": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def _explain_error(rec: dict[str, Any]) -> str:
    if rec["label"] == 1:
        if not rec["red_flags"]:
            return (
                f"Missed scam (FN): ML prob={rec['ml_probability']:.4f}, Risk={rec['risk_score']}; "
                "no red flags matched this wording."
            )
        return (
            f"Missed scam (FN): Risk={rec['risk_score']} (< 35) because low ML prob "
            f"({rec['ml_probability']:.4f}) outweighed red flags ({rec['red_flags']})."
        )
    return (
        f"False alarm (FP): Risk={rec['risk_score']} (>= 35); ML prob={rec['ml_probability']:.4f}, "
        f"triggered flags={rec['red_flags']}."
    )


def evaluate_files(
    csv_paths: list[Path],
    *,
    report_path: Path = ROOT_DIR / "docs" / "evaluation_report.md",
    results_csv_path: Path = ROOT_DIR / "docs" / "evaluation_results.csv",
) -> list[dict[str, Any]]:
    """Run predict_offer on every row in `csv_paths` and write markdown + CSV reports."""
    all_records: list[dict[str, Any]] = []
    per_file_records: dict[str, list[dict[str, Any]]] = {}

    for csv_path in csv_paths:
        if not csv_path.exists():
            raise FileNotFoundError(f"Evaluation CSV not found: {csv_path}")
        file_rows: list[dict[str, Any]] = []
        with csv_path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                text = row["text"]
                res = predict_offer(description=text)
                label = int(row["label"])
                seen = int(row.get("seen", 0))
                pred_fake = 1 if _is_caught_as_scam(res.risk_score, res.risk_level) else 0
                correct = pred_fake == label
                flags_str = "; ".join(
                    f"{msg} ({w:+d})" for msg, w in res.red_flag_details
                ) or "None"
                rec = {
                    "source_file": csv_path.as_posix(),
                    "id": row["id"],
                    "label": label,
                    "seen": seen,
                    "risk_score": res.risk_score,
                    "ml_probability": round(res.fake_probability, 4),
                    "risk_level": res.risk_level,
                    "red_flags": flags_str,
                    "correct": "yes" if correct else "no",
                    "text": text,
                }
                file_rows.append(rec)
                all_records.append(rec)
        per_file_records[csv_path.name] = file_rows

    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with results_csv_path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "source_file",
            "id",
            "label",
            "seen",
            "risk_score",
            "ml_probability",
            "risk_level",
            "red_flags",
            "correct",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in all_records:
            writer.writerow({k: rec[k] for k in fieldnames})

    lines: list[str] = [
        "# JobShield Evaluation Report",
        "",
        "Rule for evaluation: a scam (`label=1`) counts as caught when Risk Level is **Borderline** or **High Risk**, and a genuine offer (`label=0`) counts as correct when Risk Level is **Low Risk**.",
        "",
        "## Summary Metrics",
        "",
        "| Dataset | Subset | Rows | Accuracy | Fake Precision | Fake Recall | Fake F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def append_summary_rows(label_name: str, recs: list[dict[str, Any]]) -> None:
        m_all = _compute_metrics(recs)
        lines.append(
            f"| `{label_name}` | All rows | {m_all['count']} | {m_all['accuracy']:.4f} | "
            f"{m_all['precision_fake']:.4f} | {m_all['recall_fake']:.4f} | {m_all['f1_fake']:.4f} | `{m_all['confusion_matrix']}` |"
        )
        seen0 = [r for r in recs if r["seen"] == 0]
        if seen0:
            m_s0 = _compute_metrics(seen0)
            lines.append(
                f"| `{label_name}` | `seen=0` only | {m_s0['count']} | {m_s0['accuracy']:.4f} | "
                f"{m_s0['precision_fake']:.4f} | {m_s0['recall_fake']:.4f} | {m_s0['f1_fake']:.4f} | `{m_s0['confusion_matrix']}` |"
            )

    for fname, frecs in per_file_records.items():
        append_summary_rows(fname, frecs)
    if len(per_file_records) > 1:
        append_summary_rows("Combined (All Files)", all_records)

    wrong = [r for r in all_records if r["correct"] == "no"]
    lines.extend(["", f"## Still Wrong ({len(wrong)} messages)", ""])
    if not wrong:
        lines.append("All evaluated messages were classified correctly!")
    else:
        for rec in wrong:
            lines.append(f"- **`{rec['source_file']}` :: `{rec['id']}`** (`label={rec['label']}, seen={rec['seen']}`): {_explain_error(rec)}")

    lines.extend(
        [
            "",
            "## Full Per-Message Table",
            "",
            "| File | ID | Label | Seen | Risk Score | ML Prob | Risk Level | Red Flags | Correct |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for rec in all_records:
        safe_flags = rec["red_flags"].replace("|", "/")
        lines.append(
            f"| `{Path(rec['source_file']).name}` | `{rec['id']}` | {rec['label']} | {rec['seen']} | "
            f"{rec['risk_score']} | {rec['ml_probability']:.4f} | {rec['risk_level']} | {safe_flags} | {rec['correct']} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate JobShield on labeled CSV files.")
    parser.add_argument(
        "csv_paths",
        nargs="*",
        default=list(DEFAULT_DATASETS),
        help="Paths to CSV files with columns id,label,seen,text",
    )
    parser.add_argument(
        "--report",
        default="docs/evaluation_report.md",
        help="Output markdown report path",
    )
    parser.add_argument(
        "--out-csv",
        default="docs/evaluation_results.csv",
        help="Output CSV results path",
    )
    args = parser.parse_args()

    paths = [Path(p) for p in args.csv_paths]
    records = evaluate_files(
        paths,
        report_path=Path(args.report),
        results_csv_path=Path(args.out_csv),
    )

    by_file: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_file.setdefault(Path(rec["source_file"]).name, []).append(rec)

    for fname, frecs in by_file.items():
        m_all = _compute_metrics(frecs)
        m_s0 = _compute_metrics([r for r in frecs if r["seen"] == 0])
        print(
            f"{fname:22s} | ALL (n={m_all['count']:2d}): Acc={m_all['accuracy']:.4f} P={m_all['precision_fake']:.4f} "
            f"R={m_all['recall_fake']:.4f} F1={m_all['f1_fake']:.4f} CM={m_all['confusion_matrix']} | "
            f"SEEN=0 (n={m_s0['count']:2d}): Acc={m_s0['accuracy']:.4f} P={m_s0['precision_fake']:.4f} "
            f"R={m_s0['recall_fake']:.4f} F1={m_s0['f1_fake']:.4f} CM={m_s0['confusion_matrix']}"
        )
    print(f"Saved markdown report to {args.report} and CSV results to {args.out_csv}")


if __name__ == "__main__":
    main()
