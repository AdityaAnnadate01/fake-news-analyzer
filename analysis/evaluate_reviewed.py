"""Compare the model's labels with YOUR labels on reviewed articles.

    python -m analysis.evaluate_reviewed

Reads the articles you labelled in the review page and writes
reports/reviewed_evaluation.md.
"""
import argparse
from pathlib import Path

from app.config import REPORTS_DIR

LABELS = ("fake", "real", "uncertain")


def summarize(pairs: list[tuple[str, str]]) -> dict:
    """`pairs` is a list of (model_label, human_label)."""
    human_counts: dict[str, int] = {}
    confusion: dict[str, dict[str, int]] = {}
    for model, human in pairs:
        human_counts[human] = human_counts.get(human, 0) + 1
        row = confusion.setdefault(human, {label: 0 for label in LABELS})
        row[model] = row.get(model, 0) + 1

    n = len(pairs)
    decided = [(m, h) for m, h in pairs if m != "uncertain"]
    correct = sum(1 for m, h in decided if m == h)

    def rate(count, total):
        return round(count / total, 4) if total else None

    return {
        "reviewed": n,
        "human_counts": human_counts,
        "confusion": confusion,
        "uncertain_rate": rate(sum(1 for m, _ in pairs if m == "uncertain"), n),
        "accuracy_when_decided": rate(correct, len(decided)),
        # human says real, model says fake
        "false_alarm_rate": rate(
            confusion.get("real", {}).get("fake", 0), human_counts.get("real", 0)
        ),
        # human says fake, model says real
        "miss_rate": rate(
            confusion.get("fake", {}).get("real", 0), human_counts.get("fake", 0)
        ),
    }


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def format_report(summary: dict) -> str:
    n = summary["reviewed"]
    lines = ["# Evaluation on human-reviewed articles", ""]
    if n == 0:
        return "\n".join(lines + ["No reviewed articles yet. Label some in the review page first.", ""])

    lines += [
        f"Articles reviewed: **{n}**",
        "",
        "| You said | Model: fake | Model: real | Model: uncertain |",
        "|---|---|---|---|",
    ]
    for human in ("real", "fake"):
        if human in summary["confusion"]:
            row = summary["confusion"][human]
            lines.append(f"| {human} | {row['fake']} | {row['real']} | {row['uncertain']} |")
    lines += [
        "",
        f"- Model called it uncertain: {_fmt(summary['uncertain_rate'])}",
        f"- Accuracy on articles the model committed to: {_fmt(summary['accuracy_when_decided'])}",
        f"- False-alarm rate (you said real, model said fake): {_fmt(summary['false_alarm_rate'])}",
        f"- Miss rate (you said fake, model said real): {_fmt(summary['miss_rate'])}",
        "",
    ]
    if len(summary["human_counts"]) == 1:
        only = next(iter(summary["human_counts"]))
        lines.append(
            f"> Only '{only}' labels so far, so this cannot measure how well the model handles the other class."
        )
    if n < 30:
        lines.append("> Fewer than 30 reviewed articles: treat these numbers as anecdotal.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "reviewed_evaluation.md")
    args = parser.parse_args()

    from sqlalchemy import select  # imported here so tests of summarize() need no database

    from app.db import SessionLocal
    from app.models import Article

    with SessionLocal() as session:
        rows = session.execute(
            select(Article.model_label, Article.human_label).where(Article.human_label.is_not(None))
        ).all()
    report = format_report(summarize([(m, h) for m, h in rows]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
