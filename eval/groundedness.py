"""
Groundedness evaluation for Copilot answers.

The README used to quote one number (0.33) from one question. One question is an
anecdote, so this runs every role in the labelled set against a fixed list of
questions, covering each answer path the Copilot has.

It reports two things, because the first alone is easy to game:

* groundedness        supported sentences / sentences that make a claim
* corruption caught   take each grounded answer, change a figure or swap in another
                      candidate's name, and check that the scorer now objects. A scorer
                      that approves everything would score 1.0 on the first metric and
                      0.0 on this one.

Run:
    python eval/groundedness.py
    python eval/groundedness.py --assert    # CI gate
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.harness import LABELS_PATH, _build_container  # noqa: E402

QUESTIONS = {
    "ranking": [
        "Who is the strongest candidate?",
        "Which candidate matches the most job requirements?",
        "Who fits the role best?",
    ],
    "comparison": ["Why is {first} ranked above {second}?", "Compare {second} and {third}"],
    "gap": ["What gaps does {first} have?", "What is {last} missing requirements on?"],
    "topic": ["Who shows Python evidence?", "Who has Docker experience?"],
}
FLOORS = {"groundedness": 0.90, "corruption_caught": 0.90}
_NUMBER = re.compile(r"\b\d\.\d{2}\b")


def corruptions(answer: str, names: list[str]) -> list[tuple[str, str]]:
    """One wrong-figure variant and one wrong-person variant, where the answer allows it."""
    out: list[tuple[str, str]] = []
    match = _NUMBER.search(answer)
    if match:
        wrong = f"{(float(match.group()) + 0.37) % 1:.2f}"
        out.append(("figure", answer[: match.start()] + wrong + answer[match.end() :]))
    present = [n for n in names if n in answer]
    absent = [n for n in names if n not in answer]
    if present and absent:
        out.append(("name", answer.replace(present[0], absent[-1])))
    return out


def run() -> dict:
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    rows: list[dict] = []
    caught: dict[str, list[bool]] = {"figure": [], "name": []}

    with tempfile.TemporaryDirectory() as tmpdir:
        services = _build_container("hybrid", False, tmpdir)
        for candidate in labels["candidates"]:
            services.candidates.ingest_candidate_resume(
                candidate["name"], candidate["filename"], candidate["text"]
            )
        for role in labels["roles"]:
            record = services.roles.create_role_from_text(role["title"], role["description"])
            ranked = sorted(
                services.ranking.evaluate_role(role_id=record.id, candidate_ids=[]).candidates,
                key=lambda c: (c.overall_score, c.matched_requirements),
                reverse=True,
            )
            names = [c.candidate_name for c in ranked]
            slots = {"first": names[0], "second": names[1], "third": names[2], "last": names[-1]}
            for kind, templates in QUESTIONS.items():
                for template in templates:
                    question = template.format(**slots)
                    response = services.copilot.answer(question=question, role_id=record.id)
                    report = response.faithfulness
                    rows.append(
                        {
                            "role": role["title"],
                            "kind": kind,
                            "question": question,
                            "groundedness": report.faithfulness,
                            "supported": report.sentences_supported,
                            "claims": report.sentences_total,
                            "unsupported": report.unsupported,
                        }
                    )
                    if report.faithfulness < 1.0 or not report.sentences_total:
                        continue
                    for label, wrong in corruptions(response.answer, names):
                        rescored = services.faithfulness.score(answer=wrong, citations=response.citations)
                        caught[label].append(rescored.faithfulness < 1.0)

    all_caught = caught["figure"] + caught["name"]
    return {
        "questions": len(rows),
        "groundedness": round(mean(r["groundedness"] for r in rows), 3),
        "by_kind": {
            kind: round(mean(r["groundedness"] for r in rows if r["kind"] == kind), 3) for kind in QUESTIONS
        },
        "corruptions_tried": len(all_caught),
        "corruption_caught": round(mean(all_caught), 3) if all_caught else None,
        "caught_by_type": {k: f"{sum(v)}/{len(v)}" for k, v in caught.items()},
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assert", dest="gate", action="store_true")
    args = parser.parse_args()
    result = run()
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    for row in [r for r in result["rows"] if r["unsupported"]][:4]:
        print(f"  {row['groundedness']:.2f}  {row['question']}\n        {row['unsupported'][0][:150]}")
    if not args.gate:
        (ROOT / "docs" / "groundedness_results.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return 0
    failed = [k for k, floor in FLOORS.items() if (result[k] or 0.0) < floor]
    print("PASS" if not failed else f"FAIL: below floor on {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
