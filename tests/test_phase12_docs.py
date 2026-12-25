"""Phase 12 documentation test: verifies REPORT.md and DEMO_SCRIPT.md completeness and factual guardrails."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_phase12_report_and_demo_script() -> None:
    """Verify report & demo script exist, include mandatory sections, real citations, and guardrails."""
    report_path = PROJECT_ROOT / "REPORT.md"
    demo_path = PROJECT_ROOT / "DEMO_SCRIPT.md"

    assert report_path.is_file(), "Missing REPORT.md"
    assert demo_path.is_file(), "Missing DEMO_SCRIPT.md"

    report_text = report_path.read_text(encoding="utf-8")
    demo_text = demo_path.read_text(encoding="utf-8")

    required_sections = [
        "Abstract",
        "Problem Statement",
        "Objectives",
        "Literature Survey",
        "Methodology",
        "Observed Results",
        "Limitations",
        "Future Scope",
    ]
    for sec in required_sections:
        assert sec in report_text, f"REPORT.md missing section: {sec}"

    # Verify verified citations & key observed numbers are present
    for marker in [
        "10.1038/s41598-024-70638-6",
        "10.1145/342009.335372",
        "10.1016/0377-0427(87)90125-7",
        "0.3928",
        "119",
        "589",
        "72.3",
        "33.0",
        "als_executed = false",
        "no causation",
    ]:
        assert marker.lower() in report_text.lower(), f"REPORT.md missing verified marker: {marker}"

    for page_marker in ["Page 1", "Page 5", "Page 7", "Page 11", "Page 13", "Page 14"]:
        assert page_marker in demo_text, f"DEMO_SCRIPT.md missing {page_marker}"

    print("Phase 12 REPORT.md and DEMO_SCRIPT.md verification PASSED")


if __name__ == "__main__":
    test_phase12_report_and_demo_script()
    print("PHASE 12 TESTS PASSED")
