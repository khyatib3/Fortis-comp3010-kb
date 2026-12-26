"""Regression tests for report-generation robustness.

Covers two real-model failures seen during Stage 1 validation:

1. The model returned a valid report JSON object whose ``diagram`` string
   contained a fenced Mermaid block. The old parser regex-grabbed the first
   ``` fence (the Mermaid one) and tried to parse only that, rejecting the
   whole report. The parser must look at the full JSON first and unwrap only
   an outer fence/braces.
2. Report text (evidence, sources, recommendations) containing characters
   like <, > and & crashed ReportLab's Paragraph XML parser and failed PDF
   rendering. HTML/XML-like report text must render as literal text.
"""
import json

import fitz
import pytest

from core.analysis import _parse_json_response
from core.reports.pdf_report import render_pdf
from core.reports.schema import Finding, SecurityReport


def _report_dict(**overrides):
    data = {
        "title": "Robustness Report",
        "client_context": "Client context.",
        "scope": "Review scope.",
        "executive_summary": "Summary of issues.",
        "findings": [
            {
                "title": "Finding title",
                "severity": "High",
                "description": "Finding description.",
                "evidence": "Evidence text.",
                "source_file": "config.txt",
                "framework": "NIST_CSF",
                "control_id": "PR.PS",
                "remediation": "Fix it.",
            }
        ],
        "overall_risk_rating": "High",
        "recommendations_summary": ["Recommendation one"],
        "diagram": None,
    }
    data.update(overrides)
    return data


MERMAID_FENCED = "```mermaid\nflowchart LR\n    A[\"Client\"] --> B[\"Server\"]\n```"
MERMAID_PLAIN = "flowchart LR\n    A[\"Client\"] --> B[\"Server\"]"


# ---- JSON response parsing -------------------------------------------------

def test_parser_keeps_report_when_diagram_is_fenced_mermaid():
    payload = _report_dict(diagram=MERMAID_FENCED)
    parsed = _parse_json_response(json.dumps(payload))

    assert parsed["title"] == "Robustness Report"
    assert parsed["findings"][0]["title"] == "Finding title"
    assert parsed["diagram"] == MERMAID_PLAIN


def test_parser_unwraps_outer_json_fence_with_fenced_diagram():
    text = "```json\n" + json.dumps(_report_dict(diagram=MERMAID_FENCED)) + "\n```"
    parsed = _parse_json_response(text)

    assert parsed["title"] == "Robustness Report"
    assert parsed["diagram"] == MERMAID_PLAIN


def test_parser_extracts_object_surrounded_by_prose():
    text = "Here is the report:\n" + json.dumps(_report_dict()) + "\nDone."
    parsed = _parse_json_response(text)

    assert parsed["title"] == "Robustness Report"


def test_parser_repairs_trailing_commas_and_literal_newlines():
    raw = '{\n  "title": "Line one\nLine two",\n  "findings": [],\n}'
    parsed = _parse_json_response(raw)

    assert parsed["title"] == "Line one\nLine two"
    assert parsed["findings"] == []


def test_parser_discards_invalid_diagram_but_keeps_report():
    payload = _report_dict(diagram="<script>alert(1)</script>")
    parsed = _parse_json_response(json.dumps(payload))

    assert parsed["diagram"] is None
    assert parsed["findings"]


@pytest.mark.parametrize("raw", ["", "   ", "not json at all", "[]"])
def test_parser_rejects_empty_or_non_object_output(raw):
    with pytest.raises(ValueError):
        _parse_json_response(raw)


# ---- PDF escaping ----------------------------------------------------------

HOSTILE_REPORT = SecurityReport(
    title="Audit <script>alert('title')</script> & Co",
    client_context="Context with <b>unclosed tag & A&B",
    scope="Scope: x < y && y > z; <img src=x onerror=alert(1)>",
    executive_summary="Summary uses a < b and c > d plus </para> text.",
    findings=[
        Finding(
            title="SQL injection <img src=x onerror=alert(1)>",
            severity="Critical",
            description="Description with <script>alert(1)</script> & markup.",
            evidence="Evidence includes <img src=x onerror=alert(1)> and A&B.",
            source_file="src/<script>/app&co.py",
            framework="OWASP_TOP10",
            control_id="A03:2021 <x> & y",
            remediation="Fix x < y, escape &, reject <iframe>.",
        )
    ],
    overall_risk_rating="High",
    recommendations_summary=[
        "Fix <script> issues & escape <b>markup</b>",
        "Review A&B <-> C>D",
    ],
    diagram='flowchart LR\n    A["R&D <team>"] --> B["x < y"]',
)


def test_pdf_renders_hostile_text_as_literal_characters(tmp_path):
    out = tmp_path / "hostile.pdf"
    result = render_pdf(HOSTILE_REPORT, str(out))

    assert result == str(out)
    assert out.is_file()
    assert out.read_bytes()[:4] == b"%PDF"

    with fitz.open(str(out)) as doc:
        text = "\n".join(page.get_text() for page in doc)

    assert "<img src=x onerror=alert(1)>" in text
    assert "A&B" in text
    assert "<script>alert(1)</script>" in text
    assert "R&D <team>" in text
