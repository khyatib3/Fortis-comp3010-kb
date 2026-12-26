"""Normalisation of model-supplied framework/severity values in reports.

New test was made to be run during setup.
The local model sometimes puts a control ID inside the framework string
(e.g. "NIST_800-53 AC-3") or varies casing/formatting. These tests pin the
translation layer so a single odd value cannot reject the whole report.
"""
from core.reports.schema import Finding, SecurityReport, normalize_framework


def _finding(**overrides):
    data = {
        "title": "Test finding",
        "severity": "High",
        "description": "A test issue.",
        "evidence": "evidence text",
        "source_file": "sample.txt",
        "framework": "NIST_CSF",
        "control_id": "PR.PS",
        "remediation": "Fix it.",
    }
    data.update(overrides)
    return data


def _report(**overrides):
    data = {
        "title": "Test report",
        "client_context": "Context",
        "scope": "Scope",
        "executive_summary": "Summary",
        "findings": [_finding()],
        "overall_risk_rating": "High",
        "recommendations_summary": ["Recommendation"],
        "diagram": None,
    }
    data.update(overrides)
    return data

# test valid framework name remains unmodified
def test_canonical_framework_unchanged():
    assert normalize_framework("NIST_CSF", "PR.PS") == ("NIST_CSF", "PR.PS")

# test that frameworks with control IDs appended are split
def test_framework_with_embedded_control_id_is_split():
    assert normalize_framework("NIST_800-53 AC-3", None) == ("NIST_800-53", "AC-3")
    assert normalize_framework("MITRE_ATTACK TA0001", None) == ("MITRE_ATTACK", "TA0001")
    assert normalize_framework("ISO_27001 A.8.8", None) == ("ISO_27001", "A.8.8")
    assert normalize_framework("CWE_TOP25 CWE-79", None) == ("CWE_TOP25", "CWE-79")

# test the control ID is preserved
def test_existing_control_id_wins_over_embedded_remainder():
    assert normalize_framework("NIST_800-53 AC-3", "AC-3 (explicit)") == (
        "NIST_800-53",
        "AC-3 (explicit)",
    )

# test human variations and other suffixes still get normalised
def test_human_variants_and_version_suffixes_are_mapped():
    cases = {
        "nist csf": ("NIST_CSF", None),
        "NIST CSF 2.0": ("NIST_CSF", None),
        "OWASP Top 10": ("OWASP_TOP10", None),
        "CIS Controls v8.1": ("CIS_CONTROLS", None),
        "CIS Benchmarks": ("CIS_BENCHMARKS", None),
        "MITRE ATT&CK": ("MITRE_ATTACK", None),
        "NIST SP 800-53 Rev. 5": ("NIST_800-53", None),
        "ISO/IEC 27001:2022": ("ISO_27001", None),
        "PCI DSS v4.0": ("PCI_DSS", None),
        "SOC 2 Type II": ("SOC_2", None),
        "HIPAA Security Rule": ("HIPAA", None),
        "CWE Top 25": ("CWE_TOP25", None),
    }
    for raw, expected in cases.items():
        assert normalize_framework(raw, None) == expected, raw

# test that unknown frameworks do not fail the rerport generation
def test_unknown_framework_degrades_to_none_instead_of_failing():
    assert normalize_framework("Made_Up_Framework", None) == (None, None)
    assert normalize_framework("", None) == (None, None)
    assert normalize_framework(None, "PR.PS") == (None, "PR.PS")

# test model validation
def test_finding_model_validator_splits_framework_and_control():
    finding = Finding.model_validate(_finding(framework="NIST_800-53 AC-3", control_id=None))
    assert finding.framework == "NIST_800-53"
    assert finding.control_id == "AC-3"


def test_report_model_validate_accepts_messy_model_output():
    findings = [
        _finding(framework="NIST_800-53 AC-3", control_id=None),
        _finding(framework="OWASP Top 10", control_id=None),
        _finding(framework="Unknown Framework", control_id=None),
        _finding(severity="high"),
    ]
    report = SecurityReport.model_validate(
        _report(findings=findings, overall_risk_rating="medium")
    )
    assert report.findings[0].framework == "NIST_800-53"
    assert report.findings[0].control_id == "AC-3"
    assert report.findings[1].framework == "OWASP_TOP10"
    assert report.findings[2].framework is None
    assert report.findings[3].severity == "High"
    assert report.overall_risk_rating == "Medium"
