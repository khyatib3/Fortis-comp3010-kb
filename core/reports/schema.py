import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

SeverityLevel = Literal["Critical", "High", "Medium", "Low", "Informational"]

# thsi is the set of 12 valid frameowrk names
FRAMEWORK_NAMES = (
    "NIST_CSF",
    "OWASP_TOP10",
    "CIS_CONTROLS",
    "MITRE_ATTACK",
    "CIS_BENCHMARKS",
    "ISO_27001",
    "PCI_DSS",
    "SOC_2",
    "GDPR",
    "HIPAA",
    "NIST_800-53",
    "CWE_TOP25",
)
FrameworkName = Literal[
    "NIST_CSF",
    "OWASP_TOP10",
    "CIS_CONTROLS",
    "MITRE_ATTACK",
    "CIS_BENCHMARKS",
    "ISO_27001",
    "PCI_DSS",
    "SOC_2",
    "GDPR",
    "HIPAA",
    "NIST_800-53",
    "CWE_TOP25",
]

# Ordered most-specific first so e.g. "CIS Benchmarks" is not consumed by the
# more general "CIS Controls" pattern. Each pattern matches a framework name at
# the start of the string, tolerates separators/case/version suffixes, and
# leaves any trailing control reference (e.g. "AC-3", "TA0001") for control_id.
_FRAMEWORK_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "NIST_800-53",
        re.compile(
            r"NIST[\s_\-/]*(?:SP[\s_\-/]*)?800[\s_\-/]*53"
            r"(?:[\s_\-/]*REV(?:ISION)?\.?[\s_\-/]*\d+)?",
            re.IGNORECASE,
        ),
    ),
    (
        "CIS_BENCHMARKS",
        re.compile(r"CIS[\s_\-/]*BENCHMARKS?(?:[\s_\-/]*V?\d+(?:\.\d+)*)?", re.IGNORECASE),
    ),
    (
        "CIS_CONTROLS",
        re.compile(r"CIS[\s_\-/]*(?:CONTROLS?)?(?:[\s_\-/]*V?\d+(?:\.\d+)*)?", re.IGNORECASE),
    ),
    (
        "MITRE_ATTACK",
        re.compile(r"(?:MITRE[\s_\-/]*(?:ATT\s*&?\s*CK|ATTACK)|ATT\s*&?\s*CK)", re.IGNORECASE),
    ),
    ("OWASP_TOP10", re.compile(r"OWASP(?:[\s_\-/]*TOP[\s_\-/]*10)?", re.IGNORECASE)),
    ("ISO_27001", re.compile(r"ISO(?:[\s_\-/]*IEC)?[\s_\-/]*27001(?::\d{4})?", re.IGNORECASE)),
    (
        "NIST_CSF",
        re.compile(
            r"NIST[\s_\-/]*(?:CSF|CYBERSECURITY[\s_\-/]*FRAMEWORK)"
            r"(?:[\s_\-/]*V?\d+(?:\.\d+)*)?",
            re.IGNORECASE,
        ),
    ),
    ("PCI_DSS", re.compile(r"PCI[\s_\-/]*DSS(?:[\s_\-/]*V?\d+(?:\.\d+)*)?", re.IGNORECASE)),
    ("SOC_2", re.compile(r"SOC[\s_\-/]*2(?:[\s_\-/]*TYPE[\s_\-/]*(?:[12]|I{1,2}))?", re.IGNORECASE)),
    ("CWE_TOP25", re.compile(r"CWE(?:[\s_\-/]*TOP[\s_\-/]*25)?", re.IGNORECASE)),
    ("GDPR", re.compile(r"GDPR", re.IGNORECASE)),
    ("HIPAA", re.compile(r"HIPAA(?:[\s_\-/]*SECURITY[\s_\-/]*RULE)?", re.IGNORECASE)),
)

_VERSION_ONLY_RE = re.compile(r"^v?\d+(?:\.\d+)*$", re.IGNORECASE)
_CONTROL_PREFIX_RE = re.compile(r"^(?:control(?:\s*id)?|id)\s*[:#\-]?\s*", re.IGNORECASE)

_SEVERITY_ALIASES = {
    "critical": "Critical",
    "high": "High",
    "medium": "Medium",
    "moderate": "Medium",
    "low": "Low",
    "informational": "Informational",
    "information": "Informational",
    "info": "Informational",
}


# framework needs normalising because the ai model was sometimes
# returning frameworks witht he control ID appended
# report schema was treating the unexpected string as an error
# so report generation was failing.
# this is in place in case the new rule in PROMPT is not followed by ai model
def normalize_framework(raw: Any, control_id: Any = None) -> Tuple[Optional[str], Optional[str]]:
    """Best-effort normalisation of a model-supplied framework value.

    Accepts canonical names (``NIST_CSF``), human variants (``NIST CSF 2.0``,
    ``OWASP Top 10``, ``MITRE ATT&CK``) and combined framework/control strings
    such as ``"NIST_800-53 AC-3"``. The latter is split so the schema receives
    a valid framework enum plus a separate control_id. Unknown values degrade
    to framework=None rather than rejecting the whole report.
    """
    if isinstance(control_id, str):
        clean_control = control_id.strip() or None
    elif control_id is None:
        clean_control = None
    else:
        clean_control = str(control_id).strip() or None

    if raw is None:
        return None, clean_control

    text = str(raw).strip()
    if not text:
        return None, clean_control

    for canonical, pattern in _FRAMEWORK_PATTERNS:
        match = pattern.match(text)
        if not match:
            continue
        remainder = text[match.end():].strip(" \t\r\n:;,._-/|()[]{}")
        remainder = _CONTROL_PREFIX_RE.sub("", remainder).strip(" \t\r\n:;,._-/|()[]{}")
        if remainder and _VERSION_ONLY_RE.match(remainder):
            remainder = ""
        if not clean_control and remainder:
            clean_control = remainder
        return canonical, clean_control

    return None, clean_control


def normalize_severity(value: Any) -> Any:
    """Normalise obvious severity variants while leaving unknown values for
    Pydantic to reject."""
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _SEVERITY_ALIASES:
            return _SEVERITY_ALIASES[key]
    return value


class Finding(BaseModel):
    title: str
    severity: SeverityLevel
    description: str
    evidence: str = Field(description="Quoted or paraphrased evidence from the source document")
    source_file: Optional[str] = None
    framework: Optional[FrameworkName] = None
    control_id: Optional[str] = None
    remediation: str

    # this validator runs the normalisation before Pydantic's validation of framework
    @model_validator(mode="before")
    @classmethod
    def _normalise_framework(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            framework, control_id = normalize_framework(
                data.get("framework"), data.get("control_id")
            )
            data["framework"] = framework
            data["control_id"] = control_id
        return data

    @field_validator("severity", mode="before")
    @classmethod

    # severity levels also need normalising
    def _normalise_severity(cls, value: Any) -> Any:
        return normalize_severity(value)


class SecurityReport(BaseModel):
    title: str
    client_context: str = Field(description="One-paragraph summary of what was reviewed")
    scope: str
    executive_summary: str
    findings: List[Finding]
    overall_risk_rating: SeverityLevel
    recommendations_summary: List[str]
    diagram: Optional[str] = Field(default=None, description="Optional mermaid flowchart source describing the client architecture or data flow")

    @field_validator("overall_risk_rating", mode="before")
    @classmethod
    def _normalise_risk_rating(cls, value: Any) -> Any:
        return normalize_severity(value)


SEVERITY_ORDER = ["Critical", "High", "Medium", "Low", "Informational"]


def severity_counts(report: SecurityReport) -> Dict[str, int]:
    counts = {sev: 0 for sev in SEVERITY_ORDER}
    for finding in report.findings:
        if finding.severity in counts:
            counts[finding.severity] += 1
    return counts


def framework_counts(report: SecurityReport) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for finding in report.findings:
        if finding.framework:
            counts[finding.framework] = counts.get(finding.framework, 0) + 1
    return counts
