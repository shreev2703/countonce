"""Every quantitative claim in docs/REPORT.md traces to a CSV path (task A2)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("audit_claims", ROOT / "scripts" / "audit_claims.py")
audit_claims = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit_claims)


def test_report_claims_trace_to_csv():
    assert audit_claims.audit() == []


def test_coverage_check_flags_uncited_number():
    assert audit_claims.check_coverage("v2 has MAE 12.3 apples.\n")
    assert not audit_claims.check_coverage("v2 has MAE 12.3 apples. <!-- results/bench.csv -->\n")
