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


def test_web_sparsecount_check_flags_a_stale_copy(tmp_path):
    src, web = tmp_path / "src", tmp_path / "web"
    src.mkdir()
    web.mkdir()
    for name in audit_claims.SPARSECOUNT_FILES:
        (src / name).write_text("method,mape\nv4,140.1\n")
        (web / name).write_text("method,mape\nv4,140.1\n")
    assert audit_claims.check_web_sparsecount(src, web) == []
    (web / "synth_only_pooled.csv").write_text("method,mape\nv4,131.0\n")
    assert audit_claims.check_web_sparsecount(src, web) == [
        "web/content/sparsecount/synth_only_pooled.csv is stale; run `npm run sync:results` in web/"
    ]
