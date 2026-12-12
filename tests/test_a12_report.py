from bench.vlm.a12_report import render, summarise


def _row(dom, gt, pred, status="ok", rng=""):
    return {
        "domain": dom, "gt": str(gt), "pred": str(pred), "status": status, "range_low": rng,
        "model": "m", "date": "2026-12-12", "k_used": "6",
    }  # fmt: skip


def test_summary_counts_refusals_and_skips_them_in_mape():
    rows = [_row("a", 10, 5), _row("a", 10, 15, rng="12"), _row("a", 10, "", "refused"),
            _row("b", 4, 4), _row("b", 4, "", "error")]  # fmt: skip
    by = {s["domain"]: s for s in summarise(rows)}
    assert by["ALL"]["n"] == 5 and by["ALL"]["refused"] == 1 and by["ALL"]["failed"] == 1
    assert by["a"]["mape"] == 50.0 and by["a"]["bias"] == 0.0 and by["a"]["ranges"] == 1
    assert by["b"]["mape"] == 0.0
    assert "| ALL | 5 |" in render(rows)
