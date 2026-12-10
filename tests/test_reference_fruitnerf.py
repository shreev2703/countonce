from bench.reference import fruitnerf_reference_rows, load_fruitnerf_published


# The paper's recall is off by ~0.02 for plum/mango; values kept verbatim.
def test_rows_consistent_with_recall():
    data = load_fruitnerf_published()
    assert data["citation"]["arxiv"] == "2408.06190"
    assert len(data["rows"]) == 12
    for r in data["rows"]:
        assert 0 <= r["matched"] <= r["gt"]
        assert abs(r["matched"] / r["gt"] - r["recall"]) < 0.03, r
        assert r["pdf_page"] == 6


def test_reference_rows_flagged_published():
    for src in ("gt_mask", "grounded_sam"):
        rows = fruitnerf_reference_rows(src)
        assert len(rows) == 6 and all(r["source"] == "published" for r in rows)
