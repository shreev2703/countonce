"""X5: the model card and /about must keep disclosing weight licences and the FruitNeRF credit."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTHORS = ("Meyer", "Gilson", "Schmid", "Stamminger")


def test_model_card_covers_all_models():
    card = (ROOT / "docs/MODEL_CARD.md").read_text().lower()
    for name in ("vggt", "grounding-dino", "owlv2", "dinov2", "sam2", "cc by-nc 4.0", "cc by 4.0"):
        assert name in card, name
    # SAM 3 (Q2): licence named, redistribution copy and publication acknowledgement recorded
    for name in ("facebook/sam3", "sam license", "acknowledge", "docs/licenses/sam_license.txt"):
        assert name in card, name
    assert (ROOT / "docs/licenses/SAM_LICENSE.txt").read_text().count("SAM License") >= 1
    for author in AUTHORS:
        assert author.lower() in card


def test_about_discloses_noncommercial_and_credit():
    about = (ROOT / "web/src/app/about/page.tsx").read_text()
    assert "CC BY-NC 4.0" in about and "non-commercial" in about.lower()
    assert "FruitNerfAttribution" in about
    attribution = (ROOT / "web/src/lib/attribution.ts").read_text()
    assert "CC BY 4.0" in attribution
    for author in AUTHORS:
        assert author in attribution
