import pytest

from scripts.audit_prompts import pivot_a_prompts, problems


def test_code_demo_and_docs_agree():
    assert problems(include_runs=False) == []


def test_pivot_a_run_records_use_per_scene_fruit_prompts():
    if not pivot_a_prompts():
        pytest.skip("raw pivot_a runs are gitignored; not present in this checkout")
    assert problems(include_runs=True) == []
