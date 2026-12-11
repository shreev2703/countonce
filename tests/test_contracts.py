"""contracts/ must track the code that produces it."""

import importlib.util
import json
from dataclasses import fields
from pathlib import Path

import pytest

from countonce.types import SCHEMA_VERSION, CountResult, Interval, ModelVersions

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"


def test_result_schema_matches_countresult_fields():
    schema = json.loads((CONTRACTS / "result.schema.json").read_text())
    assert schema["properties"]["schema_version"]["const"] == SCHEMA_VERSION
    assert set(schema["properties"]) == {f.name for f in fields(CountResult)}
    res = CountResult(
        prompt="apple",
        count=0,
        interval=Interval(0, 1, 0.9, "sensitivity"),
        model_versions=ModelVersions("d", "b", "v2"),
        input_hash="h",
    ).to_dict()
    assert set(schema["required"]) <= set(res)
    for key, spec in schema["properties"].items():
        if "enum" in spec and key in res:
            assert res[key] in spec["enum"]


@pytest.mark.parametrize("name", ["result.schema.json", "capture_session.schema.json"])
def test_schemas_are_wellformed(name):
    schema = json.loads((CONTRACTS / name).read_text())
    assert schema["type"] == "object"
    assert set(schema["required"]) <= set(schema["properties"])


def test_committed_openapi_yaml_is_current():
    pytest.importorskip("fastapi")
    spec = importlib.util.spec_from_file_location(
        "export_contracts", ROOT / "scripts/export_contracts.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--check"]) == 0, "run: python scripts/export_contracts.py"
