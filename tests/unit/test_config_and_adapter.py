import pandas as pd
import pytest

from rcsi.common.config import deep_merge, load_config
from rcsi.data.contracts import CONTRACTS
from rcsi.data.source_adapter import SchemaValidationError, apply_mapping


def test_extends_and_override():
    smoke = load_config("smoke_test")
    assert smoke.get("synthetic.n_customers") == 800                  # overridden
    assert smoke.get("recommendation.top_k") == 10                    # inherited from demo
    assert smoke.environment == "smoke_test"


def test_env_interpolation(monkeypatch):
    monkeypatch.setenv("RCSI_CATALOG", "my_catalog")
    assert load_config("demo").get("storage.catalog") == "my_catalog"


def test_deep_merge_replaces_lists():
    assert deep_merge({"a": {"b": [1, 2], "c": 1}}, {"a": {"b": [3]}}) == {"a": {"b": [3], "c": 1}}


def test_mapping_renames_to_contract():
    src = pd.DataFrame({"cust_no": ["1"], "enrol_dt": ["2024-01-01"], "zone": ["North"], "extra": [1]})
    out = apply_mapping(src, CONTRACTS["customers"], {"customer_id": "cust_no", "registration_date": "enrol_dt",
                                                      "region": "zone"})
    assert list(out.columns) == ["customer_id", "registration_date", "region"]   # extras dropped, order = contract


def test_missing_required_column_gives_actionable_error():
    src = pd.DataFrame({"custid": ["1"], "reg_date": ["2024-01-01"]})
    with pytest.raises(SchemaValidationError) as e:
        apply_mapping(src, CONTRACTS["customers"], {})
    msg = str(e.value)
    assert "customer_id" in msg and "closest source columns" in msg and "column_mapping.customers" in msg


def test_client_template_mapping_targets_valid_contract_columns():
    cfg = load_config("client_template")
    for entity, mapping in cfg.section("source.column_mapping").items():
        assert set(mapping) <= set(CONTRACTS[entity].column_names), entity
