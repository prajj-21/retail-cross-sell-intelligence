"""Executes every Streamlit page headlessly against the pipeline outputs and asserts no exceptions.

Requires the lakehouse produced by the pipeline (RCSI_CONFIG selects which). Skipped if not present.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
PAGES = sorted((APP / "views").glob("*.py"))


@pytest.fixture(scope="module", autouse=True)
def _env():
    cfg = os.environ.get("RCSI_CONFIG", "demo")
    from rcsi.common.config import load_config
    from rcsi.common.storage import get_store
    st = get_store(load_config(cfg))
    if not st.exists("ml", "model_registry_log"):
        pytest.skip(f"pipeline outputs for config '{cfg}' not found — run the pipeline first")
    sys.path.insert(0, str(APP))
    os.environ.setdefault("RCSI_CONFIG", cfg)


@pytest.mark.integration
@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_page_renders_without_exception(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(page), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.integration
def test_studio_generates_live_recommendations():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "views" / "5_recommendation_studio.py"), default_timeout=300)
    at.run()
    at.button[0].click().run()         # "Generate recommendations" (live model mode by default)
    assert not at.exception, [e.value for e in at.exception]
    assert "studio" in at.session_state and len(at.session_state["studio"]["recs"]) > 0
    at.button[-1].click().run()        # "Run comparison" across all strategies
    assert not at.exception, [e.value for e in at.exception]
