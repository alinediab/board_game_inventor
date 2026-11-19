"""Smoke test of the Streamlit interface (dry-run mode, no API key)."""
import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_app_dry_run(tmp_path, monkeypatch):
    monkeypatch.setenv("BGI_OUTPUT_DIR", str(tmp_path))
    app = os.path.join(os.path.dirname(__file__), "..", "app.py")
    at = AppTest.from_file(app, default_timeout=600)
    at.run()
    assert not at.exception
    at.sidebar.toggle[0].set_value(True).run()
    at.sidebar.slider[0].set_value(1).run()
    at.sidebar.selectbox[0].set_value("quick").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Status", "Iterations", "Games simulated"} <= labels
    assert len(at.tabs) == 9
