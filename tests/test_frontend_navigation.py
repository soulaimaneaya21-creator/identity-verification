from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def test_registration_route_redirects_to_browser_form():
    script = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    app = AppTest.from_file(script, default_timeout=20)
    app.query_params["page"] = "register"
    with patch("requests.get", side_effect=AssertionError("registration must not validate a stale session")):
        app.run()

    assert not app.exception
    assert "/auth/register/browser" in app.get("html")[0].value
