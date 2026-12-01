from io import BytesIO
from types import SimpleNamespace

import streamlit.runtime as runtime
import streamlit.runtime.scriptrunner as scriptrunner

from src.utils.streamlit_upload_cleanup import clear_streamlit_uploads


class FakeUploadedFile(BytesIO):
    file_id = "face-file-id"


def test_streamlit_upload_is_removed_from_session_and_closed(monkeypatch):
    calls = []

    class Manager:
        @staticmethod
        def remove_file(session_id, file_id):
            calls.append((session_id, file_id))

    monkeypatch.setattr(runtime, "get_instance", lambda: SimpleNamespace(uploaded_file_mgr=Manager()))
    monkeypatch.setattr(scriptrunner, "get_script_run_ctx", lambda: SimpleNamespace(session_id="session-1"))
    upload = FakeUploadedFile(b"temporary image bytes")

    removed = clear_streamlit_uploads([upload])

    assert removed is True
    assert calls == [("session-1", "face-file-id")]
    assert upload.closed
