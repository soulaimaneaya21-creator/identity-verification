"""Best-effort cleanup for Streamlit's in-memory uploaded-file records.

Streamlit's upload manager is an internal API. This helper is isolated so the
app can close local UploadedFile handles even if that API changes.
"""

from typing import Iterable


def clear_streamlit_uploads(uploaded_files: Iterable[object]) -> bool:
    """Remove upload records from the current session and close file handles.

    Returns True only when every file with a file_id was removed from the
    manager. UploadedFile handles are closed in every case. This is best effort
    memory cleanup, not cryptographic zeroization.
    """
    files = [file for file in uploaded_files if file is not None]
    try:
        from streamlit.runtime import get_instance
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        context = get_script_run_ctx()
        manager = get_instance().uploaded_file_mgr
        remove_file = getattr(manager, "remove_file", None)
        if context is None or remove_file is None:
            removed = False
        else:
            removed = True
            for file in files:
                file_id = getattr(file, "file_id", None)
                if file_id is None:
                    continue
                try:
                    remove_file(context.session_id, file_id)
                except Exception:
                    removed = False
    except Exception:
        removed = False

    for file in files:
        try:
            file.close()
        except Exception:
            removed = False
    return removed
