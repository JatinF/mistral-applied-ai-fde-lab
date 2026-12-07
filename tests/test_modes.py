from assist_lab.mistral_client import hosted_chat
from assist_lab.modes import DEFAULT_MODE, LOCAL_TEST, describe


def test_modes_and_no_silent_mock() -> None:
    report = describe()
    assert report["active"] == LOCAL_TEST == DEFAULT_MODE
    assert report["GPU_TRAIN_SERVE"].startswith("not-run")
    chat = hosted_chat("hello")
    assert chat["status"] == "not-run"
    assert "mock completion" in chat["reason"].lower() or "does not call" in chat["reason"].lower()
