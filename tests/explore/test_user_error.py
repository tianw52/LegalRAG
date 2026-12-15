"""API error events: plain messages for the user, details kept."""

from pydantic_ai.exceptions import ModelAPIError

from legalrag.api.errors import user_error


def test_llm_connection_error_is_plain():
    try:
        try:
            raise ConnectionRefusedError("refused")
        except ConnectionRefusedError as inner:
            raise ModelAPIError(model_name="qwen", message="Connection error.") from inner
    except ModelAPIError as exc:
        ev = user_error(exc)
    assert ev["event"] == "error"
    assert "language model" in ev["message"]
    assert "ModelAPIError" in ev["detail"]


def test_other_error_is_generic():
    ev = user_error(ValueError("boom"))
    assert ev["message"].startswith("Something went wrong")
    assert "boom" in ev["detail"]
