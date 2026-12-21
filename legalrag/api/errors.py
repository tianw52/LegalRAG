"""Turn exceptions into error events the UI can show (plain message + technical detail)."""

from __future__ import annotations


def user_error(exc: BaseException) -> dict:
    """Error event for the UI: a plain message the user can act on, plus the technical detail."""
    chain, e = [], exc
    while e is not None and len(chain) < 8:  # the cause chain (pydantic-ai wraps openai errors)
        chain.append(e)
        e = e.__cause__ or e.__context__
    names = {x.__class__.__name__ for x in chain}
    modules = " ".join(x.__class__.__module__ for x in chain)
    if names & {"ModelAPIError", "ModelHTTPError", "APIConnectionError", "APITimeoutError", "InternalServerError"} \
            or "openai" in modules:
        message = "The language model is not responding right now. Please try again in a minute."
    elif "opensearch" in modules or names & {"ConnectionTimeout", "TransportError"}:
        message = "Search is not available right now. Please try again in a minute."
    else:
        message = "Something went wrong while answering. Please try again."
    return {"event": "error", "message": message, "detail": f"{exc.__class__.__name__}: {exc}"[:500]}
