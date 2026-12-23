"""What the tool and the loader share: the client and readable errors. Requests and retries live in ``askcrawl``."""

from __future__ import annotations

from collections.abc import Callable
from http.client import HTTPException
from json import JSONDecodeError

from askcrawl import AskCrawl, AskCrawlError
from langchain_core.utils import secret_from_env
from pydantic import SecretStr

DEFAULT_BASE_URL = "https://api.askcrawl.com"

NO_KEY = (
    "No AskCrawl key. Set ASKCRAWL_API_KEY or pass api_key. To try it without an account, pass api_key=DEMO_KEY "
    "(from langchain_askcrawl import DEMO_KEY). Create your own key at "
    "https://www.askcrawl.com/console/keys/?utm_source=langchain"
)
BAD_KEY = (
    "AskCrawl did not accept this key: it is wrong, disabled or expired. Nothing was charged. Check ASKCRAWL_API_KEY or "
    "api_key, or create a key at https://www.askcrawl.com/console/keys/?utm_source=langchain"
)

# The connection dropped, or something in between replied with a page that is not JSON.
CONNECTION_ERRORS = (OSError, HTTPException, JSONDecodeError)

key_from_env: Callable[[], SecretStr] = secret_from_env("ASKCRAWL_API_KEY", error_message=NO_KEY)


def connect(api_key: SecretStr, base_url: str) -> AskCrawl:
    key = api_key.get_secret_value().strip()
    if not key:
        raise ValueError(NO_KEY)
    # A key with a line break or an accent in it would be repeated in Python's own error message.
    if not (key.isascii() and key.isprintable() and " " not in key):
        raise ValueError("The AskCrawl key has a space, a line break or another character that does not belong in it. Copy it again.")
    return AskCrawl(key, base_url=base_url, source="langchain")


def first_wait(timeout: float | None) -> int:
    """How long the API may hold its first reply: 50 seconds at most, and never longer than the caller waits."""
    return 50 if timeout is None else int(min(50, timeout))


def explain(error: AskCrawlError) -> str:
    """The API's error as sentences that say what to do. Never contains the key."""
    if error.code == "unauthorized":
        return BAD_KEY
    said = [error.message, *error.payload.get("problems", [])]
    if error.payload.get("required"):
        said.append(f"It could cost up to ${error.payload['required']}")
    if error.payload.get("available"):
        said.append(f"The balance available is ${error.payload['available']}")
    said += [error.payload.get("next_step"), error.payload.get("top_up_url")]
    if error.charged is False:
        said.append("Nothing was charged")
    if error.docs_url:
        said.append(f"See {error.docs_url}")
    return ". ".join(each.rstrip(". ") for each in said if each)
