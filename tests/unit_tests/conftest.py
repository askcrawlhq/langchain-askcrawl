import time
from collections.abc import Iterator

import pytest

from tests.fake_api import FakeApi


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeApi]:
    sleep = time.sleep
    # Skip the client's pauses between tries, which start at two seconds.
    monkeypatch.setattr(time, "sleep", lambda seconds: sleep(0 if seconds >= 2 else seconds))
    fake = FakeApi()
    yield fake
    fake.server.shutdown()
