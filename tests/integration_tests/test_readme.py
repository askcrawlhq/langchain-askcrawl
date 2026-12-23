"""Runs every Python block in the README with the demo key and compares what it prints with the output shown there."""

import re
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from langchain_askcrawl import DEMO_KEY

README = (Path(__file__).parents[2] / "README.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```python\n(.*?)```(?:\n\n(?:Output:|输出：)\n\n```text\n(.*?)```)?", README, re.DOTALL)


class _Model(GenericFakeChatModel):
    """Stands in for the chat model: calls the tool once, then repeats what it returned."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


def test_readme(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ask = {"name": "ask_ai_platform", "args": {"question": "best crm", "platform": "perplexity.web"}, "id": "c1"}
    replies = iter([AIMessage("", tool_calls=[ask]), AIMessage("done")])
    monkeypatch.setattr("langchain.agents.factory.init_chat_model", lambda *args, **kwargs: _Model(messages=replies))
    monkeypatch.setenv("ASKCRAWL_API_KEY", DEMO_KEY)
    assert len(BLOCKS) == 7
    names: dict[str, Any] = {}
    for code, shown in BLOCKS:
        exec(code, names)
        printed = capsys.readouterr().out
        if shown:
            assert printed == shown
