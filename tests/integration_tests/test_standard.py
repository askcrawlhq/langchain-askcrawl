"""Against the real API with the public demo key: free, no account. It allows 30 requests a minute."""

from typing import Any

from langchain_core.tools import BaseTool
from langchain_tests.integration_tests import ToolsIntegrationTests

from langchain_askcrawl import DEMO_KEY, AskCrawlAnswer, AskCrawlLoader


class TestAskCrawlAnswerIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AskCrawlAnswer

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": DEMO_KEY}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"question": "Which running shoes are best for flat feet?", "platform": "chatgpt.web"}


async def test_loader() -> None:
    docs = await AskCrawlLoader("Which running shoes are best for flat feet?", ["chatgpt.web", "google.ai_mode"], api_key=DEMO_KEY).aload()
    assert [each.metadata["platform"] for each in docs] == ["chatgpt.web", "google.ai_mode"]
    assert all(each.page_content and each.metadata["citations"] and each.metadata["demo"] for each in docs)
