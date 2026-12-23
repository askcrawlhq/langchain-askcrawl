from typing import Any

from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_askcrawl import AskCrawlAnswer


class TestAskCrawlAnswerUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return AskCrawlAnswer

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "ac_test"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"question": "best crm for small business", "platform": "perplexity.web"}

    @property
    def init_from_env_params(self) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return {"ASKCRAWL_API_KEY": "ac_from_env"}, {}, {"api_key": "ac_from_env"}
