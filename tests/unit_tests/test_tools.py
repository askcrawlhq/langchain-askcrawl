import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import ToolException

from langchain_askcrawl import AskCrawlAnswer
from tests.fake_api import KEY, FakeApi

ASK = {"question": "best crm", "platform": "chatgpt.web"}


def make(api: FakeApi, **options: Any) -> AskCrawlAnswer:
    return AskCrawlAnswer(**{"api_key": KEY, "base_url": api.url, **options})


def call(tool: AskCrawlAnswer, **args: Any) -> ToolMessage:
    message = tool.invoke({"type": "tool_call", "name": tool.name, "id": "1", "args": {**ASK, **args}})
    assert isinstance(message, ToolMessage)
    return message


def test_answer_with_sources_and_searches(api: FakeApi) -> None:
    message = call(make(api))
    text = str(message.content)
    assert "chatgpt.web answered on 2026-12-23. Cost $0.0018." in text
    assert "chatgpt.web says: best crm" in text
    assert "Sources used in the answer:\n1. Used page https://used.example/a" in text
    assert "Found while searching but not used: found.example" in text
    assert "Searches the AI ran: a search" in text
    assert message.artifact["citations"][0]["url"] == "https://used.example/a"
    assert message.artifact["charged"] == "0.0018"
    assert api.sources == {"langchain"}


def test_plain_string_uses_the_first_platform(api: FakeApi) -> None:
    assert "perplexity.web says: best crm" in make(api, platforms=["perplexity.web"]).invoke("best crm")


def test_key_from_environment(api: FakeApi, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASKCRAWL_API_KEY", KEY)
    assert "answered" in AskCrawlAnswer(base_url=api.url).invoke(ASK)
    monkeypatch.delenv("ASKCRAWL_API_KEY")
    with pytest.raises(ValueError, match="DEMO_KEY"):
        AskCrawlAnswer()


@pytest.mark.parametrize("key", ["ac_wrong-secret", "ac_wrong-secret\nx", "ac_wröng-secret", " "])
def test_bad_key_is_explained_and_never_shown(api: FakeApi, key: str) -> None:
    tool = make(api, api_key=key)
    message = call(tool)
    assert message.status == "error" and "key" in str(message.content).lower()
    assert "wrong-secret" not in str(message.content) and "wrong-secret" not in repr(tool)
    assert api.submitted == 0


def test_price_limit_stops_before_sending(api: FakeApi) -> None:
    message = call(make(api, platforms=["wechat.ai_search"]), platform="wechat.ai_search")
    assert message.status == "error"
    assert "could cost $0.2113, more than the $0.05 allowed" in str(message.content)
    assert api.submitted == 0


def test_unknown_platform(api: FakeApi) -> None:
    chosen_by_model = call(make(api), platform="bard.web")
    assert chosen_by_model.status == "error" and "'chatgpt.web'" in str(chosen_by_model.content)
    set_by_developer = call(make(api, platforms=["bard.web"]), platform="bard.web")
    assert "has to be one of: chatgpt.web" in str(set_by_developer.content)
    assert api.submitted == 0


def test_low_balance(api: FakeApi) -> None:
    api.balance = Decimal("0.001")
    message = call(make(api))
    assert "The balance is too low" in str(message.content) and "Nothing was charged" in str(message.content)


def test_failed_answer_is_not_read_as_no_mention(api: FakeApi) -> None:
    api.outcome = lambda engine, prompt, attempt: "failed"
    message = call(make(api))
    assert "could not be collected this time (timeout). Nothing was charged." in str(message.content)
    assert "says nothing about what the AI would answer" in str(message.content)
    assert message.artifact["status"] == "failed"


def test_failed_answer_is_collected_again(api: FakeApi) -> None:
    api.outcome = lambda engine, prompt, attempt: "failed" if attempt == 1 else "answered"
    assert call(make(api)).artifact["status"] == "answered"


def test_no_answer_is_a_result(api: FakeApi) -> None:
    api.outcome = lambda engine, prompt, attempt: "no_answer"
    message = call(make(api), platform="google.ai_overview")
    assert "google.ai_overview showed no AI answer for this question. Cost $0.0016." in str(message.content)


def test_asking_again_after_a_timeout_picks_up_the_same_answer(api: FakeApi) -> None:
    api.checks = 4
    tool = make(api, timeout=0.08)
    late = call(tool)
    assert late.status == "error" and "ask the same question on the same platform again" in str(late.content)
    while call(tool).status == "error":
        pass
    assert api.submitted == 1
    call(tool)
    assert api.submitted == 2, "once answered, the same question is a new question"


def test_lost_replies_never_send_the_question_twice(api: FakeApi) -> None:
    api.lose_replies = 5
    tool = make(api)
    assert "You will not be charged twice" in str(call(tool).content)
    assert "answered" in str(call(tool).content)
    assert api.submitted == 1 and tool._spent == api.charged == Decimal("0.0018")


def test_budget_covers_all_questions(api: FakeApi) -> None:
    tool = make(api, budget="0.004")
    assert [call(tool, question=f"q{at}").status for at in range(3)] == ["success", "success", "error"]
    assert "The budget of $0.004 for this tool is used up: $0.0036 is spent" in str(call(tool, question="q9").content)
    assert api.submitted == 2


def test_budget_holds_when_questions_run_side_by_side(api: FakeApi) -> None:
    tool = make(api, budget="0.004")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda at: call(tool, question=f"q{at}"), range(8)))
    assert api.submitted == 2 and api.charged <= Decimal("0.004")


def test_refused_requests_give_the_budget_back(api: FakeApi) -> None:
    api.balance = Decimal(0)
    tool = make(api, budget="0.0018")
    call(tool)
    api.balance = Decimal(1)
    assert call(tool).status == "success"


def test_errors_can_be_raised_instead(api: FakeApi) -> None:
    with pytest.raises(ToolException, match="did not accept this key"):
        make(api, api_key="ac_wrong", handle_tool_error=False).invoke(ASK)


def test_samples_belong_to_the_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASKCRAWL_API_KEY", KEY)
    with pytest.raises(ValueError, match="AskCrawlLoader"):
        AskCrawlAnswer(options={"samples": 3})


async def test_async_leaves_the_event_loop_free(api: FakeApi) -> None:
    api.checks = 6
    ticks = 0

    async def tick() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticking = asyncio.create_task(tick())
    started = time.monotonic()
    texts = await asyncio.gather(*(make(api).ainvoke({**ASK, "question": f"q{at}"}) for at in range(4)))
    took = time.monotonic() - started
    ticking.cancel()
    assert all("answered" in each for each in texts)
    assert ticks > took / 0.01 * 0.4


class _Model(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


def test_in_an_agent(api: FakeApi) -> None:
    asks = AIMessage("", tool_calls=[{"name": "ask_ai_platform", "args": {"question": "best crm", "platform": "perplexity.web"}, "id": "c1"}])
    agent = create_agent(_Model(messages=iter([asks, AIMessage("done")])), tools=[make(api)])
    messages = agent.invoke({"messages": [{"role": "user", "content": "What does Perplexity say?"}]})["messages"]
    assert "perplexity.web says: best crm" in messages[2].content and messages[-1].content == "done"
