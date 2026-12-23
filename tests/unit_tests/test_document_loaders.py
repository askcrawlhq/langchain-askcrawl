import asyncio
from decimal import Decimal
from typing import Any

import pytest

from langchain_askcrawl import AskCrawlError, AskCrawlLoader
from tests.fake_api import KEY, FakeApi

BOTH = ["chatgpt.web", "google.ai_overview"]


def make(api: FakeApi, questions: Any = ("best crm",), platforms: Any = BOTH, samples: int = 1, **options: Any) -> AskCrawlLoader:
    return AskCrawlLoader(questions, platforms, samples, **{"api_key": KEY, "base_url": api.url, **options})


def test_one_document_per_answer(api: FakeApi) -> None:
    docs = make(api, [{"text": "best crm", "id": "q1"}, {"text": "free crm", "id": "q2"}], samples=2).load()
    assert len(docs) == 8
    assert docs[0].page_content == "chatgpt.web says: best crm"
    assert docs[0].metadata == {
        "source": f"{api.url}/v1/answers/job-1-a1", "platform": "chatgpt.web", "question": "best crm", "question_id": "q1", "sample": 1,
        "status": "answered", "failure_reason": None,
        "citations": [
            {"position": 1, "url": "https://used.example/a", "domain": "used.example", "title": "Used page", "cited": True},
            {"position": 2, "url": "https://found.example/b", "domain": "found.example", "title": "Found page", "cited": False},
        ],
        "search_queries": ["a search"], "captured_at": "2026-12-23T08:00:00Z", "conditions": {"surface": "web", "login": "signed_out"},
        "charged": "0.0018", "job_charged": "0.0136", "answer_id": "job-1-a1", "job_id": "job-1", "demo": False,
    }  # fmt: skip
    assert sum(Decimal(each.metadata["charged"]) for each in docs) == api.charged


def test_failed_answers_are_kept(api: FakeApi) -> None:
    api.outcome = lambda engine, prompt, attempt: "failed" if engine == "google.ai_overview" else "answered"
    good, bad = make(api).load()
    assert good.metadata["status"] == "answered"
    assert (bad.page_content, bad.metadata["status"], bad.metadata["failure_reason"], bad.metadata["charged"]) == ("", "failed", "timeout", "0")


def test_failed_answers_are_collected_again_once(api: FakeApi) -> None:
    api.outcome = lambda engine, prompt, attempt: "failed" if attempt == 1 and engine == "google.ai_overview" else "answered"
    assert [each.metadata["status"] for each in make(api).load()] == ["answered", "answered"]
    assert api.submitted == 2
    assert [each.metadata["status"] for each in make(api, retry_failed=0).load()] == ["answered", "failed"]


def test_price_limit_names_the_price(api: FakeApi) -> None:
    with pytest.raises(ValueError, match=r'could cost \$0\.8500.*max_price="0\.8500"'):
        make(api, ["best crm"], samples=250).load()
    assert api.submitted == 0


def test_large_loads_are_split_and_priced_as_a_whole(api: FakeApi) -> None:
    questions = [f"q{at}" for at in range(230)]
    with pytest.raises(ValueError, match=r"could cost \$0\.7820"):
        make(api, questions).load()
    assert api.submitted == 0
    loader = make(api, questions, max_price="0.80")
    docs = loader.load()
    assert (len(docs), api.submitted, len({each.id for each in docs})) == (460, 3, 460)
    assert len(loader.load()) == 460 and api.submitted == 3, "loading again is free"


def test_same_key_in_a_new_process_picks_up_the_same_job(api: FakeApi) -> None:
    api.checks = 4
    with pytest.raises(TimeoutError, match='idempotency_key="crm-week-52"'):
        make(api, idempotency_key="crm-week-52", timeout=0.08).load()
    assert len(make(api, idempotency_key="crm-week-52").load()) == 2
    assert api.submitted == 1


def test_lost_replies(api: FakeApi) -> None:
    api.lose_replies = 5
    loader = make(api)
    with pytest.raises(ConnectionError, match="without paying twice"):
        loader.load()
    assert len(loader.load()) == 2 and api.submitted == 1


def test_unknown_platform_and_bad_key(api: FakeApi) -> None:
    with pytest.raises(AskCrawlError, match="has to be one of: chatgpt.web") as unknown:
        make(api, platforms="bard.web").load()
    assert unknown.value.code == "invalid_params"
    with pytest.raises(AskCrawlError, match="did not accept this key") as refused:
        make(api, api_key="ac_wrong-secret").load()
    assert "wrong-secret" not in str(refused.value)
    with pytest.raises(ValueError, match="Copy it again") as pasted:
        make(api, api_key="ac_wrong\nsecret")
    assert "secret" not in str(pasted.value)


def test_cost_per_answer_is_left_out_when_it_cannot_be_known(api: FakeApi, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FakeApi, "_charged", lambda self, job: Decimal("0.0225"))
    docs = make(api).load()
    assert [(each.metadata["charged"], each.metadata["job_charged"]) for each in docs] == [(None, "0.0225")] * 2


async def test_async(api: FakeApi) -> None:
    api.checks = 2
    first, second = await asyncio.gather(make(api).aload(), make(api, "free crm", "perplexity.web").aload())
    assert (len(first), len(second)) == (2, 1)
    assert [each.metadata["platform"] async for each in make(api).alazy_load()] == BOTH
