"""The AskCrawl document loader: many questions on many AI platforms, one document per answer."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from decimal import Decimal
from typing import Any
from uuid import uuid4

from askcrawl import AskCrawlError, Run
from askcrawl.types import Answer, Job, Money, Prompt
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pydantic import SecretStr

from langchain_askcrawl._client import CONNECTION_ERRORS, DEFAULT_BASE_URL, connect, explain, first_wait, key_from_env

# The most one job takes.
JOB_QUESTIONS = 100
JOB_ANSWERS = 500


class AskCrawlLoader(BaseLoader):
    """Ask every question on every platform, ``samples`` times each, and load one ``Document`` per answer.

    ``page_content`` is the answer text. The metadata has the platform, sources, searches, capture time, cost and status.
    An answer that could not be collected is loaded too, with empty text, ``status`` ``"failed"`` and a ``failure_reason``.

    Loading again with the same loader returns the same answers and is never charged twice. For new answers, create a new
    loader. To carry on after a restart, give your own ``idempotency_key`` and use it again.

    Try it without an account:
        .. code-block:: python

            from langchain_askcrawl import DEMO_KEY, AskCrawlLoader

            docs = AskCrawlLoader(
                ["Which running shoes are best for flat feet?"], ["chatgpt.web", "google.ai_mode"], api_key=DEMO_KEY
            ).load()

    Args:
        questions: One question or many. Use ``{"text": "...", "id": "q1"}`` to get your own ID back as ``question_id``.
        platforms: Engine IDs from https://www.askcrawl.com/engines/
        samples: How many times to ask each question on each platform. Answers vary, so repeat to measure how often.
        max_price: The most the whole load may cost in US dollars, retries included. If it could cost more, nothing is sent.
        idempotency_key: Your own name for this load, such as ``"crm-week-52"``.
        retry_failed: How many times to collect failed answers again.
        timeout: Seconds to wait for each batch of up to 500 answers. ``None`` waits until they are finished.
        on_progress: Called with the job each time it is checked.
        api_key: Your key. Read from ``ASKCRAWL_API_KEY`` when left out.
        options: Other fields of the request, such as ``country="GB"``. See https://www.askcrawl.com/docs/api/answers-create/
    """

    def __init__(
        self,
        questions: str | Sequence[str | Prompt],
        platforms: str | Sequence[str],
        samples: int = 1,
        *,
        max_price: Money = "0.50",
        idempotency_key: str | None = None,
        retry_failed: int = 1,
        timeout: float | None = None,
        on_progress: Callable[[Job], None] | None = None,
        api_key: SecretStr | str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        **options: Any,
    ):
        self.questions = [questions] if isinstance(questions, str) else list(questions)
        self.platforms = [platforms] if isinstance(platforms, str) else list(platforms)
        self.samples = samples
        self.max_price = Decimal(str(max_price))
        self.idempotency_key = idempotency_key or f"langchain-{uuid4()}"
        self.retry_failed = retry_failed
        self.timeout = timeout
        self.on_progress = on_progress
        self.options = options
        secret = key_from_env() if api_key is None else api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        self._client = connect(secret, base_url)
        if not self.questions or not self.platforms:
            raise ValueError("Give at least one question and one platform.")

    def lazy_load(self) -> Iterator[Document]:
        """Quote everything, then send and yield the answers one batch at a time."""
        size = min(JOB_QUESTIONS, max(1, JOB_ANSWERS // max(1, len(self.platforms) * self.samples)))
        batches = [self.questions[at : at + size] for at in range(0, len(self.questions), size)]
        try:
            quotes = [self._client.quote(batch, self.platforms, self.samples, **self.options) for batch in batches]
            most = sum((Decimal(quote["max_charge"]) for quote in quotes), Decimal(0))
            if most > self.max_price:
                raise ValueError(
                    f"This load could cost ${most}, more than max_price (${self.max_price}). Nothing was sent or charged. "
                    f'To go ahead, pass max_price="{most}".'
                )
            for number, (batch, quote) in enumerate(zip(batches, quotes, strict=True), 1):
                key = self.idempotency_key if len(batches) == 1 else f"{self.idempotency_key}-{number}"
                run = self._client.ask_many(
                    batch, self.platforms, self.samples, max_price=quote["max_charge"], idempotency_key=key,
                    retry_failed=self.retry_failed, timeout=self.timeout, on_progress=self.on_progress,
                    **{"wait": first_wait(self.timeout), **self.options},
                )  # fmt: skip
                yield from self._documents(run, {each["engine"]: Decimal(each["price"]) for each in quote["engines"]})
        except AskCrawlError as error:
            raise AskCrawlError(error.status, {**error.payload, "message": explain(error), "docs_url": None}) from None
        except TimeoutError as error:
            raise TimeoutError(f"{error}. {self._carry_on()}") from None
        except CONNECTION_ERRORS as error:
            raise ConnectionError(f"Lost the connection to AskCrawl: {error}. {self._carry_on()}") from None

    def _carry_on(self) -> str:
        return (
            "Collected answers are kept: load again with this loader to pick them up without paying twice. "
            f'After a restart, create it with the same arguments and idempotency_key="{self.idempotency_key}".'
        )

    def _documents(self, run: Run, prices: dict[str, Decimal]) -> Iterator[Document]:
        # The API reports what a job cost. Per answer it follows from the prices, unless paid extras differ between answers.
        total = Decimal(run.charged)
        costs = [Decimal(0) if total == 0 or each["status"] == "failed" else prices.get(each["engine"], Decimal(0)) for each in run]
        adds_up = sum(costs, Decimal(0)) == total
        for answer, cost in zip(run, costs, strict=True):
            metadata = self._metadata(answer, run, str(cost) if adds_up else None)
            yield Document(id=answer["id"], page_content=answer.get("text") or "", metadata=metadata)

    def _metadata(self, answer: Answer, run: Run, charged: str | None) -> dict[str, Any]:
        kept = ("position", "url", "domain", "title", "cited")
        sources = answer.get("citations")
        return {
            "source": f"{self._client.base_url}/v1/answers/{answer['id']}",
            "platform": answer["engine"],
            "question": answer["prompt"],
            "question_id": answer.get("prompt_id"),
            "sample": answer["sample"]["index"],
            "status": answer["status"],
            "failure_reason": answer.get("failure_reason"),
            "citations": None if sources is None else [{name: each.get(name) for name in kept} for each in sources],
            "search_queries": answer.get("search_queries"),
            "captured_at": (answer.get("evidence") or {}).get("captured_at"),
            "conditions": answer.get("conditions"),
            "charged": charged,
            "job_charged": run.charged,
            "answer_id": answer["id"],
            "job_id": answer["job_id"],
            "demo": run.demo,
        }
