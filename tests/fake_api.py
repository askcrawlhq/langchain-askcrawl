"""A small stand-in for the AskCrawl API on localhost, with its prices, limits, idempotency and retries."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

KEY = "ac_test-key-that-must-not-leak"
PRICES = {"chatgpt.web": "0.0018", "google.ai_overview": "0.0016", "perplexity.web": "0.0032", "wechat.ai_search": "0.2113"}
FREE = ("failed", "pending")


class FakeApi:
    """``outcome(engine, prompt, attempt)`` decides each answer's status. ``checks`` is how often a job is seen running."""

    def __init__(self) -> None:
        self.outcome: Callable[[str, str, int], str] = lambda engine, prompt, attempt: "answered"
        self.checks = 0
        self.balance = Decimal(10)
        self.lose_replies = 0
        self.seen: list[tuple[str, str]] = []
        self.sources: set[str | None] = set()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.keys: dict[str, str] = {}
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def handle_one(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{}")
                path = urlsplit(self.path)
                api.seen.append((self.command, path.path))
                api.sources.add(self.headers.get("X-Source"))
                status, reply = api.reply(self.command, path.path, parse_qs(path.query), body, dict(self.headers))
                if status == 0:
                    self.close_connection = True
                    return
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = handle_one

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    @property
    def submitted(self) -> int:
        """How many jobs were really created."""
        return len(self.jobs)

    @property
    def charged(self) -> Decimal:
        return sum((self._charged(job) for job in self.jobs.values()), Decimal(0))

    def reply(self, method: str, path: str, query: dict[str, list[str]], body: dict[str, Any], headers: dict[str, str]) -> tuple[int, Any]:
        if headers.get("Authorization") != f"Bearer {KEY}":
            return self.error(401, "unauthorized", "No credential was sent, or it is invalid, disabled or expired")
        if path in ("/v1/answers", "/v1/answers/quote") and method == "POST":
            unknown = [each for each in body["engines"] if each not in PRICES]
            if unknown:
                return self.error(
                    400, "invalid_params", "A parameter is invalid", "after_fix", problems=[f"engines.0 has to be one of: {', '.join(PRICES)}"]
                )
            asks = [(engine, prompt, sample) for prompt in body["prompts"] for engine in body["engines"] for sample in range(1, body["samples"] + 1)]
            most = sum((Decimal(PRICES[engine]) for engine, _, _ in asks), Decimal(0))
            if path.endswith("quote"):
                engines = [{"engine": each, "price": PRICES[each], "available": True} for each in body["engines"]]
                return self.ok(
                    {"item": {"answers": len(asks), "max_charge": str(most), "currency": "USD", "engines": engines, "unavailable_engines": []}}
                )
            key = headers["Idempotency-Key"]
            if key not in self.keys:
                if most > Decimal(headers["X-Max-Price"]):
                    return self.error(
                        400, "max_price_exceeded", "The most this could cost is above the limit you set", "after_fix", required=str(most)
                    )
                if most > self.balance:
                    return self.error(
                        402, "insufficient_balance", "The balance is too low", "after_fix", required=str(most), available=str(self.balance)
                    )
                self.keys[key] = self._create(asks, 1)
            if self.lose_replies:
                self.lose_replies -= 1
                return 0, None
            return self.ok({"item": self._job(self.keys[key])})
        if path.startswith("/v1/jobs/"):
            job_id = path.split("/")[3]
            if path.endswith("/retry/quote"):
                return self.ok({"item": {"job_id": job_id, "quote_id": f"q-{job_id}", "max_charge": "0"}})
            if path.endswith("/retry"):
                failed = [each for each in self.jobs[job_id]["answers"] if each["status"] == "failed"]
                again = self._create([(each["engine"], each["prompt"], each["sample"]["index"]) for each in failed], 2)
                self.jobs[job_id]["retry_job_ids"].append(again)
                return self.ok({"item": self._job(again)})
            return self.ok({"item": self._job(job_id)})
        if path == "/v1/answers":
            job = self.jobs[query["job_id"][0]]
            rows = list(job["answers"])
            if "include_retries" in query:
                for again in job["retry_job_ids"]:
                    newer = {(each["engine"], each["prompt"], each["sample"]["index"]): each for each in self.jobs[again]["answers"]}
                    rows = [newer.get((each["engine"], each["prompt"], each["sample"]["index"]), each) for each in rows]
            if job["checks"] > 0:
                rows = [{**each, "status": "pending", "text": None, "citations": None} for each in rows]
            return self.ok({"items": rows}, page={"next_cursor": None})
        return self.error(404, "not_found", "It does not exist")

    def ok(self, data: Any, **extra: Any) -> tuple[int, Any]:
        return 200, {"code": "ok", "data": data, **extra}

    def error(self, status: int, code: str, message: str, retry: str = "no", **extra: Any) -> tuple[int, Any]:
        docs = f"https://www.askcrawl.com/docs/errors/#{code}"
        return status, {"code": code, "message": message, "charged": False, "retry": retry, "retry_after_seconds": None, "docs_url": docs, **extra}

    def _create(self, asks: list[tuple[str, Any, int]], attempt: int) -> str:
        job_id = f"job-{len(self.jobs) + 1}"
        self.jobs[job_id] = {
            "checks": self.checks,
            "retry_job_ids": [],
            "answers": [self._answer(job_id, at, *ask, attempt) for at, ask in enumerate(asks)],
        }
        return job_id

    def _answer(self, job_id: str, at: int, engine: str, prompt: Any, sample: int, attempt: int) -> dict[str, Any]:
        text = prompt if isinstance(prompt, str) else prompt["text"]
        status = self.outcome(engine, text, attempt)
        answered = status == "answered"
        sources = [
            {"position": 1, "url": "https://used.example/a", "domain": "used.example", "title": "Used page", "cited": True},
            {"position": 2, "url": "https://found.example/b", "domain": "found.example", "title": "Found page", "cited": False},
        ]
        return {
            "id": f"{job_id}-a{at + 1}", "job_id": job_id, "engine": engine, "prompt": text,
            "prompt_id": None if isinstance(prompt, str) else prompt.get("id"), "sample": {"index": sample, "of": 1}, "status": status,
            "failure_reason": "timeout" if status == "failed" else None, "text": f"{engine} says: {text}" if answered else None,
            "citations": sources if answered else None, "search_queries": ["a search"] if answered else None,
            "conditions": {"surface": "web", "login": "signed_out"}, "evidence": {"captured_at": "2026-12-23T08:00:00Z"},
        }  # fmt: skip

    def _charged(self, job: dict[str, Any]) -> Decimal:
        return sum((Decimal(PRICES[each["engine"]]) for each in job["answers"] if each["status"] not in FREE), Decimal(0))

    def _job(self, job_id: str) -> dict[str, Any]:
        job = self.jobs[job_id]
        running = job["checks"] > 0
        job["checks"] -= 1
        counts = {status: sum(each["status"] == status for each in job["answers"]) for status in ("answered", "no_answer", "refused", "failed")}
        total = len(job["answers"])
        return {
            "id": job_id, "status": "running" if running else "completed", "total": total,
            "counts": {**(dict.fromkeys(counts, 0) if running else counts), "pending": total if running else 0},
            "charged": "0" if running else str(self._charged(job)), "retry_job_ids": job["retry_job_ids"], "retry_after_seconds": 0.05,
        }  # fmt: skip
