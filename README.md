# langchain-askcrawl

`langchain-askcrawl` lets LangChain and LangGraph apps ask real AI platforms a question and get back what their users see. It connects to [AskCrawl](https://www.askcrawl.com), a hosted API that asks your questions on the websites of ChatGPT, Perplexity, Gemini, Google AI Overviews and Google AI Mode, and on the websites and mobile apps of Doubao (豆包), DeepSeek, Qwen (千问) and more, 46 surfaces in all. You get the answer text, its sources (`cited: true` vs `false` on 28 surfaces), the searches the AI ran (23 surfaces), product cards (11 surfaces), optional full-page screenshots (23 surfaces, 21 with conditional `screenshot_if_mentioned`), platform share links (19 surfaces) and 12-month raw SHA-256 evidence, with 31-province and up to 241-country targeting. You pay per answer, from $0.0013, with no monthly fee. Answers that could not be collected are free. Built on the official [`askcrawl`](https://pypi.org/project/askcrawl/) Python client ([MCP package: `askcrawl-mcp`](https://www.npmjs.com/package/askcrawl-mcp)).

| Class | Use it to |
|---|---|
| `AskCrawlAnswer` | Give an agent a tool that asks one AI platform one question |
| `AskCrawlLoader` | Load many questions × platforms × samples as one `Document` per answer |

```bash
pip install -U langchain-askcrawl
```

## Try it without an account

```python
from langchain_askcrawl import DEMO_KEY, AskCrawlAnswer

tool = AskCrawlAnswer(api_key=DEMO_KEY)  # Free saved samples. Your own key collects live answers.
text = tool.invoke({"question": "Which running shoes are best for flat feet?", "platform": "chatgpt.web"})
print(text[:360])
print("...")
print(text[text.index("Sources used"):])
```

Output:

```text
Demo key: a saved sample, not a live answer. It answers the question "Which running shoes are best for flat feet?".

chatgpt.web answered on 2026-11-29. Cost $0.

The best running shoes for flat feet are generally **stability running shoes with a wide, supportive base, comfortable cushioning, and enough room through the midfoot**\.

My top recommendation is 
...
Sources used in the answer:
1. The 9 Best Running Shoes for Flat Feet in 2026 https://www.runnersworld.com/gear/a25750345/running-shoes-flat-feet/
2. 7 Best Running Shoes For Flat Feet in 2026 https://runrepeat.com/guides/best-flat-feet-running-shoes
3. Best Running Shoes for Flat Feet 2026 https://www.fleetfeet.com/running-shoe-buyers-guide/best-flat-feet
4. The 5 Best Running Shoes For Flat Feet of 2026 https://www.rtings.com/running-shoes/reviews/best/flat-feet

Found while searching but not used: rtings.com, runnersworld.com, michiganfootdoctors.com, mediahacker.org, doctorsofrunning.com, flatfeetguide.com

Searches the AI ran: best running shoes for flat feet stability shoes guide 2026
```

The demo key returns one [saved real answer](https://www.askcrawl.com/docs/quickstart/#demo) per platform, whatever you ask, and the text says so. To ask your own questions, create a key in the [console](https://www.askcrawl.com/console/keys/?utm_source=langchain) and set it:

```bash
export ASKCRAWL_API_KEY="your key"
```

New accounts get $0.20 of trial credit, about 111 ChatGPT answers.

## Give it to an agent

```python
from langchain.agents import create_agent
from langchain_askcrawl import AskCrawlAnswer

tool = AskCrawlAnswer(platforms=["chatgpt.web", "perplexity.web", "google.ai_overview"], budget="0.25")
agent = create_agent("anthropic:claude-sonnet-5-6", tools=[tool])  # Any chat model that can call tools.

result = agent.invoke({"messages": [{"role": "user", "content": "Which CRMs do ChatGPT and Perplexity recommend to a small business? Which pages do they cite?"}]})
print(result["messages"][-1].content)
```

The model chooses only from the `platforms` you list. It reads the answer, the sources and the searches as text. Your code gets the whole answer as the artifact of the tool message:

```python
from langchain_askcrawl import DEMO_KEY, AskCrawlAnswer

tool = AskCrawlAnswer(api_key=DEMO_KEY)
message = tool.invoke({"type": "tool_call", "id": "1", "name": tool.name, "args": {"question": "best crm", "platform": "perplexity.web"}})
answer = message.artifact
print(answer["engine"], answer["status"], answer["evidence"]["captured_at"])
print([source["url"] for source in answer["citations"] if source["cited"]][:2])
```

Output:

```text
perplexity.web answered 2026-11-29T10:28:22Z
['https://toolrankers.com/best/crm-software/', 'https://fitsmallbusiness.com/best-crm-for-small-business/']
```

## Load many answers

```python
from collections import Counter
from langchain_askcrawl import DEMO_KEY, AskCrawlLoader

loader = AskCrawlLoader(
    questions=["Which running shoes are best for flat feet?"],
    platforms=["chatgpt.web", "google.ai_mode"],
    samples=1,         # Answers vary: ask 5 or 10 times to measure how often a brand comes up.
    max_price="0.50",  # US dollars for the whole load. If it could cost more, nothing is sent.
    api_key=DEMO_KEY,
)
docs = loader.load()
for doc in docs:
    print(doc.metadata["platform"], doc.metadata["status"], len(doc.page_content), "characters")

cited = Counter(source["domain"] for doc in docs for source in doc.metadata["citations"] or [] if source["cited"])
print(cited.most_common(3))
```

Output:

```text
chatgpt.web answered 3278 characters
google.ai_mode answered 3274 characters
[('runrepeat.com', 3), ('youtube.com', 2), ('runnersworld.com', 1)]
```

`page_content` is the answer text. `metadata` has:

| Field | What it is |
|---|---|
| `platform`, `question`, `question_id`, `sample` | What was asked, where, and which repeat it is. Pass a question as `{"text": "...", "id": "q1"}` to get your ID back |
| `status` | `answered`, `no_answer` (the platform showed no AI answer), `refused` or `failed` |
| `failure_reason` | Why a `failed` answer could not be collected |
| `citations` | `position`, `url`, `domain`, `title` and `cited`: `True` used in the answer, `False` only found, `None` the platform does not say |
| `search_queries` | What the AI searched for, on the platforms that show it |
| `captured_at`, `conditions` | When it was collected, on which surface, signed in or out, and where |
| `charged`, `job_charged` | US dollars for this answer (`None` when paid extras make it differ between answers) and for its whole job |
| `answer_id`, `job_id`, `source` | To read the answer again or run a [free report](https://www.askcrawl.com/docs/api/reports-visibility/) on the job |
| `demo` | `True` when the answer is a saved sample from the demo key |

**Nothing goes missing.** An answer that could not be collected is retried once, then loaded with empty text and `status` `"failed"`. Leave those out before you embed or count, so that a failed answer is never read as "not mentioned":

```python
answered = [doc for doc in docs if doc.metadata["status"] == "answered"]
```

Any number of questions works: the loader splits them into jobs of up to 500 answers, after pricing the whole load. `lazy_load()` yields each job's documents as soon as it is finished.

## Async

Both classes work with `await`, without blocking the event loop:

```python
import asyncio
from langchain_askcrawl import DEMO_KEY, AskCrawlAnswer

async def main():
    tool = AskCrawlAnswer(api_key=DEMO_KEY)
    question = "What is the best CRM software for small businesses?"
    return await asyncio.gather(*(tool.ainvoke({"question": question, "platform": each}) for each in ("perplexity.web", "google.ai_overview")))

for text in asyncio.run(main()):
    print(text.split("\n\n")[1])
```

Output:

```text
perplexity.web answered on 2026-11-29. Cost $0.
google.ai_overview answered on 2026-11-29. Cost $0.
```

For documents, use `await loader.aload()` or `async for doc in loader.alazy_load()`.

## What it can cost

- **Priced before it is sent.** Each call gets a free quote first. If it could cost more than `max_price` ($0.05 per question for the tool, $0.50 per load for the loader), nothing is sent and the message names the price.
- **`budget` caps a whole tool.** With `AskCrawlAnswer(budget="0.25")`, an agent stuck in a loop stops at 25 cents, even when it asks several questions at once.
- **No double charges.** Dropped connections are retried under the same idempotency key. If the tool times out, asking the same question again picks up the same answer. A loader can be loaded again for free, and `idempotency_key="crm-week-52"` does the same after a restart.
- `answered`, `no_answer` and `refused` are charged, `failed` is not. [How each outcome is billed](https://www.askcrawl.com/pricing/#outcomes).

## When something goes wrong

The tool returns problems as text, so an agent can react instead of crashing. The tool message has `status="error"`. Pass `handle_tool_error=False` to raise a `ToolException` instead. The loader always raises. Your key never appears in a message.

| Problem | What you see |
|---|---|
| Wrong key | AskCrawl did not accept this key: it is wrong, disabled or expired. Nothing was charged. … |
| Over the limit | Asking wechat.ai_search could cost $0.2113, more than the $0.05 allowed per question (max_price). Nothing was sent or charged. |
| Unknown platform | Nothing was sent. platform: Input should be 'chatgpt.web', 'google.ai_overview', … |
| Timeout | No answer from perplexity.web yet (…). It may still be on its way: ask the same question on the same platform again to pick it up. You will not be charged twice. |
| Not collected | chatgpt.web could not be collected this time (timeout). Nothing was charged. This says nothing about what the AI would answer. Ask again to retry. |

## Platforms

The tool offers these by default. Prices are per answer, checked on December 23, 2026.

| Platform | ID | Price |
|---|---|--:|
| ChatGPT | `chatgpt.web` | $0.0018 |
| Google AI Overviews | `google.ai_overview` | $0.0016 |
| Google AI Mode | `google.ai_mode` | $0.0031 |
| Gemini | `gemini.web` | $0.00225 |
| Perplexity | `perplexity.web` | $0.0032 |
| Baidu AI Search | `baidu.ai_search` | $0.00625 |
| Doubao (豆包) website, signed out | `doubao.web_signed_out` | $0.00625 |
| Qwen (千问) website | `qwen.web` | $0.00625 |
| ERNIE (文心) website | `ernie.web` | $0.0021 |

Pass any other [engine ID](https://www.askcrawl.com/engines/) in `platforms`, such as `copilot.web`, `deepseek.api` or `doubao.app`. Extra request fields go in `options={"country": "GB"}` for the tool, or straight into the loader as `country="GB"`. The [API reference](https://www.askcrawl.com/docs/api/answers-create/) lists them.

**Why not call the model's own API?** Because its answer differs from the one people see. On December 10, 2026 we sent the same prompts to both sides at the same moment: 33% of the URLs Perplexity's website cited were also in its API's list, while two runs of the website shared about 75%. [Data and method, 384 answers](https://www.askcrawl.com/research/web-vs-api/).

For reports, scheduled runs and recommendations, use the [`askcrawl`](https://pypi.org/project/askcrawl/) client that this package is built on. It is installed with it.

## 中文说明

`langchain-askcrawl` 让 LangChain、LangGraph 程序直接问真实的 AI 平台，拿回用户看到的回答。它接的是 [AskCrawl](https://www.askcrawl.com/zh/)（底层依赖官方 Python 包 [`askcrawl`](https://pypi.org/project/askcrawl/)）：在豆包、DeepSeek、元宝、千问、Kimi、文心、百度 AI 搜索、ChatGPT、Perplexity、Gemini、Google AI 概览等 46 个入口提问，返回正文、引用来源（28 个入口区分用进回答与只搜到）、AI 搜过的词、商品卡，23 个入口可附整屏截图（21 个支持提到品牌才截），19 个入口带平台官方分享链接，并支持国内 31 省与海外最高 241 国出口。按条付费，没有月费，没采到不收费。

- `AskCrawlAnswer`：给 agent 用的工具，一次问一个平台一个问题。每题默认最多花 $0.05，`budget` 可以给整个工具封顶。
- `AskCrawlLoader`：一批问题 × 平台 × 次数，每条回答一个 `Document`。没采到的也在，`status` 是 `failed`，不会悄悄少一条。

最上面那段代码不用注册就能跑。换成国内平台：

```python
from langchain_askcrawl import DEMO_KEY, AskCrawlLoader

docs = AskCrawlLoader("中小企业用什么CRM系统好？", "doubao.web_signed_out", api_key=DEMO_KEY).load()
print(docs[0].page_content[:60])
print(docs[0].metadata["search_queries"])
```

输出：

```text
一句话结论：没有最好，优先按场景匹配；绝大多数中小企业优先选国内 SaaS，轻量小团队可以先用免费/低价版跑流程，B2B
['中小企业CRM推荐 2026', '适合小微企业CRM对比 价格 功能 优缺点', '中小企业CRM系统怎么选', '国内主流CRM测评 销售易 纷享销客 悟空CRM 简道云 企业微信SCRM']
```

问自己的题，到[控制台](https://www.askcrawl.com/zh/console/keys/?utm_source=langchain)建一把 Key，再 `export ASKCRAWL_API_KEY="你的 Key"`。

## Development

```bash
uv sync --group test --group lint
uv run pytest tests/unit_tests         # Offline, against a local stand-in for the API.
uv run pytest tests/integration_tests  # The real API with the public demo key. Free.
uv run mypy langchain_askcrawl tests && uv run ruff check .
```

Questions: support@askcrawl.com · [Docs](https://www.askcrawl.com/docs/) · [Pricing](https://www.askcrawl.com/pricing/)

[MIT](LICENSE). Use of the service is governed by the [AskCrawl terms](https://www.askcrawl.com/terms/). Operated by Aurevant LLC. Not affiliated with LangChain or the AI platforms named here.
