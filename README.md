# palmem

**A memory for AI agents that keep working for days, weeks, or months.**

Most AI memory just piles up notes. Then the notes go stale. The agent still "knows" you live in Rome after you moved to Oslo, and it can't tell which fact is current.

palmem fixes that. It keeps every fact with its dates, so an agent always knows what is true **now**, and it can still answer "where did I live before?"

It is one small Python package, stored in one SQLite file. No servers, no dependencies.

---

## See it in action

```python
from palmem import Memory, Store

memory = Memory(Store("memory.db"))

memory.add("Lives in Rome", private=False)
rome = memory.facts(True)[0][0]
oslo = memory.replace(rome, "Lives in Oslo", private=False)   # The fact changed. Nothing is erased.

print(memory.told(oslo, False))
# 2. Lives in Oslo (saved 2026-06-09) Before that: Lives in Rome (until 2026-06-09).
# Dates will be the day you run it.
```

The agent now knows the current fact. It also knows the old one and when it changed.

---

## Why it matters for long-running agents

A chatbot can forget a conversation when it ends. An agent that runs for weeks cannot afford to.

It needs to:

- **Remember** what it learned on day one, even after a restart.
- **Update** facts when the world changes, without losing track of the old ones.
- **Find** the right fact again, whether the question uses the same words or different ones.
- **Forget** on request.

palmem covers the memory part of all four. Your agent decides what to do with it, and when.

---

## What you get

- **History, not overwrites.** When a fact changes, the old version is kept with its dates.
- **Smart search.** Finds facts by shared words, and by meaning if you add an embedding service. `15,000`, `15000`, and `15 000` count as the same number.
- **Follows names.** Ask about Tomas, and it also brings up facts about Lumen, if Tomas works there.
- **Removes common keys.** Private keys and well-known API tokens (OpenAI, AWS, GitHub, Stripe, Hugging Face and others) are removed before anything is saved. It cannot recognise passwords or every kind of token, so don't rely on it alone.
- **Forget properly.** `memory.forget(...)` deletes a fact, its older versions, and the past messages about it.
- **Simple to run.** One SQLite file. No database server. No dependencies. Python 3.12 or newer.
- **Works offline.** Word search needs no internet. Meaning search is optional.

---

## How a change is stored

Each fact is one row. A change never overwrites a row. It adds a new row and gives the old one an end date.

```
 Jan 3                    Jun 9
 ┌────────────────┐       ┌────────────────┐
 │ Lives in Rome  │ ───▶  │ Lives in Oslo  │  ← current
 │ ended Jun 9    │       │                │
 └────────────────┘       └────────────────┘
```

So the agent can answer both "where do I live?" (Oslo) and "where did I live before?" (Rome, until June 9).

---

## Install

```bash
pip install -e .
```

Run `python3 example.py` for a short demo.

---

## Smarter search with meaning (optional)

Word search finds "rent" when you type "rent". Meaning search also finds "monthly housing cost" when you type "rent".

To turn it on, give palmem an embedding function. The package includes one for OpenRouter:

```python
import asyncio
import httpx
from palmem import Memory, OpenRouterEmbedder, Store

async def main():
    store = Store("memory.db")
    embedder = OpenRouterEmbedder(httpx.AsyncClient(), key="YOUR_KEY", store=store, daily_usd=0.10)
    memory = Memory(store, embed=embedder, embed_model=embedder.model)

    await memory.embed_new()                        # Adds meaning to new facts.
    best = await memory.search("animal companion", False)  # Best matches first.

asyncio.run(main())
```

- If the embedding service fails or you reach your daily limit, search still works with words. palmem tries the service again after two minutes.
- palmem does not depend on httpx. You can pass any HTTP client with a `post()` method.

---

## For agent builders: the basic loop

1. **Before answering**, ask palmem for context with `memory.context(message, private)`, and put the result in your prompt.
2. **When you learn a fact**, save it with `memory.add(...)`.
3. **When a fact changes**, replace it with `memory.replace(...)`. The old one stays in history.
4. **When a fact stops being true** and nothing replaces it, end it with `memory.end(...)`.
5. **After a conversation**, let the model review what changed, and save the result with `apply_dream(...)`. All of it is saved, or none of it.
6. **Store chat messages** with `store.add_message(...)`, so you can search past conversations later.
7. **When someone says "forget it"**, call `memory.forget(number, "two specific words", private)`. The words choose which past messages are erased too. `memory.delete(number, private)` removes only the fact, so messages that mention it can still be found.

The `private` flag marks facts that should only be shown in private. palmem keeps private facts out of reads that pass `private=False`. It does not decide which AI models see them, so check that before you send memory to any model.

---

## Limits

- Up to **10,000 current facts** by default. Older versions don't count. To allow more, set `palmem.memory.MAX_MEMORIES`.
- Forgetting cannot reach copies outside the file, such as backups, logs, or text you already sent to a model.
- Searching against every stored meaning took about **64 ms** at 10,000 facts on one test machine. Fine for personal and small-team agents. Very large memories need a different index.
- Embeddings are sent to the embedding provider. `OpenRouterEmbedder` asks the provider not to keep the text. Check your provider's policy for anything sensitive.

---

## Tests

```bash
python3 -m unittest tests.test_memory -v   # 28 tests, a few seconds
python3 -m tests.stress                    # 10,000 facts and 3,000 random changes, about 20 seconds
```

---

## What palmem is not

palmem is **only the memory**. It doesn't run an agent, call tools, send messages, or schedule jobs. Use it inside whatever agent you build.

---

## License

MIT. See [LICENSE](LICENSE).
