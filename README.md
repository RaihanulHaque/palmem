# palmem

Long-term memory for persistent AI agents, in one SQLite file.

- **Facts change without losing history.** When a fact changes, the old one gets an end date. The agent can answer both "where do I live?" and "where did I live before?"
- **Two kinds of search.** Shared words (SQLite FTS5) and, optionally, similar meaning (embeddings). Each number is matched in every way people write it, so `15,000`, `15000`, and `15 000` are the same.
- **Follows names.** If a fact says Tomas works at Lumen, the facts about Lumen come along too.
- **Forget properly.** Delete a fact with its history, or erase past messages that contain specific words.
- **Secrets are removed** before anything is saved: private keys and common API token shapes.
- **No dependencies.** Standard library only, Python 3.12 or newer. You bring your own HTTP client if you want meaning search.

## How it works

```mermaid
flowchart LR
    U[Agent or user] -->|add / replace / end / delete / merge| M[Memory]
    U -->|context / search / said| M
    M --> F[(facts: versions with start and end)]
    M --> W[(full-text index: words)]
    M --> D[(dreams: change diary)]
    M --> C[(messages: chat log)]
    M -->|optional| E[Embedder: any async function]
    E --> V[(vectors: meaning)]
    M -->|words + meaning + names| R[Ranked results]
```

```mermaid
flowchart TB
    A["Lives in Rome<br/>saved Jan 3, ended Jun 9"] -->|replaced_by| B["Lives in Oslo<br/>saved Jun 9, current"]
    C["Works at Lumen"] -.->|linked by name| D["Lumen is in Berlin"]
```

Each fact is one row. A change never overwrites a row. It sets an end date on the old row and points it to the new one, so history can be shown.

## Install

```bash
pip install -e .
```

## Quick start

```python
from palmem import Memory, Store

store = Store("memory.db")       # ":memory:" for a throwaway memory
memory = Memory(store)

memory.add("Lives in Rome", private=False)
rome = memory.facts(True)[0][0]
memory.replace(rome, "Lives in Oslo", private=False)

print(memory.told(rome, False))  # ... Before that: Lives in Rome (until ...).
```

Run `python3 example.py` for a short tour.

## Meaning search

Pass an embedder to `Memory`. An embedder is an async function that takes a list of texts and returns one vector per text, or `None` if it cannot.

```python
import httpx
from palmem import Memory, OpenRouterEmbedder, Store

store = Store("memory.db")
embedder = OpenRouterEmbedder(httpx.AsyncClient(), key="YOUR_KEY", store=store, daily_usd=0.10)
memory = Memory(store, embed=embedder, embed_model=embedder.model)

await memory.embed_new()                        # Call now and then; it embeds facts that have no vector yet.
ids = await memory.search("animal companion")   # Word and meaning results, best first.
```

If the embedder fails or is over its daily limit, search falls back to words only.

Changing `embed_model` clears the old vectors, because vectors from different models cannot be compared.

## How the agent uses it

Typical loop:

1. Before answering, call `memory.context(message, private)` and put the result in the prompt.
2. When the user states a fact, call `memory.add(...)`. When it changes, call `memory.replace(...)`. When it stops being true, call `memory.end(...)`.
3. After a conversation goes quiet, have the model review it and call `apply_dream(...)` with the changes. It is all or nothing.
4. Store chat messages with `store.add_message(role, content, private)` so `said()` and `erase_words()` can find them.

The `private` flag is yours to use. The package only keeps private facts out of reads that pass `private=False`. It does not decide which models may see them. Check that yourself before sending memory to any model.

## Limits and trade-offs

- Up to 10,000 facts (`MAX_MEMORIES`). In the stress run, adding a fact took about 1.4 ms at that size, because each add checks for duplicates. Word search took a median of about 64 ms with meaning search on top. Meaning search compares against every stored vector. That took about 43 ms per search at 10,000 facts of 256 dimensions in a benchmark on one machine. It is fine for personal agents. For millions of facts you would want an approximate nearest-neighbour index.
- `Memory` embeds private facts too, if you give it an embedder. Use a provider that does not keep data (`OpenRouterEmbedder` asks for this by default).
- The table layout matches the one the Sentry agent uses in the watchtower project. I have not yet tested opening one of its database files, and no compatibility is promised before 1.0.

## Not included

Reminders, scheduling, chat bots, email or calendar tools, and the agent's personality. This package is the memory only.

## Tests

```bash
python3 -m unittest tests.test_memory -v   # 20 unit tests, a few seconds
python3 -m tests.stress                    # 10,000 facts and 3,000 random changes, about 20 seconds
```

## License

MIT. See [LICENSE](LICENSE).
