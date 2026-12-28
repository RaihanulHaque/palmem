"""Stress and random-operation checks for palmem. Not part of the quick test run.

Run: python3 -m tests.stress
"""
import asyncio
import random
import statistics
import time

from palmem import Memory, Store
from palmem.memory import MAX_MEMORIES, pack

WORDS = ("rent cat dog bike oslo rome berlin lumen tomas anna salary food travel jazz tea pets school gym "
         "car music book coffee train rain sun paris madrid bills 15000 300 42 2026").split()


def sentence(rng):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 8)))


def fake_vector(text):
    rng = random.Random(text)  # Same text, same vector.
    return [rng.gauss(0, 1) for _ in range(256)]


async def fake_embed(texts):
    return [fake_vector(t) for t in texts]


async def scale(n=10000, queries=50):
    rng = random.Random(1)
    store = Store(":memory:")
    memory = Memory(store, embed=fake_embed, embed_model="fake")
    texts = list({sentence(rng) + f" item{i}" for i in range(n)})  # Unique, so none are skipped as duplicates.

    start = time.perf_counter()
    for text in texts:
        memory.add(text, rng.random() < 0.2)
    add_time = time.perf_counter() - start
    print(f"added {len(texts)} facts in {add_time:.2f}s ({add_time / len(texts) * 1000:.2f} ms each)")

    start = time.perf_counter()
    while True:
        before = store.db.execute("SELECT COUNT(*) FROM facts WHERE vector IS NULL").fetchone()[0]
        if before == 0:
            break
        await memory.embed_new()
    print(f"embedded all facts in {time.perf_counter() - start:.2f}s with a fake 256-dim embedder")

    word_times, meaning_times = [], []
    for _ in range(queries):
        query = sentence(rng)
        t = time.perf_counter()
        await memory.search(query, True)  # Words and meaning together.
        word_times.append(time.perf_counter() - t)
    print(f"search with words and meaning over {n} facts: median {statistics.median(word_times) * 1000:.1f} ms, "
          f"worst {max(word_times) * 1000:.1f} ms over {queries} queries")

    t = time.perf_counter()
    for _ in range(queries):
        await memory.search(sentence(rng), True, talks=True)
    print(f"talks search median: {(time.perf_counter() - t) / queries * 1000:.1f} ms")

    t = time.perf_counter()
    try:
        memory.add("one too many fact", False)
        print("ERROR: no limit at", MAX_MEMORIES)
    except ValueError as error:
        print(f"limit reached as expected after {MAX_MEMORIES} facts: {error}")
    print(f"limit check took {(time.perf_counter() - t) * 1000:.1f} ms")


async def random_operations(steps=3000, seed=7):
    """Random changes, then check the rules that must always hold."""
    rng = random.Random(seed)
    store = Store(":memory:")
    memory = Memory(store)
    errors = 0
    for step in range(steps):
        rows = [row for row, _ in store.db.execute("SELECT id, fact FROM facts").fetchall()]
        op = rng.choice(["add", "add", "replace", "end", "delete", "merge", "forget"])
        try:
            if op == "add" or not rows:
                memory.add(sentence(rng), rng.random() < 0.3)
            elif op == "replace":
                memory.replace(rng.choice(rows), sentence(rng), rng.random() < 0.5)
            elif op == "end":
                memory.end(rng.choice(rows), rng.random() < 0.5)
            elif op == "delete":
                memory.delete(rng.choice(rows), rng.random() < 0.5)
            elif op == "merge" and len(rows) >= 2:
                memory.merge(rng.sample(rows, 2), sentence(rng), False)
            elif op == "forget":
                memory.erase_words(" ".join(rng.sample(WORDS, 2)), True)
        except ValueError:
            pass  # Expected refusals, such as "forget needs two specific words".

        if step % 200 == 0 or step == steps - 1:
            errors += check(store)
    print(f"random operations: {steps} steps, {errors} invariant violations")
    return errors


def check(store):
    db = store.db
    bad = 0
    dangling = db.execute("SELECT COUNT(*) FROM facts WHERE replaced_by IS NOT NULL AND replaced_by NOT IN (SELECT id FROM facts)"
                          ).fetchone()[0]
    bad += dangling
    ended_before_created = db.execute("SELECT COUNT(*) FROM facts WHERE ended IS NOT NULL AND created IS NOT NULL "
                                      "AND ended < created").fetchone()[0]
    bad += ended_before_created
    # The full-text index must match the facts table exactly.
    fts = db.execute("SELECT COUNT(*) FROM facts_words").fetchone()[0]
    total = db.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    bad += abs(fts - total)
    if bad:
        print("  violation: dangling", dangling, "ended<created", ended_before_created, "fts/facts", fts, total)
    return bad


if __name__ == "__main__":
    asyncio.run(scale())
    raise SystemExit(1 if asyncio.run(random_operations()) else 0)
