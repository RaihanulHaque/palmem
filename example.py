"""A short tour of palmem. Run: python3 example.py"""
import asyncio

from palmem import Memory, Store


async def main():
    store = Store(":memory:")          # Use "memory.db" to keep it between runs.
    memory = Memory(store)             # No embedder: word search only. See README for meaning search.

    memory.add("Lives in Rome", private=False)
    row = memory.add("Works at Lumen", private=False)
    memory.add("Lumen is in Berlin", private=False)

    # A fact changes: the old one stays in history.
    rome = memory.facts(True)[0][0]
    memory.replace(rome, "Lives in Oslo", private=False)

    print("Now:")
    for current, _ in memory.facts(False):
        print("  ", memory.told(current, False))

    print("\nSearch 'where do I live':")
    for found in await memory.search("where do I live", False, limit=3):
        print("  ", memory.line(found))

    print("\nFacts linked to 'Works at Lumen':")
    for linked in memory.linked([row], False):
        print("  ", memory.line(linked))


asyncio.run(main())
