"""Meaning search through OpenRouter's embeddings API, with an optional daily spending limit.

Pass any async HTTP client that has a post() method, such as httpx.AsyncClient. The package does not depend on
httpx itself:

    import httpx
    from palmem import Memory, Store, OpenRouterEmbedder

    store = Store("memory.db")
    embedder = OpenRouterEmbedder(httpx.AsyncClient(), key="sk-or-...", store=store, daily_usd=0.10)
    memory = Memory(store, embed=embedder, embed_model=embedder.model)
"""

EMBED_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_MODEL = "google/gemini-embedding-2"


class OpenRouterEmbedder:
    def __init__(self, http, key, model=DEFAULT_MODEL, dimensions=256, store=None, daily_usd=0.10, deny_data_collection=True):
        """store and daily_usd together stop embedding once a day's spend reaches daily_usd.
        deny_data_collection asks OpenRouter not to keep the text, which is what private memories need."""
        self.http, self.key, self.model, self.dimensions = http, key, model, dimensions
        self.store, self.daily_usd, self.deny = store, daily_usd, deny_data_collection

    async def __call__(self, texts):
        if self.store is not None and self.store.used("usd") >= self.daily_usd:
            return None
        body = {"model": self.model, "input": [text[:2000] for text in texts], "dimensions": self.dimensions}
        if self.deny:
            body["provider"] = {"data_collection": "deny"}
        response = await self.http.post(EMBED_URL, timeout=5, headers={"Authorization": "Bearer " + self.key}, json=body)
        response.raise_for_status()
        data = response.json()
        if self.store is not None:
            self.store.use("usd", float((data.get("usage") or {}).get("cost") or 0.00002))
        return [item["embedding"] for item in sorted(data["data"], key=lambda item: item["index"])]
