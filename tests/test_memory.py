import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from palmem import Memory, OpenRouterEmbedder, Store, hide_secrets, numbers, word_query

PET_WORDS = ("cat", "dog", "pet", "animal", "companion", "kitten", "puppy")
MONEY_WORDS = ("rent", "salary", "spent", "money", "cost")


def fake_vector(text):
    words = text.lower().split()
    return [float(any(w.startswith(p) for w in words for p in PET_WORDS)),
            float(any(w.startswith(p) for w in words for p in MONEY_WORDS)), 0.1]


async def fake_embed(texts):
    return [fake_vector(t) for t in texts]


async def broken_embed(texts):
    raise ConnectionError("provider down")


class MemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.memory = Memory(self.store)

    def tearDown(self):
        self.store.db.close()

    async def test_repeated_fact_is_not_saved_twice(self):
        first = self.memory.add("Lives in Oslo", False)
        self.assertEqual(self.memory.add("lives in oslo.", False), first)
        self.assertEqual(len(self.memory.facts(True)), 1)

    async def test_secrets_are_removed_before_saving(self):
        row = self.memory.add("my key is sk-abcdefghijklmnopqrstuvwxyz123456", False)
        fact = self.store.db.execute("SELECT fact FROM facts WHERE id=?", (row,)).fetchone()[0]
        self.assertNotIn("sk-abc", fact)
        self.assertIn("(secret removed)", fact)
        self.assertEqual(hide_secrets("token eyJabcdefghij.klmnopqrstuv.wxyzabcdefg"), "token (secret removed)")

    async def test_changed_fact_keeps_the_old_one_as_history(self):
        old = self.memory.add("Lives in Rome", False)
        new = self.memory.replace(old, "Lives in Oslo", False)
        self.assertNotEqual(old, new)
        self.assertEqual([fact for _, fact in self.memory.facts(True)], ["Lives in Oslo"])
        self.assertIn("Before that: Lives in Rome", self.memory.told(new, True))
        self.assertIn("no longer true since", self.memory.line(old))

    async def test_ended_fact_is_not_current_but_stays_in_history(self):
        row = self.memory.add("Works at Lumen", False)
        self.assertTrue(self.memory.end(row, False))
        self.assertEqual(self.memory.facts(True), [])
        self.assertIn("no longer true since", self.memory.line(row))

    async def test_delete_removes_older_versions_too(self):
        old = self.memory.add("Lives in Rome", False)
        new = self.memory.replace(old, "Lives in Oslo", False)
        self.assertTrue(self.memory.delete(new, False))  # Deleting the current fact also forgets its history.
        count = self.store.db.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        self.assertEqual(count, 0)

    async def test_private_facts_are_hidden_from_public_reads(self):
        self.memory.add("Secret plan", True)
        self.memory.add("Lives in Oslo", False)
        self.assertEqual({fact for _, fact in self.memory.facts(False)}, {"Lives in Oslo"})
        self.assertEqual({fact for _, fact in self.memory.facts(True)}, {"Secret plan", "Lives in Oslo"})

    async def test_word_search_finds_facts_without_an_embedder(self):
        self.memory.add("Pays the rent in Oslo", False)
        self.memory.add("Likes jazz", False)
        self.memory.add("Owns a bicycle", False)
        found = await self.memory.search("rent", False)
        self.assertEqual(len(found), 1)
        self.assertIn("rent", self.memory.line(found[0]).lower())

    async def test_numbers_match_in_each_written_form(self):
        self.assertEqual(numbers("spent 15,000 and 1.5"), {"15000", "1.5"})
        self.memory.add("Spent 15000 on rent in May", False)
        found = await self.memory.search("rent 15,000", False)
        self.assertEqual(len(found), 1)

    async def test_meaning_search_finds_related_words(self):
        memory = Memory(self.store, embed=fake_embed, embed_model="fake")
        self.memory.add("Owns a dog named Tom", False)
        self.memory.add("Pays the rent monthly", False)
        await memory.embed_new()
        found = await memory.search("animal companion", False)
        top = self.store.db.execute("SELECT fact FROM facts WHERE id=?", (found[0],)).fetchone()[0]
        self.assertEqual(top, "Owns a dog named Tom")

    async def test_failing_embedder_falls_back_to_word_search(self):
        memory = Memory(self.store, embed=broken_embed, embed_model="broken")
        self.memory.add("Pays the rent in Oslo", False)
        await memory.embed_new()  # Must not raise.
        self.assertEqual(len(await memory.search("rent", False)), 1)
        self.assertGreater(memory.embed_after, 0)  # Waits before trying again.

    async def test_changing_the_embedding_model_clears_old_vectors(self):
        memory = Memory(self.store, embed=fake_embed, embed_model="fake-1")
        self.memory.add("Owns a dog", False)
        await memory.embed_new()
        self.assertIsNotNone(self.store.db.execute("SELECT vector FROM facts").fetchone()[0])
        Memory(self.store, embed=fake_embed, embed_model="fake-2")
        self.assertIsNone(self.store.db.execute("SELECT vector FROM facts").fetchone()[0])

    async def test_following_names_brings_related_facts(self):
        self.memory.add("Tomas works at Lumen", False)
        lumen = self.memory.add("Lumen is in Berlin", False)
        self.memory.add("Likes tea", False)
        tomas = self.memory.facts(True)[0][0]
        self.assertIn(lumen, self.memory.linked([tomas], False))

    async def test_dream_is_all_or_nothing(self):
        row = self.memory.add("Lives in Rome", False)

        dream = SimpleNamespace(changed=[SimpleNamespace(number=row, text="Lives in Oslo")], ended=[],
                                new=[SimpleNamespace(text="Likes tea", kind="fact", core=False)], summary="")
        self.memory.apply_dream(dream, False, 123.0)
        self.assertEqual({fact for _, fact in self.memory.facts(True)}, {"Lives in Oslo", "Likes tea"})

        bad = SimpleNamespace(changed=[SimpleNamespace(number=row, text="Lives in Paris")], ended=[],
                              new=[SimpleNamespace(text="x", kind="fact", core=False)], summary="")
        bad.new = [None]  # Makes the second step fail, after the first change was made.
        with self.assertRaises(Exception):
            self.memory.apply_dream(bad, False, 456.0)
        self.assertNotIn("Lives in Paris", {fact for _, fact in self.memory.facts(True)})

    async def test_merge_refuses_to_lose_a_number(self):
        a = self.memory.add("Rent is 15000", False)
        b = self.memory.add("Bills are 300", False)
        self.assertIsNone(self.memory.merge([a, b], "Rent and bills", False))
        self.assertIsNotNone(self.memory.merge([a, b], "Rent 15000 and bills 300", False))

    async def test_forget_needs_two_specific_words(self):
        with self.assertRaises(ValueError):
            self.memory.erase_words("rent", False)
        self.store.add_message("user", "my rent in Oslo is 15000", False)
        self.assertEqual(self.memory.erase_words("rent Oslo", False), 1)
        self.assertEqual(self.store.db.execute("SELECT content FROM messages").fetchone()[0], "")

    async def test_said_returns_the_users_own_words(self):
        self.store.add_message("user", "I moved to Oslo last year", False)
        self.store.add_message("assistant", "Oslo is nice", False)
        self.assertIn("moved to Oslo", self.memory.said("Oslo", False))
        self.assertNotIn("Oslo is nice", self.memory.said("Oslo", False))

    async def test_context_lists_facts_and_related_past_chats(self):
        self.memory.add("Lives in Oslo", False)
        text = await self.memory.context("where do I live", False)
        self.assertIn("Lives in Oslo", text)

    async def test_common_tokens_are_removed_and_normal_words_stay(self):
        # Built from parts, so that no scanner takes these for real keys.
        for start, rest in (("sk_live" + "_", "a1" * 12), ("rk_test" + "_", "a1" * 12), ("hf" + "_", "aB" * 17),
                            ("AK" + "IA", "A1" * 8), ("AS" + "IA", "A1" * 8), ("glpat" + "-", "a1" * 10),
                            ("npm" + "_", "a1" * 18), ("GOCSPX" + "-", "a1" * 14), ("whsec" + "_", "a1" * 16)):
            self.assertEqual(hide_secrets(f"use {start}{rest} now"), "use (secret removed) now", start)
        for text in ("Asia is large", "npm_install is a step", "ask_live_support about the hf_model", "Pays 15,000 rent"):
            self.assertEqual(hide_secrets(text), text)

    async def test_forget_removes_the_fact_its_history_and_the_messages(self):
        old = self.memory.add("Diagnosed with asthma in Quillburg", True)
        new = self.memory.replace(old, "Asthma from Quillburg is cured", True)
        self.store.add_message("user", "I got asthma in Quillburg", True)
        self.store.add_message("user", "Quillburg is a nice town", True)
        self.assertEqual(self.memory.forget(new, "asthma Quillburg", True), 1)
        self.assertEqual(self.memory.facts(True), [])
        self.assertEqual(self.memory.said("asthma", True), "")
        self.assertIn("nice town", self.memory.said("Quillburg", True))
        self.assertIsNone(self.memory.forget(new, "nice town", True))  # No such fact, so no message is erased.
        self.assertIn("nice town", self.memory.said("Quillburg", True))

    async def test_forget_changes_nothing_when_the_words_are_refused(self):
        row = self.memory.add("Has asthma", True)
        self.store.add_message("user", "I have asthma", True)
        with self.assertRaises(ValueError):
            self.memory.forget(row, "asthma", True)
        self.assertEqual(self.memory.facts(True), [(row, "Has asthma")])
        self.assertIn("asthma", self.memory.said("asthma", True))

    async def test_forgotten_words_are_not_left_in_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "memory.db"
            store = Store(str(path))
            memory = Memory(store)
            for number in range(50):
                memory.add(f"Filler fact {number}", True)
                store.add_message("user", f"Filler message {number}", True)
            row = memory.add("Diagnosed with zanthoma in Quillburg", True)
            store.add_message("user", "I have zanthoma, said Quillburg", True)
            self.assertIn(b"zanthoma", path.read_bytes())
            memory.forget(row, "zanthoma Quillburg", True)
            store.db.close()
            for word in (b"zanthoma", b"anthoma", b"uillburg"):  # The index may share a first letter between words.
                self.assertNotIn(word, path.read_bytes())

    async def test_old_versions_do_not_fill_the_memory(self):
        with mock.patch("palmem.memory.MAX_MEMORIES", 2):
            row = self.memory.add("Weighs 80 kg", False)
            other = self.memory.add("Lives in Oslo", False)
            for weight in range(70, 80):  # Full, but a change takes the place of the old fact.
                row = self.memory.replace(row, f"Weighs {weight} kg", False)
            with self.assertRaises(ValueError):
                self.memory.add("Likes tea", False)
            self.assertIsNotNone(self.memory.merge([row, other], "Lives in Oslo and weighs 79 kg", False))
            self.memory.add("Likes tea", False)

    async def test_search_rests_after_the_embedder_fails(self):
        calls, works = [], True

        async def embed(texts):
            calls.append(texts)
            if not works:
                raise ConnectionError("provider down")
            return await fake_embed(texts)

        memory = Memory(self.store, embed=embed, embed_model="fake")
        memory.add("Owns a dog", False)
        await memory.embed_new()
        works = False
        for _ in range(5):
            self.assertEqual(len(await memory.search("dog", False)), 1)
        self.assertEqual(len(calls), 2)  # One that worked, one that failed, then no more.
        works = True
        memory.embed_after = 0  # The rest is over.
        self.assertEqual(len(await memory.search("animal", False)), 1)

    async def test_very_long_number_does_not_break_search(self):
        self.memory.add("Lives in Oslo", False)
        self.assertEqual(len(await self.memory.search("Oslo " + "9" * 5000, False)), 1)
        self.assertEqual(self.memory.merge([1, 1], "9" * 5000, False), None)

    async def test_long_number_is_still_found_as_written(self):
        self.memory.add("The serial is " + "7" * 40, False)
        self.assertEqual(len(await self.memory.search("7" * 40, False)), 1)

    async def test_word_query_handles_empty_text(self):
        self.assertEqual(word_query("   "), "")


class OpenRouterTests(unittest.IsolatedAsyncioTestCase):
    class FakeResponse:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    class FakeHttp:
        def __init__(self, cost):
            self.calls, self.cost = [], cost

        async def post(self, url, **kwargs):
            self.calls.append((url, kwargs))
            texts = kwargs["json"]["input"]
            data = [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(texts))]
            return OpenRouterTests.FakeResponse({"data": data, "usage": {"cost": self.cost}})

    async def test_embedder_sends_request_and_records_cost(self):
        store = Store(":memory:")
        self.addCleanup(store.db.close)
        http = self.FakeHttp(cost=0.02)
        embedder = OpenRouterEmbedder(http, "key", store=store, daily_usd=0.10)
        vectors = await embedder(["hello"])
        self.assertEqual(len(vectors), 1)
        url, kwargs = http.calls[0]
        self.assertIn("openrouter.ai", url)
        self.assertEqual(kwargs["json"]["provider"], {"data_collection": "deny"})
        self.assertAlmostEqual(store.used("usd"), 0.02)

    async def test_embedder_stops_at_daily_limit(self):
        store = Store(":memory:")
        self.addCleanup(store.db.close)
        store.use("usd", 0.10)
        http = self.FakeHttp(cost=0.02)
        embedder = OpenRouterEmbedder(http, "key", store=store, daily_usd=0.10)
        self.assertIsNone(await embedder(["hello"]))
        self.assertEqual(http.calls, [])


if __name__ == "__main__":
    unittest.main()
