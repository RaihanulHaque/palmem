"""Long-term memory for an agent: what it knows, how it finds it, and what used to be true.

Nothing is overwritten. When a fact changes, the old one gets an end date and the new one takes its place, so the agent
can answer both "where do I live?" and "where did I live before?".

Search joins two rankings: shared words (SQLite FTS5) and similar meaning (embeddings). If no embedder is given, or it
fails, the word search still works. Then it follows the names in what it found: if a fact says that Tomas works at
Lumen, the facts about Lumen come along too.

The module does no network calls itself. Pass an async function as `embed` to get meaning search, such as
palmem.OpenRouterEmbedder, or any function that returns one list of floats per text."""
import logging
import math
import re
import sqlite3
import time
from array import array
from datetime import datetime

from .store import hide_secrets

log = logging.getLogger("palmem")

MAX_ERASED = 20  # Most messages that one "forget" may erase.
MAX_MEMORIES = 10000  # Current facts. Older versions do not count.
LONGEST_NUMBER = 30  # Digits. Longer ones are only searched as they are written.
SHOW_ALL = 40  # Up to this many facts, all are shown. Above it, the core ones and the best matches are shown.
KINDS = ("person", "preference", "project", "event", "fact")
EMBED_REST = 120  # Seconds to wait before trying embeddings again after a failure.
WORDS_WEIGHT = 0.5  # Compared with 1 for meaning.
LINKED = 10  # Most facts to add by following names.
RARE = 6  # A name in more facts than this says too little about which one is needed.
NOT_NAMES = set("january february march april may june july august september october november december monday tuesday "
                "wednesday thursday friday saturday sunday the project".split())
COLUMNS = {"kind": "TEXT DEFAULT 'fact'", "core": "INTEGER DEFAULT 0", "source": "TEXT DEFAULT 'agent'",
           "created": "REAL", "ended": "REAL", "replaced_by": "INTEGER", "vector": "BLOB",
           "joined": "INTEGER DEFAULT 0"}  # joined: a duplicate, so not something that used to be true.


def same(a, b):
    return a.strip(" .!").lower() == b.strip(" .!").lower()


BANGLA = str.maketrans("\u09e6\u09e7\u09e8\u09e9\u09ea\u09eb\u09ec\u09ed\u09ee\u09ef", "0123456789")


def numbers(text):
    """The numbers in a text, so that 15,000 and 15000 are the same."""
    return {number.replace(",", "") for number in re.findall(r"\d(?:[\d,]*\d)?(?:\.\d+)?", text.translate(BANGLA))}


def split_words(text):
    """Lower case words. Vowel signs count as letters, or Bangla words would be cut into pieces."""
    return "".join(c if c.isalnum() or ord(c) > 767 else " " for c in text.lower()).split()


def word_query(text):
    """An FTS5 query for any of the words. Numbers are tried in each way people write them."""
    words = [word for word in split_words(text) if len(word) > 1]
    for number in numbers(text):
        whole = number.split(".")[0]
        if len(whole) > LONGEST_NUMBER:
            words.append(number)
            continue
        thousands = f"{int(whole):,}"
        lakhs = re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", whole[:-3]) + "," + whole[-3:] if len(whole) > 3 else whole
        words += [number, *(style.replace(",", " ") for style in (thousands, lakhs))]
    return " OR ".join(f'"{word}"' for word in dict.fromkeys(words))


def pack(vector):
    size = math.sqrt(math.sumprod(vector, vector)) or 1
    return array("f", (x / size for x in vector)).tobytes()


class Memory:
    def __init__(self, store, embed=None, embed_model="none"):
        """embed: async function(list of texts) -> list of vectors, or None. embed_model names it, so that vectors from
        a different model are never compared with new ones."""
        self.store, self.db = store, store.db
        self.embed_fn, self.embed_after = embed, 0
        have = {row[1] for row in self.db.execute("PRAGMA table_info(facts)")}
        for name, kind in COLUMNS.items():
            if name not in have:
                self.db.execute(f"ALTER TABLE facts ADD COLUMN {name} {kind}")
        self.db.execute("UPDATE facts SET created=? WHERE created IS NULL", (time.time(),))
        # Vowel signs (Mn, Mc) count as letters, or Bangla words would be cut into pieces.
        self.db.executescript("""
            CREATE VIRTUAL TABLE IF NOT EXISTS facts_words USING fts5(fact, content='facts', content_rowid='id',
                tokenize="porter unicode61 categories 'L* N* Co Mn Mc'");
            CREATE TRIGGER IF NOT EXISTS facts_added AFTER INSERT ON facts BEGIN
                INSERT INTO facts_words(rowid, fact) VALUES (new.id, new.fact); END;
            CREATE TRIGGER IF NOT EXISTS facts_removed AFTER DELETE ON facts BEGIN
                INSERT INTO facts_words(facts_words, rowid, fact) VALUES ('delete', old.id, old.fact); END;
            INSERT INTO facts_words(facts_words) VALUES ('rebuild');
            CREATE VIRTUAL TABLE IF NOT EXISTS messages_words USING fts5(content, content='messages', content_rowid='id',
                tokenize="porter unicode61 categories 'L* N* Co Mn Mc'");
            CREATE TRIGGER IF NOT EXISTS messages_added AFTER INSERT ON messages BEGIN
                INSERT INTO messages_words(rowid, content) VALUES (new.id, new.content); END;
            CREATE TRIGGER IF NOT EXISTS messages_changed AFTER UPDATE OF content ON messages BEGIN
                INSERT INTO messages_words(messages_words, rowid, content) VALUES ('delete', old.id, old.content);
                INSERT INTO messages_words(rowid, content) VALUES (new.id, new.content); END;
            INSERT INTO messages_words(messages_words) VALUES ('rebuild');""")
        if sqlite3.sqlite_version_info >= (3, 42):  # Forgotten words leave the search index at once, not some day later.
            for index in ("facts_words", "messages_words"):
                self.db.execute(f"INSERT INTO {index}({index}, rank) VALUES ('secure-delete', 1)")
        if store.get("embed_model") != embed_model:  # Vectors from different models cannot be compared.
            self.db.execute("UPDATE facts SET vector=NULL")
            store.set("embed_model", embed_model)

    # Writing
    def add(self, text, private, kind="fact", core=False, source="agent"):
        """Saves one memory and returns its number. A repeated fact returns the number it already has."""
        return self._save(text, private, kind, core, source)

    def _save(self, text, private, kind, core, source, instead=False):
        """instead: the new fact takes the place of a current one, so it fits even when the memory is full."""
        text = " ".join(hide_secrets(text).split())[:1000 if kind == "talk" else 400]
        if not text:
            raise ValueError("there is nothing to save")
        for row, saved in self.db.execute("SELECT id, fact FROM facts WHERE ended IS NULL AND private<=?", (private,)):
            if same(saved, text):
                return row
        if not instead and self.db.execute("SELECT COUNT(*) FROM facts WHERE ended IS NULL").fetchone()[0] >= MAX_MEMORIES:
            raise ValueError("memory is full, forget something first")
        return self.db.execute("INSERT INTO facts (fact, private, kind, core, source, created) VALUES (?,?,?,?,?,?)",
                               (text, private, kind, core, source, time.time())).lastrowid

    def replace(self, row, text, private, source="agent", exact=False):
        """The fact changed. Keeps the old one as history. Returns the new number, or None if there is no such fact."""
        old = self.db.execute(f"SELECT kind, core FROM facts WHERE id=? AND ended IS NULL AND private{'=' if exact else '<='}?",
                              (row, private)).fetchone()
        if old is None:
            return None
        new = self._save(text, private, *old, source, instead=True)
        if new != row:
            self.db.execute("UPDATE facts SET ended=?, replaced_by=? WHERE id=?", (time.time(), new, row))
        return new

    def end(self, row, private):
        """No longer true, and nothing replaces it."""
        return self.db.execute("UPDATE facts SET ended=? WHERE id=? AND ended IS NULL AND private=?",
                               (time.time(), row, private)).rowcount > 0

    def delete(self, row, private):
        """Deletes a fact together with its older versions. Chat messages that mention it stay: use forget() for both."""
        if not self.db.execute("SELECT 1 FROM facts WHERE id=? AND private<=?", (row, private)).fetchone():
            return False
        gone = self.db.execute("WITH RECURSIVE chain(id) AS (SELECT ? UNION SELECT facts.id FROM facts JOIN chain "
                               "ON facts.replaced_by=chain.id) DELETE FROM facts WHERE id IN chain RETURNING fact", (row,)).fetchall()
        self.erase_notes(lambda line: any(fact.lower() in line.lower() for fact, in gone), private)
        return True

    def forget(self, row, words, private):
        """Deletes a fact, its older versions, and the past messages that contain all of these words. All or nothing.

        Give two or three words that together appear only in messages about it. Returns how many messages were erased,
        or None if there is no such fact. Raises ValueError if the words are too few or match too many messages."""
        self.db.execute("BEGIN")
        try:
            erased = self.erase_words(words, private) if self.delete(row, private) else None
            self.db.execute("COMMIT")
            return erased
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def erase_notes(self, gone, private):
        """Removes the lines of the dream diary for which gone(line) is true."""
        for row, text in self.db.execute("SELECT id, text FROM dreams WHERE private<=?", (private,)).fetchall():
            kept = "\n".join(line for line in text.split("\n") if not gone(line))
            if not kept:
                self.db.execute("DELETE FROM dreams WHERE id=?", (row,))
            elif kept != text:
                self.db.execute("UPDATE dreams SET text=? WHERE id=?", (kept, row))

    def apply_dream(self, dream, private, last):
        """Saves what a dream learned, all or nothing. It can only change facts with the same privacy.

        dream needs: changed (items with number and text), ended (numbers), new (items with text, kind, core),
        and summary (text). last is stored so the caller knows when the dream ran."""
        self.db.execute("BEGIN")
        try:
            for change in dream.changed[:10]:
                self.replace(change.number, change.text, private, "dream", exact=True)
            for row in dream.ended[:10]:
                self.end(row, private)
            for fact in dream.new[:40]:
                self.add(fact.text, private, fact.kind, fact.core, "dream")
            if dream.summary.strip():
                self.add(dream.summary, private, "talk", source="dream")
            self.store.set(f"dreamed_{int(private)}", last)
            self.note([f"New: {fact.text}" for fact in dream.new] + [f"Changed: {change.text}" for change in dream.changed],
                      private)
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def merge(self, rows, text, private, source="dream"):
        """Joins facts that say the same. Refuses if any number would be lost or invented. The old ones stay as history."""
        old = [self.db.execute("SELECT fact FROM facts WHERE id=? AND ended IS NULL AND private=? AND kind!='talk'",
                               (row, private)).fetchone() for row in dict.fromkeys(rows)]
        if len(old) < 2 or None in old or numbers(text) != numbers(" ".join(fact for fact, in old)):
            return None
        core = any(self.db.execute("SELECT core FROM facts WHERE id=?", (row,)).fetchone()[0] for row in rows)
        kind = self.db.execute("SELECT kind FROM facts WHERE id=?", (rows[0],)).fetchone()[0]
        new = self._save(text, private, kind, core, source, instead=True)
        for row in rows:
            if row != new:
                self.db.execute("UPDATE facts SET ended=?, replaced_by=?, joined=1 WHERE id=?", (time.time(), new, row))
        return new

    def note(self, lines, private):
        """The dream diary: what changed and when."""
        if lines:
            self.db.execute("INSERT INTO dreams (at, text, private) VALUES (?,?,?)", (time.time(), "\n".join(lines), private))

    def diary(self, private, limit=5):
        rows = self.db.execute("SELECT at, text FROM dreams WHERE private<=? ORDER BY id DESC LIMIT ?", (private, limit))
        return "\n\n".join(f"{datetime.fromtimestamp(at, self.store.tz):%a %Y-%m-%d %H:%M}\n{text}" for at, text in rows)

    def erase_words(self, words, private):
        """Blanks past messages and chat summaries that contain all of these words, for when the user says forget it."""
        words = {word for word in split_words(words) if len(word) > 2}
        if len(words) < 2:
            raise ValueError("give at least two specific words")
        query = " ".join(f'"{word}"' for word in words)
        found = self.db.execute("SELECT COUNT(*) FROM messages_words WHERE messages_words MATCH ?", (query,)).fetchone()[0]
        if found > MAX_ERASED:
            raise ValueError(f"those words match {found} messages, so use more specific ones")
        self.db.execute("DELETE FROM facts WHERE kind='talk' AND private<=? AND id IN (SELECT rowid FROM facts_words "
                        "WHERE facts_words MATCH ?)", (private, query))
        rows = self.db.execute("SELECT id FROM messages JOIN messages_words ON messages.id=messages_words.rowid "
                               "WHERE messages_words MATCH ? AND private<=?", (query, private)).fetchall()
        self.erase_notes(lambda line: words <= set(split_words(line)), private)
        shown = [(row,) for row, text in self.db.execute("SELECT id, text FROM talk") if words <= set(split_words(text))]
        self.db.executemany("DELETE FROM talk WHERE id=?", shown)
        self.db.executemany("UPDATE messages SET content='' WHERE id=?", rows)  # Kept as a row, so numbers are not reused.
        return len(rows)

    # Reading
    def said(self, query, private, limit=5):
        """The user's own words from any earlier chat. A safety net for what a dream missed."""
        words = word_query(query)
        rows = self.db.execute(
            "SELECT messages.content, messages.at FROM messages_words JOIN messages ON messages.id=messages_words.rowid "
            "WHERE messages_words MATCH ? AND role='user' AND private<=? AND messages.content NOT LIKE '[%' "
            "ORDER BY messages_words.rank LIMIT ?", (words, private, limit)).fetchall() if words else []
        return "\n".join(f"- {f'{datetime.fromtimestamp(at, self.store.tz):%Y-%m-%d}' if at else 'earlier'}: "
                         f"{text[:1500]}" for text, at in rows)

    def facts(self, private, core=False):
        return self.db.execute("SELECT id, fact FROM facts WHERE ended IS NULL AND kind!='talk' AND private<=? "
                               "AND core>=? ORDER BY core DESC, id", (private, core)).fetchall()

    def line(self, row):
        fact, created, ended = self.db.execute("SELECT fact, created, ended FROM facts WHERE id=?", (row,)).fetchone()
        day = lambda moment: f"{datetime.fromtimestamp(moment, self.store.tz):%Y-%m-%d}"
        return f"{row}. {fact} (saved {day(created)}{', no longer true since ' + day(ended) if ended else ''})"

    def told(self, row, private):
        """The fact as the agent sees it, with what was true before it changed."""
        before = [f"{fact.rstrip('.')} (until {datetime.fromtimestamp(ended, self.store.tz):%Y-%m-%d})" for fact, ended in
                  self.db.execute("SELECT fact, ended FROM facts WHERE replaced_by=? AND NOT joined AND private<=? "
                                  "ORDER BY ended DESC LIMIT 2", (row, private))]
        return self.line(row) + (f" Before that: {'; '.join(before)}." if before else "")

    def linked(self, rows, private):
        """Facts that share a rare name with these, closest first. Follows names twice, so A to B to C is found."""
        found, new = [], list(rows)
        for _ in range(2):
            names = dict.fromkeys(name for row in new for name in re.findall(
                r"\b[^\W\d_a-z]\w{2,}", self.db.execute("SELECT fact FROM facts WHERE id=?", (row,)).fetchone()[0])
                if name.lower() not in NOT_NAMES)
            new = []
            for name in names:
                about = [row for row, in self.db.execute(
                    "SELECT facts.id FROM facts_words JOIN facts ON facts.id=facts_words.rowid WHERE facts_words MATCH ? "
                    "AND ended IS NULL AND kind!='talk' AND private<=? LIMIT ?", (f'"{name}"', private, RARE + 1))]
                if len(about) <= RARE:
                    new += [row for row in about if row not in rows and row not in found and row not in new]
            found += new
        return found[:LINKED]

    async def search(self, query, private, limit=12, talks=False, past=False):
        """Numbers of the best matches. talks searches past conversations instead of facts. past includes old facts."""
        if not query.strip():
            return []
        where = f"private<=? AND kind{'=' if talks else '!='}'talk'{'' if past else ' AND ended IS NULL'}"
        words = word_query(query)
        by_words = [row for row, in self.db.execute(
            f"SELECT facts.id FROM facts_words JOIN facts ON facts.id=facts_words.rowid WHERE facts_words MATCH ? "
            f"AND {where} ORDER BY facts_words.rank LIMIT 30", (words, private))] if words else []
        by_meaning = []
        vectors = self.db.execute(f"SELECT id, vector FROM facts WHERE vector IS NOT NULL AND {where}", (private,)).fetchall()
        if vectors and (found := await self.embed([query])):
            wanted = array("f", found[0])
            scored = sorted(((math.sumprod(wanted, array("f", vector)), row) for row, vector in vectors), reverse=True)
            by_meaning = [row for _, row in scored[:30]]
        scores = {}  # A place near the top of either list counts most.
        for ranking, weight in ((by_words, WORDS_WEIGHT), (by_meaning, 1)):
            for place, row in enumerate(ranking):
                scores[row] = scores.get(row, 0) + weight / (10 + place)
        return sorted(scores, key=scores.get, reverse=True)[:limit]

    async def context(self, query, private):
        """Text to put in a prompt for this message."""
        facts = [row for row, _ in self.facts(private)]
        if len(facts) > SHOW_ALL:
            core = [row for row, _ in self.facts(private, core=True)][:20]
            best = await self.search(query, private)
            facts = list(dict.fromkeys(core + best + self.linked(best[:6], private)))
        talks = await self.search(query, private, 3, talks=True)
        text = "\n".join(self.told(row, private) for row in facts) or "Nothing yet."
        if talks:
            text += "\n\nEarlier conversations that may be related:\n" + "\n".join(map(self.line, talks))
        return text

    # Embeddings
    async def embed(self, texts):
        """Packed vectors, or None if there is no embedder or it is unavailable right now."""
        if self.embed_fn is None or time.time() < self.embed_after:
            return None
        try:
            vectors = await self.embed_fn(texts)
            if vectors is not None and len(vectors) == len(texts):
                return [pack(vector) for vector in vectors]
        except Exception as error:  # Any failure just means word search only for now.
            log.warning("embedding failed, using word search for %s seconds: %s", EMBED_REST, type(error).__name__)
        self.embed_after = time.time() + EMBED_REST  # Or every search would wait for a service that is down.
        return None

    async def embed_new(self):
        """Embeds facts that do not have a vector yet. Call it now and then, for example after each add."""
        rows = self.db.execute("SELECT id, fact FROM facts WHERE vector IS NULL LIMIT 50").fetchall()
        vectors = await self.embed([fact for _, fact in rows]) if rows else None
        if vectors:
            self.db.executemany("UPDATE facts SET vector=? WHERE id=?",
                                [(vector, row) for (row, _), vector in zip(rows, vectors)])
