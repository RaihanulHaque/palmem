"""palmem: long-term memory for persistent agents, in one SQLite file."""
from .memory import KINDS, SHOW_ALL, Memory, numbers, pack, word_query
from .openrouter import OpenRouterEmbedder
from .store import Store, hide_secrets

__all__ = ["Memory", "Store", "OpenRouterEmbedder", "hide_secrets", "numbers", "pack", "word_query", "KINDS", "SHOW_ALL"]
__version__ = "0.1.1"
