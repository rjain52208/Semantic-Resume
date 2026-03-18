from functools import lru_cache

from app.retrieval.search import SearchEngine


@lru_cache(maxsize=1)
def get_search_engine() -> SearchEngine:
    return SearchEngine()

