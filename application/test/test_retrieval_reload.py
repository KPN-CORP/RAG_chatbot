import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from modules.retrieval_utils import retry_if_collection_released  # noqa: E402


class FlakySearch:
    """Fails with Milvus' 'collection not loaded' until reload() is called."""

    def __init__(self, error="failed to search: collection not loaded[collection=1]"):
        self.loaded = False
        self.error = error
        self.calls = 0

    def reload(self):
        self.loaded = True

    def __call__(self):
        self.calls += 1
        if not self.loaded:
            raise RuntimeError(f"<MilvusException: (code=101, message={self.error})>")
        return ["doc"]


def test_reloads_released_collection_and_retries():
    search = FlakySearch()
    assert retry_if_collection_released(search, reload=search.reload) == ["doc"]
    assert search.loaded and search.calls == 2


def test_other_errors_are_not_swallowed():
    search = FlakySearch(error="connection refused")
    reloads = []
    with pytest.raises(RuntimeError, match="connection refused"):
        retry_if_collection_released(search, reload=lambda: reloads.append(1))
    assert reloads == []


def test_no_reload_when_search_succeeds():
    search = FlakySearch()
    search.loaded = True
    reloads = []
    assert retry_if_collection_released(search, reload=lambda: reloads.append(1)) == ["doc"]
    assert reloads == [] and search.calls == 1


def test_still_failing_after_reload_raises():
    search = FlakySearch()
    with pytest.raises(RuntimeError, match="not loaded"):
        retry_if_collection_released(search, reload=lambda: None)
    assert search.calls == 2
