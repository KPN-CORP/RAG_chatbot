"""Dependency-free helpers for resilient Milvus retrieval."""

from __future__ import annotations

import logging
from typing import Callable, Optional, TypeVar

T = TypeVar("T")

_default_logger = logging.getLogger(__name__)


def is_collection_not_loaded_error(exc: BaseException) -> bool:
    """True when Milvus rejected a search because the collection is not in memory."""

    return "not loaded" in str(exc).lower()


def retry_if_collection_released(
    search: Callable[[], T],
    *,
    reload: Callable[[], None],
    logger: Optional[logging.Logger] = None,
    log_extra: Optional[dict] = None,
) -> T:
    """Run ``search``; if the collection was released from memory, reload it and retry once.

    The API caches its vector store, which loads the collection only when it is
    built. If the collection is later released from Milvus memory (by another
    client, an admin tool or Milvus itself), every search fails with "collection
    not loaded" until something reloads it — which made IRIS answer "maaf" until
    the next restart/re-ingest.
    """

    try:
        return search()
    except Exception as exc:
        if not is_collection_not_loaded_error(exc):
            raise
        (logger or _default_logger).warning(
            "Milvus collection was not loaded; reloading and retrying search",
            extra=log_extra or {},
        )
        reload()
        return search()
