"""Pin the native Banking BM25 input order without modifying native rankings."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any

from ..protocol import OfficialArenaError

SCHEMA = "agentinputlab.tau3.bank_bm25_corpus_order.v1"
OPTION = "bm25_corpus_order"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PROCESS_CACHE_LOCK = RLock()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _document(path: Path, root: Path) -> tuple[dict[str, str], dict[str, str]]:
    if path.resolve().parent != root or not path.is_file():
        raise OfficialArenaError("Banking corpus document must be a file within the native documents directory")
    raw = path.read_bytes()
    value = json.loads(raw)
    if (not isinstance(value, dict) or not all(isinstance(value.get(k), str) for k in ("id", "title", "content"))
            or not value["id"].strip()):
        raise OfficialArenaError("Banking corpus document requires string id, title and content")
    return (
        {"name": path.name, "id": value["id"], "sha256": _sha256(raw)},
        {"id": value["id"], "title": value["title"], "text": value["content"]},
    )


def freeze_order(documents: Path, output: Path) -> str:
    """Record the input order observed on the original capture host."""
    root = documents.resolve()
    if not root.is_dir():
        raise OfficialArenaError("Banking native documents directory is unavailable")
    rows = [_document(path, root)[0] for path in root.glob("*.json")]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise OfficialArenaError("Banking corpus must contain unique, nonempty document inventory")
    raw = (json.dumps({"schema": SCHEMA, "ordered_documents": rows}, sort_keys=True, indent=2) + "\n").encode()
    with output.open("xb") as handle:
        handle.write(raw)
    return _sha256(raw)


def validate_config(config: Mapping[str, Any]) -> None:
    if OPTION not in config:
        return
    binding = config[OPTION]
    if (
        not isinstance(binding, Mapping)
        or set(binding) != {"path", "sha256"}
        or not isinstance(binding["path"], str)
        or not binding["path"].strip()
        or not _digest(binding["sha256"])
    ):
        raise OfficialArenaError("tau3 bm25_corpus_order must contain path and lowercase SHA-256")
    if config.get("retrieval_config") not in ("bm25", "bm25_grep") or "retriever_override" in config:
        raise OfficialArenaError("tau3 bm25_corpus_order requires native bm25 or bm25_grep without a retriever override")


def read_order(binding: Mapping[str, str], documents: Path) -> list[dict[str, str]]:
    """Bind all native corpus members by name, unique ID and original bytes."""
    try:
        with Path(binding["path"]).open("rb") as handle:
            raw = handle.read(2 * 1024**2 + 1)
        if len(raw) > 2 * 1024**2 or _sha256(raw) != binding["sha256"]:
            raise OfficialArenaError("tau3 BM25 corpus order manifest hash or size differs")
        value = json.loads(raw)
        if (
            not isinstance(value, dict)
            or set(value) != {"schema", "ordered_documents"}
            or value["schema"] != SCHEMA
            or not isinstance(value["ordered_documents"], list)
            or not value["ordered_documents"]
        ):
            raise OfficialArenaError("tau3 BM25 corpus order manifest schema differs")
        rows = value["ordered_documents"]
        for row in rows:
            if (
                not isinstance(row, dict)
                or set(row) != {"name", "id", "sha256"}
                or not isinstance(row["name"], str)
                or not isinstance(row["id"], str)
                or not row["id"].strip()
                or Path(row["name"]).name != row["name"]
                or Path(row["name"]).suffix != ".json"
                or not _digest(row["sha256"])
            ):
                raise OfficialArenaError("tau3 BM25 corpus order entry is invalid")
        names = {row["name"] for row in rows}
        ids = {row["id"] for row in rows}
        root = documents.resolve()
        if (
            not root.is_dir()
            or len(names) != len(ids)
            or len(names) != len(rows)
            or names != {p.name for p in root.glob("*.json")}
        ):
            raise OfficialArenaError("tau3 BM25 corpus order must cover each native document exactly once")
        ordered = []
        for row in rows:
            observed, doc = _document(root / row["name"], root)
            if observed != row:
                raise OfficialArenaError("tau3 BM25 corpus document identity or contents differ")
            ordered.append(doc)
        return ordered
    except (OSError, UnicodeError, ValueError) as exc:
        raise OfficialArenaError("tau3 BM25 corpus order or native documents could not be read") from exc


def _native_documents() -> Path:
    from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DOCUMENTS_DIR

    return Path(KNOWLEDGE_DOCUMENTS_DIR)


def check_available(config: Mapping[str, Any]) -> None:
    if OPTION in config:
        read_order(config[OPTION], _native_documents())


@contextmanager
def bound_native_order(config: Mapping[str, Any], *, expected: object = None) -> Iterator[str | None]:
    """Scope the upstream process cache to one native Banking capture or arm."""
    validate_config(config)
    binding = config.get(OPTION)
    digest = None if binding is None else binding["sha256"]
    if expected is not None and (not _digest(expected) or expected != digest):
        raise OfficialArenaError("tau3 protected BM25 corpus order differs from the supplied manifest")
    # Unbound Banking arms also take this lock so they cannot see a concurrent
    # bound arm's temporary native process cache.
    with _PROCESS_CACHE_LOCK:
        if binding is None:
            yield None
            return
        from tau2.knowledge.embeddings_cache import (
            clear_cached_docs,
            get_cached_docs,
            set_cached_docs,
        )

        ordered = read_order(binding, _native_documents())
        previous = get_cached_docs()
        set_cached_docs(ordered)
        try:
            yield digest
        finally:
            if previous is None:
                clear_cached_docs()
            else:
                set_cached_docs(previous)


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the native Banking BM25 input order on the capture host")
    parser.add_argument("--documents", type=Path, required=True, help="native banking_knowledge/documents directory")
    parser.add_argument("--output", type=Path, required=True, help="new order manifest path (must not already exist)")
    args = parser.parse_args()
    digest = freeze_order(args.documents, args.output)
    print(json.dumps({"path": str(args.output.resolve()), "sha256": digest}))


if __name__ == "__main__":
    main()
