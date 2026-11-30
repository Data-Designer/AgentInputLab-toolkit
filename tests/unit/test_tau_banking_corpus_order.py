from __future__ import annotations

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from agentinputlab import ExecutionBudget, RunConfig
from agentinputlab.arena_configuration import NativeArenaConfig
from agentinputlab.contracts import ValidationError
from agentinputlab.tau_capture_bundle import _semantic
from workers.official_arenas.protocol import OfficialArenaError
from workers.official_arenas.providers import _tau_banking_corpus_order as order
from workers.official_arenas.providers.tau3 import Tau3Provider


@pytest.fixture
def manifest(tmp_path):
    docs = tmp_path / "documents"
    docs.mkdir()
    for key in ("b", "a"):
        (docs / f"{key}.json").write_text(json.dumps({"id": key, "title": key, "content": "identical query tokens"}))
    path = tmp_path / "order.json"
    digest = order.freeze_order(docs, path)
    binding = {"path": str(path), "sha256": digest}
    assert (
        json.loads(path.read_bytes())["ordered_documents"]
        == [
            {"name": p.name, "id": p.stem, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in docs.glob("*.json")
        ]
    )
    return docs, path, binding


@pytest.fixture
def native_cache(monkeypatch, manifest):
    state = SimpleNamespace(docs=None)
    monkeypatch.setitem(
        sys.modules, "tau2.knowledge.embeddings_cache",
        SimpleNamespace(
            get_cached_docs=lambda: state.docs,
            set_cached_docs=lambda value: setattr(state, "docs", value),
            clear_cached_docs=lambda: setattr(state, "docs", None),
        ),
    )
    monkeypatch.setattr(order, "_native_documents", lambda: manifest[0])
    return state


def test_freeze_is_exact_and_never_overwrites_existing_file(manifest):
    docs, path, binding = manifest
    originals = [x["id"] for x in json.loads(path.read_bytes())["ordered_documents"]]
    assert [x["id"] for x in order.read_order(binding, docs)] == originals
    with pytest.raises(FileExistsError):
        order.freeze_order(docs, path)


@pytest.mark.parametrize("change", ["add", "remove", "bytes", "manifest"])
def test_content_or_inventory_changes_fail_closed(manifest, change):
    docs, path, binding = manifest
    if change == "add":
        (docs / "c.json").write_text("{}")
    elif change == "remove":
        (docs / "a.json").unlink()
    elif change == "bytes":
        (docs / "a.json").write_text((docs / "a.json").read_text() + " ")
    else:
        path.write_text(path.read_text() + " ")
    with pytest.raises(OfficialArenaError, match="corpus"):
        order.read_order(binding, docs)


@pytest.mark.parametrize("previous", [None, [{"id": "unrelated previous cache"}]])
def test_bound_order_is_scoped_and_restores_cache_after_failure(manifest, native_cache, previous):
    docs, _, binding = manifest
    conf = {"retrieval_config": "bm25", order.OPTION: binding}
    frozen = order.read_order(binding, docs)
    native_cache.docs = previous
    with pytest.raises(RuntimeError, match="simulated arm failure"), order.bound_native_order(conf) as digest:
        assert native_cache.docs == frozen
        assert digest == binding["sha256"]
        raise RuntimeError("simulated arm failure")
    assert native_cache.docs is previous


@pytest.mark.parametrize("retrieval", ["dense", "bm25_reranker", "bm25_reranker_grep"])
def test_unsupported_retriever_cannot_claim_manifest_binding(manifest, retrieval):
    with pytest.raises(OfficialArenaError, match="requires native bm25"):
        order.validate_config({"retrieval_config": retrieval, order.OPTION: manifest[2]})
    with pytest.raises(OfficialArenaError, match="retriever override"):
        order.validate_config({"retrieval_config": "bm25", "retriever_override": {}, order.OPTION: manifest[2]})


def test_capture_and_arm_reuse_manifest_and_guard_against_omission(monkeypatch, manifest, native_cache, tmp_path):
    docs, _, binding = manifest
    conf = {"retrieval_config": "bm25", order.OPTION: binding}
    frozen = order.read_order(binding, docs)
    monkeypatch.setattr(Tau3Provider, "_validate_config", lambda _, c: c)

    def capture(self, parsed, *, output_root):
        assert native_cache.docs == frozen
        return ({"protected": {"prior": "unchanged"}},)

    def arm(self, parsed, **kwargs):
        assert native_cache.docs == frozen
        return "native arm result"

    monkeypatch.setattr(Tau3Provider, "_capture", capture)
    monkeypatch.setattr(Tau3Provider, "_run_arm", arm)
    provider = Tau3Provider()
    row, = provider.capture(conf, output_root=tmp_path)
    assert row["protected"] == {"prior": "unchanged", "bm25_corpus_order_sha256": binding["sha256"]}
    kw = {"replay_record": row, "seed": 17, "role": "baseline", "arm_payload": {}, "work_dir": tmp_path}
    assert provider.run_arm(conf, **kw) == "native arm result"
    for config in ({}, conf | {order.OPTION: binding | {"sha256": "0" * 64}}):
        with pytest.raises(OfficialArenaError, match="protected BM25"):
            provider.run_arm(config, **kw)
    assert native_cache.docs is None


def test_arena_json_resolves_relative_file_and_binds_digest(manifest, tmp_path):
    _, path, binding = manifest
    scorer = tmp_path / "checkout" / "src/tau2/evaluator/evaluator.py"
    scorer.parent.mkdir(parents=True)
    scorer.write_text("fixture")
    backend = {"model_id": "fixture", "base_url": "http://127.0.0.1:1/v1",
               "api_key_env": "FIXTURE_KEY", "deployment_identity": {"revision": "a" * 64}}
    arena = tmp_path / "arena.json"
    value = dict(arena="tau_banking", checkout="checkout", environment_backend=backend,
                 parameters={order.OPTION: binding | {"path": path.name}})
    arena.write_text(json.dumps(value))
    native = NativeArenaConfig.from_file(arena)
    run = RunConfig("baseline.no_op", backend=backend, seed=17, budget=ExecutionBudget(max_context_tokens=262144))
    config = native.provider_config(run)
    assert config[order.OPTION] == binding
    assert config["locked_dependency_hashes"][order.OPTION] == binding["sha256"]
    assert _semantic(config) == _semantic(config | {order.OPTION: binding | {"path": "/another/site/order.json"}})
    with pytest.raises(ValidationError, match="BM25 corpus order"):
        _semantic(config | {order.OPTION: binding | {"sha256": "0" * 64}})
    arena.write_text(json.dumps(value | {"arena": "tau_retail"}))
    with pytest.raises(ValidationError, match="bm25_corpus_order"):
        NativeArenaConfig.from_file(arena)
