"""Explicit hosted Banking role binding; the worker must own the transport."""
from contextlib import contextmanager
from contextvars import ContextVar

from ..protocol import OfficialArenaError

LOCK = "hosted_role_transport"
_active_binding: ContextVar[str | None] = ContextVar("tau_banking_hosted_role_binding", default=None)


def binding(config):
    return config.get("locked_dependency_hashes", {}).get(LOCK)


@contextmanager
def activate(config):
    token = _active_binding.set(binding(config))
    try:
        yield
    finally:
        _active_binding.reset(token)


def require_active(config):
    selected = binding(config)
    if selected is not None and _active_binding.get() != selected:
        raise OfficialArenaError("Hosted Banking requires a verified scoped agent/user/judge transport")


@contextmanager
def scorer_scope(config):
    require_active(config)
    if binding(config) is None:
        yield
        return
    from tau2.evaluator import evaluator_nl_assertions as scorer

    defaults = (scorer.DEFAULT_LLM_NL_ASSERTIONS, scorer.DEFAULT_LLM_NL_ASSERTIONS_ARGS)
    try:
        yield
    finally:
        scorer.DEFAULT_LLM_NL_ASSERTIONS, scorer.DEFAULT_LLM_NL_ASSERTIONS_ARGS = defaults
