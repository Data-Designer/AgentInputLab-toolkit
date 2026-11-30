"""ACE completion limits at the documented provider adapter boundary."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from workers.ace.driver import CompletionDefaults, WorkerFailure


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_ace_explicit_cap_maps_to_exactly_one_provider_field(field):
    delegate = SimpleNamespace(create=Mock(return_value="response"))
    create = CompletionDefaults(
        delegate, {"seed": 17}, completion_limit_field=field, max_tokens_per_call=512,
    ).create
    assert create(model="fixture", messages=[], max_completion_tokens=256) == "response"
    delegate.create.assert_called_once_with(
        model="fixture", messages=[], extra_body={"seed": 17}, **{field: 256},
    )
    delegate.create.reset_mock()
    assert create(model="fixture", messages=[]) == "response"
    delegate.create.assert_called_once_with(
        model="fixture", messages=[], extra_body={"seed": 17}, **{field: 512},
    )


@pytest.mark.parametrize("limits", [
    {"max_tokens": 513}, {"max_completion_tokens": False},
    {"max_tokens": 0}, {"max_tokens": 512, "max_completion_tokens": 256},
])
def test_ace_invalid_or_conflicting_limit_is_not_forwarded(limits):
    delegate = SimpleNamespace(create=Mock())
    create = CompletionDefaults(
        delegate, {"seed": 17}, completion_limit_field="max_tokens", max_tokens_per_call=512,
    ).create
    with pytest.raises(WorkerFailure):
        create(model="fixture", messages=[], **limits)
    delegate.create.assert_not_called()


def test_ace_unset_opt_in_preserves_existing_completion_field():
    delegate = SimpleNamespace(create=Mock(return_value="response"))
    create = CompletionDefaults(delegate, {"seed": 17}, max_tokens_per_call=512).create
    assert create(model="fixture", messages=[], max_completion_tokens=256) == "response"
    delegate.create.assert_called_once_with(
        model="fixture", messages=[], extra_body={"seed": 17}, max_completion_tokens=256,
    )
