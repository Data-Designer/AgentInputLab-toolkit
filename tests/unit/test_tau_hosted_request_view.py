"""Run using the preceding module bundled at the private candidate boundary."""
from dataclasses import dataclass, replace

import pytest

from workers.official_arenas.providers._tau_hosted_request_view import model_messages

TIME = "\n\n[Timing: retrieval=17ms, reranking=8ms, total=25ms]"


@dataclass(frozen=True)
class Call:
    id: str
    name: str


@dataclass(frozen=True)
class Message:
    role: str
    id: str = ""
    content: str = ""
    requestor: str = "assistant"
    error: bool = False
    tool_calls: tuple = ()

    def model_copy(self, *, update):
        return replace(self, **update)


@pytest.mark.parametrize("name", ["KB_search", "KB_search_bm25", "KB_search_dense"])
def test_attested_bank_result_only_removes_trailing_clock(name):
    request = Message("assistant", tool_calls=(Call("t", name),))
    text = "Doc: 001; score 1.123; original inner example" + TIME + "\nEnd."
    result = Message("tool", id="t", content=text + TIME)
    normalized = model_messages([request, result])
    assert normalized == [request, replace(result, content=text)]
    assert normalized[0] is request and normalized[1] is not result
    assert result.content == text + TIME


@pytest.mark.parametrize(
    "name,role,ident,by,error,extra",
    [
        ("KB_search", "user", "t", "assistant", False, ""),
        ("KB_search", "tool", "unpaired", "assistant", False, ""),
        ("KB_search", "tool", "t", "user", False, ""),
        ("KB_search", "tool", "t", "assistant", True, ""),
        ("KB_search", "tool", "t", "assistant", False, "\nOther text"),
        ("get_bank_details", "tool", "t", "assistant", False, ""),
    ],
)
def test_unrelated_errors_users_and_mismatches_are_untouched(name, role, ident, by, error, extra):
    request = Message("assistant", tool_calls=(Call("t", name),))
    response = Message(role, id=ident, content="Result" + TIME + extra, requestor=by, error=error)
    assert model_messages([request, response])[1] is response


def test_repeated_tool_identifier_stays_ambiguous():
    request = Message("assistant", tool_calls=(Call("t", "KB_search"), Call("t", "KB_search")))
    response = Message("tool", id="t", content="Report" + TIME)
    assert model_messages([request, response])[1] is response


def test_empty_search_result_preserves_the_notice():
    request = Message("assistant", tool_calls=(Call("t", "KB_search"),))
    response = Message("tool", id="t", content="No relevant documents found.\n\n[Timing: retrieval=1ms, total=1ms]")
    assert model_messages([request, response])[1].content == "No relevant documents found."
