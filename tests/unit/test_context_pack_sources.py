"""A context pack can serve the source behind a memory within its section budget."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from server.memory.api.models_context import ContextPackInput
from server.memory.app.search import payload
from tests.unit.test_context_pack_session_reads import _install, _pack


def test_source_options_reach_the_memory_search(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _install(monkeypatch)
    _pack(memory_bodies="source", source_span_chars=300)
    assert seen[0].bodies == "source"
    assert seen[0].source_span_chars == 300


def test_default_pack_keeps_full_memory_bodies(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _install(monkeypatch)
    _pack()
    assert seen[0].bodies == "full" and seen[0].source_span_chars == 0


@pytest.mark.parametrize("chars", [-1, 20001])
def test_source_span_has_the_search_bounds(chars: int) -> None:
    with pytest.raises(ValidationError):
        ContextPackInput(org="o", namespace="ns", agent="a", source_span_chars=chars)


def test_pack_serves_source_and_scoped_evidence_call(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch)
    import server.memory.app.search as search

    original = search.handle_memory_search

    async def passages(hits, input):
        from server.memory.app.search.named_memories import memory_name

        return {
            memory_name(h, input.namespace): payload._Passage(
                "e1", "Run deploy --dry-run first.", (0, 26)
            )
            for h in hits
        }

    async def with_sources(input):
        result = await original(input)
        for hit in result.results:
            hit._row_identity = ("writer", "u1", "s-a")
        await payload._expand_source_bodies(result.results, input)
        return result

    monkeypatch.setattr(payload, "_source_passages", passages)
    monkeypatch.setattr(search, "handle_memory_search", with_sources)
    result = _pack(memory_bodies="source", source_span_chars=300)
    text = result.sections["memories"]
    assert "Run deploy --dry-run first." in text
    assert "memory.evidence(" in text and "s-a" in text and "writer" in text
    assert result.section_meta["memories"]["char_count"] <= 3000


@pytest.mark.parametrize("labelled", [False, True])
async def test_startup_source_bodies_reuse_scoped_reader(
    monkeypatch: pytest.MonkeyPatch, labelled: bool
) -> None:
    from types import SimpleNamespace as NS

    from server.core.naming import shadow_of
    from server.memory.app.context_pack import _startup_source_bodies
    from server.memory.app.search.named_memories import memory_name

    stored = shadow_of("ns") if labelled else "ns"
    hit = NS(
        memory_key="deploy",
        row=NS(value="Deploy safely.", namespace=stored),
        _row_identity=("writer", "u", "earlier"),
    )

    async def passages(hits, input):
        assert memory_name(hit, input.namespace)[0] == stored
        assert input.session_id is None, (
            "the reading session must not hide an earlier session's sources"
        )
        return {
            memory_name(hit, input.namespace): payload._Passage("e1", "Deploy --dry-run.", (0, 16))
        }

    monkeypatch.setattr(payload, "_source_passages", passages)
    await _startup_source_bodies(
        ContextPackInput(
            org="o", namespace="ns", agent="a", session_id="reader", memory_bodies="source"
        ),
        [hit],
        300,
    )
    assert hit.content_excerpt == "Deploy --dry-run."
    assert "earlier" in hit._source_evidence_read


@pytest.mark.parametrize("available", [False, True])
async def test_source_capsule_and_missing_evidence(
    monkeypatch: pytest.MonkeyPatch, available: bool
) -> None:
    from types import SimpleNamespace as NS

    from server.memory.app.context_pack import _startup_source_bodies
    from server.memory.app.search.named_memories import memory_name

    text = "x" * 300 + " deploy --dry-run " + "y" * 300
    hit = NS(memory_key="deploy", row=NS(value="Deploy safely."), _row_identity=("a", "-", "-"))

    async def passages(hits, input):
        return (
            {memory_name(hit, input.namespace): payload._Passage("e1", text, (300, 317))}
            if available
            else {}
        )

    monkeypatch.setattr(payload, "_source_passages", passages)
    await _startup_source_bodies(
        ContextPackInput(
            org="o", namespace="ns", agent="a", memory_bodies="source", source_span_chars=40
        ),
        [hit],
        200,
    )
    if available:
        assert len(hit.content_excerpt) == 40 and "--dry-run" in hit.content_excerpt
        assert "memory.evidence(" in hit._source_evidence_read
    else:
        assert hit.content_excerpt == "Deploy safely."
        assert not getattr(hit, "_source_evidence_read", "")
