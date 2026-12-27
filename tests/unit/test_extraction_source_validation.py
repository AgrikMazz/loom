"""Strict extraction refuses missing or malformed citations before repairing them."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from server.llm.client import LLMResult
from server.memory.app.extract import ExtractionError, extract_from_messages


@pytest.mark.parametrize(
    "indices", [[0], None, [], [-1], [1], [True], [0.5], ["0"], [0, 99], [0, 0, 0, 99]]
)
async def test_strict_extraction_requires_valid_model_indices(
    monkeypatch: pytest.MonkeyPatch, indices: Any
) -> None:
    fact = {"key": "deploy_days", "value": "Deploy on Tuesdays only."}
    if indices is not None:
        fact["source_message_indices"] = indices

    async def complete(**_: Any) -> LLMResult:
        return LLMResult(
            text=json.dumps({"facts": [fact]}),
            tokens_in=10,
            tokens_out=10,
            provider="fake",
            model="fake",
        )

    monkeypatch.setattr(
        "server.memory.app.extract.extract._extractor_client",
        lambda **_: SimpleNamespace(complete=complete),
    )

    async def extract():
        return await extract_from_messages(
            [{"role": "user", "content": "Deploy on Tuesdays only."}],
            operator_policy="",
            judge=False,
            coverage_sweep=False,
            strict_source_indices=True,
        )

    if indices == [0] and type(indices[0]) is int:
        facts = (await extract()).facts
        assert len(facts) == 1
        assert facts[0].source_message_indices == [0]
        assert not facts[0].source_indices_invalid
        assert not facts[0].source_indices_repaired
    else:
        with pytest.raises(ExtractionError, match="source_message_indices"):
            await extract()


def test_valid_model_indices_pass_and_repair_remains_lexical() -> None:
    from server.memory.app.extract.enrich import _repair
    from server.memory.app.extract.evidence import SCOPE_LEXICAL, _scoped_evidence_refs
    from server.memory.app.extract.parse import _parse_fact_list, validate_source_indices

    messages = [{"role": "user", "content": "The billing deployment needs a dry run first."}]
    facts = _parse_fact_list(
        json.dumps(
            {
                "facts": [
                    {
                        "key": "deploy",
                        "value": messages[0]["content"],
                        "source_message_indices": [0],
                    }
                ]
            }
        ),
        source_message_count=1,
    )
    validate_source_indices(facts, 1)
    uncited = facts[0].__class__(memory_key="deploy", value=messages[0]["content"])
    [repaired] = _repair([uncited], messages)
    assert repaired.source_indices_repaired
    _, scopes = _scoped_evidence_refs(
        messages,
        [
            {
                "key": "deploy",
                "value": repaired.value,
                "source_message_indices": repaired.source_message_indices,
                "source_indices_repaired": repaired.source_indices_repaired,
            }
        ],
        ["e1"],
    )
    assert scopes == {"deploy": SCOPE_LEXICAL}


@pytest.mark.parametrize("raw_index", [True, 0.5])
async def test_default_extraction_repairs_malformed_indices_as_lexical(
    monkeypatch: pytest.MonkeyPatch, raw_index: Any
) -> None:
    from server.memory.app.extract import enrich
    from server.memory.app.extract.evidence import _scoped_evidence_refs
    from server.memory.app.extract.handler import _link_written_memories_to_evidence
    from server.memory.app.extract.parse import _parse_fact_list

    messages = [
        {"role": "user", "content": "Use red."},
        {"role": "user", "content": "Use blue."},
    ]
    facts = _parse_fact_list(
        json.dumps(
            {
                "facts": [
                    {
                        "key": "color",
                        "value": "Use red.",
                        "entities": ["red"],
                        "source_message_indices": [raw_index],
                    }
                ]
            }
        ),
        source_message_count=len(messages),
    )
    assert facts[0].source_message_indices == []
    assert facts[0].source_indices_invalid

    [repaired] = enrich._repair(facts, messages)
    refs, scopes = _scoped_evidence_refs(
        messages,
        [
            {
                "key": repaired.memory_key,
                "value": repaired.value,
                "entities": repaired.entities,
                "source_message_indices": repaired.source_message_indices,
                "source_indices_repaired": repaired.source_indices_repaired,
            }
        ],
        ["e-red", "e-blue"],
    )
    assert [ref[0] for ref in refs["color"]] == ["e-red"]
    assert scopes == {"color": "lexical"}

    async def written_links(_ch: Any, _input: Any, _keys: list[str]) -> list[tuple[str, str]]:
        return [("color", "memory-id")]

    linked: list[dict[str, Any]] = []

    async def link_sources(**kwargs: Any) -> None:
        linked.append(kwargs)

    monkeypatch.setattr("server.memory.app.extract.handler.get_client", lambda: object())
    monkeypatch.setattr("server.memory.app.extract.evidence._written_links", written_links)
    monkeypatch.setattr("server.memory.app.evidence.link_belief_sources", link_sources)
    counts = {"cited": 0, "lexical": 0, "window": 0}
    linked_count = await _link_written_memories_to_evidence(
        type("Input", (), {"org": "o", "namespace": "n"})(),
        ["color"],
        ["e-red", "e-blue"],
        evidence_refs_by_memory_key=refs,
        evidence_scope_by_memory_key=scopes,
        grounding_counts=counts,
    )

    assert linked_count == 1
    assert linked[0]["support_type"] == "lexical_support"
    assert linked[0]["evidence_spans_by_memory_key"] == refs
    assert counts == {"cited": 0, "lexical": 1, "window": 0}


async def test_strict_record_requests_are_refused_before_queueing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from fastapi import HTTPException

    from server.memory.api.models_bulk import MemorySetFromMessagesInput
    from server.memory.app.extract import handler

    monkeypatch.setattr(handler, "get_client", lambda: object())
    monkeypatch.setattr("server.memory.store.refusals.check_intake", AsyncMock())
    enqueue = AsyncMock()
    monkeypatch.setattr(handler, "_enqueue_deferred", enqueue)
    with pytest.raises(HTTPException) as error:
        await handler._set_from_messages(
            MemorySetFromMessagesInput(
                org="o",
                namespace="n",
                agent="a",
                messages=[{"role": "user", "content": "Cost: 10"}],
                memory_key="cost",
                record_schema={"cost": "number"},
                strict_source_indices=True,
                defer=True,
            ),
            "a",
            False,
            False,
        )
    assert error.value.status_code == 400
    assert error.value.detail["code"] == "STRICT_SOURCE_INDICES_REQUIRES_FACTS"
    enqueue.assert_not_called()


@pytest.mark.parametrize("indices", [[], [99], [1]])
async def test_strict_coverage_sweep_validates_before_fallback(indices: list[int]) -> None:
    from server.memory.app.extract.sweep import _coverage_sweep
    from tests.unit.test_coverage_sweep import FIRST, MSGS, _Client

    client = _Client(
        [
            json.dumps(
                {
                    "facts": [
                        {
                            "key": "pottery",
                            "value": "Melanie signed up for a pottery class.",
                            "source_message_indices": indices,
                        }
                    ]
                }
            )
        ]
    )

    async def sweep():
        return await _coverage_sweep(
            MSGS,
            FIRST,
            base_prompt="SYS",
            operator_policy="",
            types_block="",
            observation_date=None,
            last_messages=None,
            max_tokens=512,
            min_chars=40,
            max_turns=60,
            client=client,
            strict_source_indices=True,
        )

    if indices == [1]:
        facts, _, added = await sweep()
        assert added == 1 and facts[-1].source_message_indices == [1]
    else:
        with pytest.raises(ExtractionError, match="source_message_indices"):
            await sweep()


async def test_partial_projection_keeps_the_successfully_written_link_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.memory.app.extract import handler

    async def project(*args: Any, grounding_counts: dict[str, int]) -> int:
        grounding_counts["cited"] = 2
        return 0  # A later projection failed after the cited links were written.

    monkeypatch.setattr(handler, "_project_extraction", project)
    linked, counts = await handler._project_with_grounding(
        SimpleNamespace(), [], SimpleNamespace(), []
    )
    assert linked == 2 and sum(counts.values()) == linked


@pytest.mark.parametrize("window_only", [False, True])
@pytest.mark.parametrize("fail_window", [False, True])
async def test_counts_match_successful_link_writes(
    monkeypatch: pytest.MonkeyPatch, window_only: bool, fail_window: bool
) -> None:
    from unittest.mock import AsyncMock

    from server.memory.app.extract import evidence

    names = ["window"] if window_only else ["cited", "lexical", "window"]
    monkeypatch.setattr(evidence, "get_client", lambda: object())
    monkeypatch.setattr(
        evidence, "_written_links", AsyncMock(return_value=[(k, f"id-{k}") for k in names])
    )

    async def insert(**kwargs: Any) -> None:
        if fail_window and kwargs["support_type"] == "window":
            raise RuntimeError("window insert failed")

    write = AsyncMock(side_effect=insert)
    monkeypatch.setattr("server.memory.app.evidence.link_belief_sources", write)
    refs = {} if window_only else {k: [("e1", 0, 10)] for k in names[:2]}
    scopes = {k: {"cited": "cited", "lexical": "lexical", "window": "none"}[k] for k in names}
    counts = {"cited": 0, "lexical": 0, "window": 0}

    async def link():
        return await evidence._link_written_memories_to_evidence(
            SimpleNamespace(org="o", namespace="n"),
            names,
            ["e1", "e2"],
            evidence_refs_by_memory_key=refs,
            evidence_scope_by_memory_key=scopes,
            grounding_counts=counts,
        )

    if fail_window:
        with pytest.raises(RuntimeError, match="window insert failed"):
            await link()
    else:
        total = await link()
        assert total == sum(counts.values())
    assert counts == {
        "cited": 0 if window_only else 1,
        "lexical": 0 if window_only else 1,
        "window": 0 if fail_window else 2,
    }
    assert write.call_args.kwargs["support_type"] == "window"
