"""Source-mode packs keep scoped passages and their evidence calls inside the budget."""

from __future__ import annotations

import json
import os

import pytest

from tests.integration._resources import unique_org
from tests.integration.test_ask_deep_evidence_rows import CITED, QUESTION, _remember


@pytest.mark.parametrize("startup", [False, True])
@pytest.mark.parametrize("long_source,span", [(False, 0), (True, 300), (True, 0)])
async def test_pack_sources_are_opt_in_and_budgeted(
    startup: bool, long_source: bool, span: int
) -> None:
    from server.core.ch import get_client
    from server.memory.api.models_context import ContextPackInput
    from server.memory.app.context_pack import handle_context_pack

    await get_client().connect()
    org, ns = unique_org("pack-sources"), f"pack-sources-{os.urandom(3).hex()}"
    source = "I moved to Lisbon in March. Run deploy-billing --region eu-west --dry-run."
    if long_source:
        source += " Additional deployment details." * 200
    await _remember(org, ns, "alice", *CITED, turn=source)
    request = ContextPackInput(
        org=org,
        namespace=ns,
        agent="a",
        user_id="alice",
        session_id="new-session",
        query="" if startup else QUESTION,
        mode="startup" if startup else "task",
        only_sections=["memories"],
        section_token_budgets={"memories": 300},
    )
    normal = await handle_context_pack(request)
    sourced = await handle_context_pack(
        request.model_copy(update={"memory_bodies": "source", "source_span_chars": span})
    )
    assert "--dry-run" not in normal.sections["memories"]
    body = sourced.sections["memories"]
    if not long_source:
        assert source in body
    elif span:
        assert "deploy-billing --region eu-west --dry-run" in body
        assert source not in body
    else:
        assert "--dry-run" not in body
        assert "Lisbon" in body
    assert "memory.evidence(" in sourced.sections["memories"]
    assert sourced.section_meta["memories"]["char_count"] <= 1200


async def test_strict_extraction_refuses_before_writing_memories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from typing import Any

    from fastapi import HTTPException

    from server.core.ch import get_client
    from server.llm.client import LLMResult
    from server.memory.api.models_bulk import MemorySetFromMessagesInput
    from server.memory.api.models_crud import MemoryGetInput
    from server.memory.app.extract.handler import handle_memory_set_from_messages
    from server.memory.app.handlers import handle_memory_get

    fact: dict[str, Any] = {"key": "deploy", "value": "Deploy on Tuesdays only."}
    metrics: list[dict[str, int]] = []
    monkeypatch.setattr(
        "server.observability.metrics.record_extraction_grounding",
        lambda counts: metrics.append(dict(counts)),
    )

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
    await get_client().connect()
    org, ns = unique_org("strict-sources"), f"strict-sources-{os.urandom(3).hex()}"
    with pytest.raises(HTTPException) as error:
        await handle_memory_set_from_messages(
            MemorySetFromMessagesInput(
                org=org,
                namespace=ns,
                agent="a",
                strict_source_indices=True,
                messages=[{"role": "user", "content": "Deploy on Tuesdays only."}],
            )
        )
    assert error.value.status_code == 502
    assert error.value.detail["code"] == "EXTRACTION_FAILED"
    found = await handle_memory_get(
        MemoryGetInput(org=org, namespace=ns, agent="a", memory_key="deploy")
    )
    assert not found.found
    normal = await handle_memory_set_from_messages(
        MemorySetFromMessagesInput(
            org=org,
            namespace=ns,
            agent="a",
            messages=[{"role": "user", "content": "Deploy on Tuesdays only."}],
        )
    )
    assert normal.written
    assert normal.lexical > 0
    assert normal.cited + normal.lexical + normal.window == normal.belief_source_links
    assert metrics[-1] == {
        "cited": normal.cited,
        "lexical": normal.lexical,
        "window": normal.window,
    }
    from server.memory.api.models_lifecycle import MemoryEvidenceInput
    from server.memory.app.evidence_reads import handle_memory_evidence

    evidence = await handle_memory_evidence(
        MemoryEvidenceInput(
            org=org,
            namespace=ns,
            agent="a",
            memory_key=normal.written[0].memory_key,
        )
    )
    assert evidence.found and evidence.lexical == normal.lexical

    fact = {
        "key": "logging",
        "value": "Use JSON logs for the billing service.",
        "source_message_indices": [0],
    }
    strict = await handle_memory_set_from_messages(
        MemorySetFromMessagesInput(
            org=org,
            namespace=ns,
            agent="a",
            strict_source_indices=True,
            messages=[{"role": "user", "content": fact["value"]}],
        )
    )
    assert strict.written
    assert strict.cited > 0 and strict.lexical == strict.window == 0
    assert strict.belief_source_links == strict.cited
    assert metrics[-1] == {"cited": strict.cited, "lexical": 0, "window": 0}
    evidence = await handle_memory_evidence(
        MemoryEvidenceInput(
            org=org,
            namespace=ns,
            agent="a",
            memory_key=strict.written[0].memory_key,
        )
    )
    assert evidence.found and evidence.cited == strict.cited
    assert evidence.lexical == evidence.window == 0
