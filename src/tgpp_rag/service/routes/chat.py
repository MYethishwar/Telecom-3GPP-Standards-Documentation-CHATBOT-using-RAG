"""The chat endpoint.

Two variants of the same pipeline call: `/chat` returns the finished
`Answer` in one response body (simplest integration for a script or the
eval harness); `/chat/stream` runs the same pipeline but emits Server-Sent
Events for each stage (retrieving/generating/verifying) before the final
answer event, so the UI can show progress during the several seconds a
question takes end-to-end.

Deliberately *not* streamed here: raw generation tokens. The verification
gate needs the complete draft before it can split it into claims and check
them -- there is no partial answer that's safe to show before verification
has run, since the whole point of the gate is that an unverified sentence
might not survive it. Streaming stage progress gives the same "the system
is alive and working" feedback without ever showing text that could later
be retracted.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from collections.abc import AsyncIterator

from fastapi import APIRouter
from starlette.responses import StreamingResponse

from tgpp_rag.logging import get_logger
from tgpp_rag.qa import QAResult, answer_question
from tgpp_rag.service.schemas import (
    AnswerResponse,
    ChatRequest,
    RetrievalTraceOut,
    RetrievedChunkOut,
)

logger = get_logger(__name__)
router = APIRouter(tags=["chat"])


def _trace_out(result: QAResult) -> RetrievalTraceOut:
    trace = result.retrieval.trace
    analysis = trace.query_analysis
    return RetrievalTraceOut(
        expanded_query=analysis.expanded_query,
        spec_filter=analysis.spec_ids,
        release_filter=[r.value for r in analysis.releases],
        dense_candidates=trace.dense_candidates,
        sparse_candidates=trace.sparse_candidates,
        fused_candidates=trace.fused_candidates,
        reranked=trace.reranked,
        kept=trace.kept,
        chunks=[RetrievedChunkOut.from_domain(rc) for rc in result.retrieval.chunks],
    )


@router.post("/chat", response_model=AnswerResponse)
def chat(request: ChatRequest) -> AnswerResponse:
    result = answer_question(request.question, spec_id_override=request.spec_ids)
    return AnswerResponse.from_domain(result.answer, _trace_out(result))


def _sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def _run_pipeline_in_thread(request: ChatRequest, out: queue.Queue) -> None:
    try:
        result = answer_question(
            request.question,
            spec_id_override=request.spec_ids,
            on_stage=lambda stage: out.put(("stage", {"stage": stage})),
        )
        payload = AnswerResponse.from_domain(result.answer, _trace_out(result)).model_dump(
            mode="json"
        )
        out.put(("answer", payload))
    except Exception as exc:
        logger.exception("chat pipeline failed")
        out.put(("error", {"message": str(exc)}))
    finally:
        out.put(("done", {}))


async def _event_stream(request: ChatRequest) -> AsyncIterator[bytes]:
    out: queue.Queue = queue.Queue()
    thread = threading.Thread(target=_run_pipeline_in_thread, args=(request, out), daemon=True)
    thread.start()

    loop = asyncio.get_event_loop()
    while True:
        event, payload = await loop.run_in_executor(None, out.get)
        if event == "done":
            break
        yield _sse(event, payload)


@router.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    return StreamingResponse(_event_stream(request), media_type="text/event-stream")
