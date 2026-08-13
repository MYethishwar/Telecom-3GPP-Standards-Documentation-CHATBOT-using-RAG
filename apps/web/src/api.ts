// Thin client for the FastAPI backend. Two calls: fetch the spec catalog
// (for the filter dropdown) and stream one chat turn's pipeline events.
//
// The backend's streaming endpoint uses Server-Sent Event *framing* over a
// plain POST response body -- the browser's built-in `EventSource` can't
// be used because it only supports GET with no request body. Instead we
// read the `fetch` response as a byte stream and parse the same
// `event: ...\ndata: ...\n\n` framing ourselves.

export interface Spec {
  spec_id: string;
  series: string;
  short_title: string;
}

export interface Citation {
  marker: string;
  chunk_id: string;
  label: string;
  quoted_span: string | null;
}

export interface Claim {
  text: string;
  citations: string;
  verdict: "supported" | "contradicted" | "unsupported";
  entailment_score: number | null;
  judge_rationale: string | null;
}

export interface RetrievedChunkOut {
  label: string;
  clause_title: string;
  dense_score: number | null;
  sparse_score: number | null;
  rerank_score: number | null;
  text_preview: string;
}

export interface RetrievalTrace {
  expanded_query: string;
  spec_filter: string[];
  release_filter: string[];
  dense_candidates: number;
  sparse_candidates: number;
  fused_candidates: number;
  reranked: number;
  kept: number;
  chunks: RetrievedChunkOut[];
}

export interface AnswerResponse {
  status: "grounded" | "partial" | "abstained";
  text: string;
  confidence: number;
  citations: Citation[];
  claims: Claim[];
  abstain_reason: string | null;
  retrieval_trace: RetrievalTrace | null;
}

export type StageEvent = { type: "stage"; stage: string };
export type AnswerEvent = { type: "answer"; answer: AnswerResponse };
export type ErrorEvent = { type: "error"; message: string };
export type ChatEvent = StageEvent | AnswerEvent | ErrorEvent;

export async function fetchSpecs(): Promise<Spec[]> {
  const res = await fetch("/api/specs");
  if (!res.ok) throw new Error(`GET /api/specs -> ${res.status}`);
  return res.json();
}

export async function* streamChat(
  question: string,
  specIds: string[] | null,
): AsyncGenerator<ChatEvent> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, spec_ids: specIds }),
  });
  if (!res.ok || !res.body) {
    throw new Error(`POST /api/chat/stream -> ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE frames are separated by a blank line.
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);

      const eventLine = frame.split("\n").find((l) => l.startsWith("event: "));
      const dataLine = frame.split("\n").find((l) => l.startsWith("data: "));
      if (!eventLine || !dataLine) continue;

      const eventName = eventLine.slice("event: ".length).trim();
      const data = JSON.parse(dataLine.slice("data: ".length));

      if (eventName === "stage") yield { type: "stage", stage: data.stage };
      else if (eventName === "answer") yield { type: "answer", answer: data as AnswerResponse };
      else if (eventName === "error") yield { type: "error", message: data.message };
    }
  }
}
