# Architecture

This document walks the system end to end: what each stage does, what it
receives, what it hands off, and why the boundary sits where it does. For
the decisions with genuine trade-offs -- the ones a reviewer should expect
to be quizzed on -- see [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md); this
document is the map, that one is the reasoning behind the turns.

## Data flow

```
                     ┌──────────────────────────────────────────┐
                     │              INGESTION (offline)           │
  3gpp.org  ───────▶ │  fetch  ──▶  parse (.docx)  ──▶  chunk    │
   archive           │                                    │       │
                     └────────────────────────────────────┼──────┘
                                                            ▼
                     ┌──────────────────────────────────────────┐
                     │                  INDEX                     │
                     │  BGE dense embed  +  BM25 sparse encode    │
                     │         both written to one Qdrant point   │
                     └──────────────────────────────────────────┘

                     ┌──────────────────────────────────────────┐
  question  ───────▶ │               RETRIEVAL (online)           │
                     │  query analysis ─▶ hybrid search           │
                     │  ─▶ RRF fusion ─▶ cross-encoder rerank      │
                     │  ─▶ parent-clause expansion                 │
                     │  ─▶ sufficiency gate ──────┐                │
                     └─────────────────────────────┼──────────────┘
                                     insufficient? │ yes
                                                    ▼
                                              ABSTAIN (no generation call made)
                                                    │ no
                     ┌─────────────────────────────┼──────────────┐
                     │              GENERATION      ▼               │
                     │  numbered evidence blocks ─▶ Claude          │
                     │  ─▶ draft answer with [S#] citation markers   │
                     └──────────────────────────────┼──────────────┘
                                                      ▼
                     ┌──────────────────────────────────────────┐
                     │             VERIFICATION                    │
                     │  split into claims                          │
                     │  ─▶ L1 mechanical (citation exists?)         │
                     │  ─▶ L2 local NLI entailment                  │
                     │  ─▶ L3 LLM judge (borderline claims only)    │
                     │  ─▶ strip unsupported claims                 │
                     └──────────────────────────────┼──────────────┘
                                                      ▼
                                    GROUNDED / PARTIAL / ABSTAINED answer
```

## Ingestion (`src/tgpp_rag/ingest/`)

**Input:** the curated 12-spec catalog (`catalog.py`). **Output:** a list
of `Chunk` objects upserted into Qdrant, plus a fitted BM25 vocabulary
written to `data/index/bm25.json`.

1. **`fetcher.py`** resolves each spec's latest archive by scraping the
   3GPP directory listing rather than hard-coding a version string --
   3GPP's version-letter naming scheme changes with every publication, and
   guessing a filename is exactly the kind of brittleness that breaks a
   demo the week after it was written.
2. **`parser_docx.py`** walks the Word document body in element order,
   classifying each paragraph as a clause heading (matched by style name +
   a literal "5.4.1.2\tTitle" text pattern that 3GPP's authoring template
   uses consistently) or body text, and each table as a `TableNode`.
   Front-matter clauses (Scope, References, abbreviations boilerplate) are
   filtered out here -- they're real content, but never the answer to a
   normative question, and only dilute retrieval if indexed.
3. **`chunker.py`** groups the node stream by leaf clause. **A chunk never
   spans two clauses**, and a long clause is split into overlapping
   sub-chunks that all keep the same `clause_path` -- see
   [`DESIGN_DECISIONS.md` ADR-1](DESIGN_DECISIONS.md#adr-1-clause-bounded-chunking-instead-of-fixed-token-windows)
   for why this is the load-bearing decision in the whole pipeline.
4. **`normalize.py`** is query-side only -- it expands acronyms for
   *retrieval matching*, never rewrites corpus text (a citation has to
   quote the standard, not a paraphrase of it).

## Index (`src/tgpp_rag/index/`)

One Qdrant collection, one point per chunk, two named vectors:

- `dense`: 768-dim BGE-base-en-v1.5 embedding (`embeddings.py`)
- `sparse`: a BM25 vector from a **from-scratch encoder** (`sparse.py`),
  fit once over the whole corpus before any chunk is encoded (BM25's IDF
  and average-document-length terms are corpus-wide statistics, which is
  why ingestion runs in two passes -- see `ingest/pipeline.py`)

Both live on the same point (`store.py`) so a single upsert keeps them in
sync by construction; there's no scenario where the dense and sparse
indexes disagree about what chunks exist.

## Retrieval (`src/tgpp_rag/retrieval/`)

1. **`query_analysis.py`** extracts explicit structure from the question:
   spec numbers, release mentions, clause references, and acronym
   expansions. These become exact metadata filters or query augmentation
   rather than being left for the embedding model to infer statistically.
2. Dense and sparse searches each return their own top-N ranking from the
   store.
3. **`fusion.py`** combines the two rankings with Reciprocal Rank Fusion --
   a small, pure, independently-tested function (`reciprocal_rank_fusion`)
   chosen specifically because it needs no score normalisation between two
   incomparable scales (cosine similarity vs. BM25).
4. **`Reranker`** (a cross-encoder, `embeddings.py`) rescoring the fused
   candidates jointly against the query -- this is the step that actually
   decides final ranking; fusion just narrows the field cheaply first.
5. **Parent-clause expansion** pulls in sibling sub-chunks of a retrieved
   clause (see the chunker's overlap behaviour above) so generation sees
   the clause's full context, not just the 220-word window that happened
   to rank highest.
6. **The sufficiency gate** (`RetrievalResult.sufficient`) checks whether
   enough chunks cleared the relevance floor. If not, the pipeline
   short-circuits straight to an abstention -- **no generation call is
   made**, which is both a cost saving and the first of three points in
   the pipeline where a hallucination is prevented rather than caught.

## Generation (`src/tgpp_rag/generation/`)

A provider abstraction (`providers/base.py`) means the same call site works
against Claude, OpenAI, or a local Ollama model -- `providers/factory.py`
is the only place `TGPP_LLM__PROVIDER` is read. The system prompt
(`prompts.py`) states the citation contract explicitly: every factual
sentence needs a `[S#]` marker resolving to one of the numbered evidence
blocks, and the model is told to say "not enough evidence" rather than
fill a gap with general telecom knowledge.

Generation produces a **draft**, not a final answer -- see the next
section for why nothing here is trusted on its own.

## Verification (`src/tgpp_rag/verification/`)

This is the project's actual answer to "how do you get to near-zero
hallucination" -- not a stronger prompt, a checking pipeline that runs
*after* generation and can strip or reject what it produced:

1. **`claims.py`** splits the draft into sentence-level claims, each
   carrying the citation marker(s) it used.
2. **`mechanical.py` (L1)** checks that every citation on a claim actually
   resolves to a chunk that was shown to the model. Free, deterministic,
   catches fabricated citations outright.
3. **`entailment.py` (L2)** runs a dedicated NLI cross-encoder -- not the
   generator asked to grade itself -- to check whether the cited chunk
   actually entails the claim. Free, local, always on.
4. **`judge.py` (L3, opt-in)** escalates claims whose entailment score
   lands in an uncertain middle band to an LLM judge with a narrow,
   single-purpose prompt (supported / contradicted / unsupported).
5. **`gate.py`** aggregates all three into a final verdict per claim, then
   assembles the answer: **GROUNDED** if every claim survived, **PARTIAL**
   if some were stripped, **ABSTAINED** if none did. There is no fourth
   outcome where an unverified claim ships anyway.

## Service (`src/tgpp_rag/service/`)

FastAPI exposes `/api/chat` (blocking, whole answer) and `/api/chat/stream`
(SSE, stage progress + final answer). See
[`DESIGN_DECISIONS.md` ADR-3](DESIGN_DECISIONS.md#adr-3-stream-pipeline-stages-not-generation-tokens)
for why raw generation tokens are never streamed to the client. `/api/specs`
backs the UI's spec filter; `/api/health` and `/api/ready` split liveness
from readiness (Qdrant reachable + BM25 fitted + corpus non-empty).

## Eval (`src/tgpp_rag/eval/`)

Calls the exact same `qa.answer_question` the API and CLI call -- see
[`EVALUATION.md`](EVALUATION.md) for the metrics and the last recorded run.
