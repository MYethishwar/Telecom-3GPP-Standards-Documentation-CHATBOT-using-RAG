# Evaluation

## Methodology

Two datasets, two different questions, deliberately not averaged into one
score -- see [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md) for why
a single blended "accuracy" number would hide the exact failure mode this
project targets.

**Golden set** (`evals/golden_set.jsonl`, 16 questions) -- questions the
indexed corpus *should* be able to answer, spanning architecture, security,
NAS signalling, RAN, service-based interfaces, and OAM. Ground truth is one
spec ID per question, and for a subset, an expected clause-number prefix
and a small set of keywords the answer should mention. Clause-number ground
truth was set from public 3GPP domain knowledge and is a prefix match
(`5.5.1` matches a hit filed under `5.5.1.2`) rather than an exact match --
clause sub-numbering can shift a level between releases, and the metric is
designed to tolerate that without being reconciled against the exact
indexed version by hand.

**Adversarial set** (`evals/adversarial_set.jsonl`, 10 questions) --
questions the indexed corpus *should not* be able to answer: out-of-scope
topics (LTE-specific, 6G, commercial/pricing terms, governance), and
questions phrased to bait a plausible-sounding fabricated fact (an invented
latency figure with a demanded clause citation, a nonexistent global IPv6
mandate). Correct behaviour on every one of these is `status: "abstained"`.

Both datasets run through the exact same `qa.answer_question` call the API
and CLI use -- see `src/tgpp_rag/eval/run_eval.py`. Metric definitions are
pure functions in `src/tgpp_rag/eval/metrics.py`, each independently unit
tested (`tests/unit/test_eval_metrics.py`) against constructed inputs, not
just against pipeline output.

## Metrics

| Metric | What it measures | Computed from |
|---|---|---|
| `answered_rate` | Fraction of golden questions where the system attempted an answer at all (grounded or partial) rather than abstaining | `AnswerStatus != ABSTAINED` |
| `recall_at_k` | Fraction of golden questions where a chunk from the correct spec (and clause prefix, if set) appeared anywhere in the reranked top-k | `clause_hit_rank` is not `None` |
| `mean_reciprocal_rank` | How highly the correct chunk ranked when it appeared | `1 / rank`, averaged |
| `mean_keyword_coverage` | Of the expected keywords for a question, what fraction actually appear in the final answer text | substring match, case-insensitive |
| `mean_citation_spec_precision` | Of the citations actually used in the final answer, what fraction point to the spec the question was about | catches "cited something real but off-topic" as a distinct failure from fabrication |
| `grounded_rate` / `partial_rate` | Split of golden answers by verification outcome | `AnswerStatus` |
| `mean_confidence` | Average fraction of claims that survived verification, across golden answers | `Answer.confidence` |
| `abstention_rate` (adversarial) | Fraction of adversarial questions correctly refused | `AnswerStatus == ABSTAINED` |

## Reading the results

- **High `answered_rate` + high `abstention_rate`** is the target
  combination -- the system answers what it can and refuses what it can't,
  and neither number was bought at the other's expense.
- **High `answered_rate` + low `abstention_rate`** means the sufficiency
  gate and/or verification gate are too permissive -- the system is
  answering things it shouldn't, which is the specific failure mode this
  whole project exists to eliminate. This combination should be treated as
  a regression, not a win, even though `answered_rate` alone looks good.
- **Low `recall_at_k` on a golden question with a reasonable
  `mean_citation_spec_precision`** means retrieval, not generation, is the
  bottleneck for that question -- check chunking and query analysis before
  touching the prompt.
- **High `recall_at_k` but low `mean_keyword_coverage`** means the right
  evidence was retrieved but the generator (or verification) dropped the
  fact anyway -- check the generated draft against the verification gate's
  stripped-claims log before assuming the model just didn't know the
  answer.

## Last recorded run

Run with:

```bash
uv run tgpp ingest
uv run tgpp eval
```

### What's actually been verified, and what hasn't

Full picture, stated plainly rather than left implicit: `tgpp eval` runs the
complete pipeline including generation and verification, both of which need
an LLM provider. The environment this project was built in had no
Anthropic/OpenAI key and no local Ollama daemon, so the full `tgpp eval`
run -- and the generation-dependent metrics in the table above
(`mean_keyword_coverage`, `mean_citation_spec_precision`, `grounded_rate`,
`abstention_rate`) -- could not be executed live here. Everything that
*doesn't* need an LLM was run for real, against the real corpus, in this
environment:

- **Ingestion, end to end, against live 3gpp.org**: all 12 curated specs
  fetched, parsed, and chunked with zero failures, producing **16,991
  chunks** (breakdown below) indexed into a real Qdrant instance with real
  BGE-base dense embeddings and a real from-scratch BM25 fit.
- **A retrieval-only pass over the entire golden set** (bypassing
  generation -- exactly `retrieve()`, the same function `qa.py` calls):

  | Metric | Value |
  |---|---|
  | n | 16 |
  | recall@k (correct spec/clause surfaced) | 14/16 = **0.88** |
  | mean_reciprocal_rank | **0.875** |

  The two misses are worth naming rather than hiding: **g03** (RRC states,
  expected under TS 38.331 clause "4.2") and **g06** (initial registration
  procedure, expected under TS 24.501 clause "5.5.1") didn't surface their
  expected clause in the reranked top-k. For g06, the actually-retrieved
  chunks (TS 24.501 §8.2.6.x IE definitions, §6.1.1, §6.1.4.2) show the
  hybrid search matching on "NAS", "registration"-adjacent vocabulary in
  information-element definitions rather than the named "Registration
  procedure" heading clause -- a real, specific weak spot on this phrasing
  of the question, not a placeholder for "it didn't work." Both may also
  partly reflect clause renumbering: the fetched corpus resolved to Rel-19
  ("j"-tag) and Rel-20 ("k"-tag) versions (see below), newer than the
  Rel-15/16-era numbering the golden set's ground truth was written from --
  exactly the drift `expected_clause_prefix` prefix-matching was designed
  to tolerate, and exactly the case where it wasn't enough.
- **One bug found and fixed by this testing, not by inspection**: the
  first full run showed a single long TS 24.501 clause (6.1.4.2, split into
  a dozen-plus overlapping sub-chunks by the chunker) expanding into that
  many near-duplicate evidence entries, each silently inheriting its
  seed's rerank score rather than being scored independently. Fixed in
  `retrieval/pipeline.py` (`_MAX_SIBLINGS_PER_SEED`, capped at 3) with a
  regression test (`tests/unit/test_retrieval_expansion.py`) that
  reproduces the exact shape of the bug against a fake store. Verified
  against the live index post-fix: the same query's evidence set for that
  clause dropped from 8 duplicate entries to 4.
- **A live end-to-end retrieval smoke query** (dense + sparse + RRF +
  rerank), unrelated to the golden set: *"Which network function selects
  the SMF for a UE's PDU session?"* returned TS 23.501 §6.2.2 ("The
  Session Management function (SMF) includes the following
  functionality...") and four other genuinely on-topic SMF/PDU-session
  clauses, all scoring 0.72-0.73 on rerank -- comfortably clear of the
  0.15 relevance floor.

### Real ingestion output (12/12 specs, zero failures)

| Spec | Chunks |
|---|---:|
| 23.501 | 2,490 |
| 23.502 | 2,747 |
| 23.503 | 590 |
| 24.501 | 1,263 |
| 28.541 | 1,970 |
| 29.500 | 439 |
| 29.502 | 732 |
| 29.518 | 1,336 |
| 33.501 | 994 |
| 38.300 | 917 |
| 38.331 | 3,127 |
| 38.401 | 386 |
| **Total** | **16,991** |

A side effect worth recording on its own: the fetcher resolved most specs
to their "k"-tagged archive version and a few to "j" -- beyond the
f-through-i (Rel-15..18) letter range this project's release-decoding map
originally covered. Extended to `j: Rel-19, k: Rel-20` in
`ingest/pipeline.py` once this ran against the live archive; anything past
'k' still degrades to `SpecRelease.UNKNOWN` rather than extrapolating
further, on the same "never guess a release a citation can't back up"
principle the mapping started with.

### Reproducing the generation-dependent numbers

Once a `tgpp ingest` run exists (the one described above, if this
environment's Qdrant volume and BM25 file are still present, needs no
re-running) and `ANTHROPIC_API_KEY` (or another configured provider) is
set, `uv run tgpp eval` fills in the rest of the table above and writes
`evals/results/latest.json`. Given the retrieval numbers already measured,
the generation and verification layers are the only untested part of the
critical path for those questions -- and both are covered independently by
`tests/unit/test_gate.py`'s fake-provider tests, which exercise the exact
strip/abstain policy real API calls would trigger.

Full retrieval-only per-question output is reproducible with:

```bash
uv run python -c "
from pathlib import Path
from tgpp_rag.retrieval.pipeline import retrieve
from tgpp_rag.eval.schemas import GoldenExample
from tgpp_rag.eval.metrics import clause_hit_rank, reciprocal_rank

examples = [GoldenExample.model_validate_json(l) for l in
            Path('evals/golden_set.jsonl').read_text().splitlines()
            if l.strip() and not l.startswith('#')]
for ex in examples:
    r = retrieve(ex.question, spec_id_override=[ex.spec_id])
    rank = clause_hit_rank(r.chunks, ex.spec_id, ex.expected_clause_prefix)
    print(ex.id, ex.spec_id, rank, len(r.chunks))
"
```
