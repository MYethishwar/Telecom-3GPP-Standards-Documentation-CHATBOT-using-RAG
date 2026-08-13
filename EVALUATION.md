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

*Numbers below are populated from `evals/results/latest.json` after a live
run against the fully-indexed 12-spec corpus. If this section still reads
as a placeholder, that run hasn't been executed in this environment --
see [`docs/RUNBOOK.md`](docs/RUNBOOK.md) for what to check first (network
access to 3gpp.org and Qdrant availability are the usual causes).*

| Metric | Golden | Adversarial |
|---|---|---|
| n | — | — |
| answered_rate | — | — |
| recall_at_k | — | — |
| mean_reciprocal_rank | — | — |
| mean_keyword_coverage | — | — |
| mean_citation_spec_precision | — | — |
| grounded_rate / partial_rate | — | — |
| abstention_rate | — | — |

Full per-question output: `evals/results/latest.json`.
