import type { RetrievalTrace } from "../api";

/** The "why did it retrieve this" debug view -- collapsed by default, but
 * present on every answer. This is what makes a bad answer diagnosable
 * instead of just wrong: was the evidence never retrieved, or retrieved
 * and misread? Those call for completely different fixes. */
export function RetrievalTracePanel({ trace }: { trace: RetrievalTrace }) {
  return (
    <details className="trace-panel">
      <summary>Retrieval trace ({trace.dense_candidates + trace.sparse_candidates} candidates → {trace.kept} kept)</summary>
      <div className="trace-body">
        <dl className="trace-stats">
          <dt>Expanded query</dt>
          <dd>{trace.expanded_query}</dd>
          {trace.spec_filter.length > 0 && (
            <>
              <dt>Spec filter</dt>
              <dd>{trace.spec_filter.join(", ")}</dd>
            </>
          )}
          <dt>Pipeline</dt>
          <dd>
            dense {trace.dense_candidates} + sparse {trace.sparse_candidates} → fused{" "}
            {trace.fused_candidates} → reranked {trace.reranked} → kept {trace.kept}
          </dd>
        </dl>
        <table className="trace-table">
          <thead>
            <tr>
              <th>Source</th>
              <th>Dense</th>
              <th>Sparse</th>
              <th>Rerank</th>
            </tr>
          </thead>
          <tbody>
            {trace.chunks.map((c) => (
              <tr key={c.label + c.clause_title}>
                <td>{c.label} <span className="trace-clause-title">{c.clause_title}</span></td>
                <td>{c.dense_score?.toFixed(3) ?? "—"}</td>
                <td>{c.sparse_score?.toFixed(3) ?? "—"}</td>
                <td>{c.rerank_score?.toFixed(3) ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
