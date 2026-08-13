import type { Citation } from "../api";

/** Each citation resolves to one retrieved chunk; the quoted span is the
 * excerpt the mechanical/entailment checks actually verified against, not
 * just a label -- clicking through should never be necessary to see what
 * backs a claim. */
export function CitationList({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null;
  return (
    <div className="citation-list">
      {citations.map((c) => (
        <details key={c.marker} className="citation-card">
          <summary>
            <span className="citation-marker">{c.marker}</span> {c.label}
          </summary>
          {c.quoted_span && <p className="citation-excerpt">&ldquo;{c.quoted_span}&rdquo;</p>}
        </details>
      ))}
    </div>
  );
}
