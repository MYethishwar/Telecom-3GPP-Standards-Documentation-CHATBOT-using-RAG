import type { AnswerResponse } from "../api";

const STATUS_META: Record<AnswerResponse["status"], { label: string; className: string }> = {
  grounded: { label: "Grounded", className: "badge badge--grounded" },
  partial: { label: "Partially grounded", className: "badge badge--partial" },
  abstained: { label: "Abstained", className: "badge badge--abstained" },
};

/**
 * Renders the pipeline's verdict, not a vibe -- "grounded" here means every
 * claim survived the mechanical + entailment (+ judge) checks in
 * verification/gate.py, not that the model sounded confident.
 */
export function ConfidenceBadge({ answer }: { answer: AnswerResponse }) {
  const meta = STATUS_META[answer.status];
  return (
    <div className="confidence-row">
      <span className={meta.className}>● {meta.label}</span>
      {answer.status !== "abstained" && (
        <span className="confidence-value">conf {Math.round(answer.confidence * 100)}%</span>
      )}
      <span className="confidence-sources">
        {answer.citations.length} source{answer.citations.length === 1 ? "" : "s"}
      </span>
    </div>
  );
}
