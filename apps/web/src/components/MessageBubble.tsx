import type { AnswerResponse } from "../api";
import { CitationList } from "./CitationList";
import { ConfidenceBadge } from "./ConfidenceBadge";
import { RetrievalTracePanel } from "./RetrievalTracePanel";

export interface Message {
  role: "user" | "assistant";
  text: string;
  answer?: AnswerResponse;
  stage?: string;
}

const STAGE_LABEL: Record<string, string> = {
  retrieving: "Searching the indexed specs…",
  generating: "Drafting an answer from the retrieved clauses…",
  verifying: "Checking every claim against its citation…",
};

export function MessageBubble({ message }: { message: Message }) {
  if (message.role === "user") {
    return (
      <div className="message message--user">
        <p>{message.text}</p>
      </div>
    );
  }

  if (message.stage && !message.answer) {
    return (
      <div className="message message--assistant message--pending">
        <span className="spinner" aria-hidden="true" />
        <span>{STAGE_LABEL[message.stage] ?? message.stage}</span>
      </div>
    );
  }

  const answer = message.answer;
  if (!answer) return null;

  return (
    <div className="message message--assistant">
      <ConfidenceBadge answer={answer} />
      <p className="answer-text">{answer.text}</p>
      {answer.abstain_reason && <p className="abstain-reason">{answer.abstain_reason}</p>}
      <CitationList citations={answer.citations} />
      {answer.retrieval_trace && <RetrievalTracePanel trace={answer.retrieval_trace} />}
    </div>
  );
}
