import { useRef, useState } from "react";
import { streamChat } from "../api";
import { MessageBubble, type Message } from "./MessageBubble";
import { SpecFilter } from "./SpecFilter";

export function ChatWindow() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [specIds, setSpecIds] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const question = input.trim();
    if (!question || busy) return;

    setInput("");
    setBusy(true);
    setMessages((prev) => [
      ...prev,
      { role: "user", text: question },
      { role: "assistant", text: "", stage: "retrieving" },
    ]);

    try {
      for await (const event of streamChat(question, specIds.length ? specIds : null)) {
        if (event.type === "stage") {
          setMessages((prev) => replaceLast(prev, { role: "assistant", text: "", stage: event.stage }));
        } else if (event.type === "answer") {
          setMessages((prev) => replaceLast(prev, { role: "assistant", text: event.answer.text, answer: event.answer }));
        } else if (event.type === "error") {
          setMessages((prev) =>
            replaceLast(prev, { role: "assistant", text: `Something went wrong: ${event.message}` }),
          );
        }
      }
    } catch (err) {
      setMessages((prev) =>
        replaceLast(prev, {
          role: "assistant",
          text: `Could not reach the backend: ${err instanceof Error ? err.message : String(err)}`,
        }),
      );
    } finally {
      setBusy(false);
      bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }

  return (
    <div className="chat-window">
      <header className="chat-header">
        <div>
          <h1>3GPP Standards Assistant</h1>
          <p className="chat-subtitle">Grounded Q&amp;A over the curated 5G-core spec set. Answers cite clause numbers or abstain.</p>
        </div>
        <SpecFilter selected={specIds} onChange={setSpecIds} />
      </header>

      <div className="chat-messages">
        {messages.length === 0 && (
          <div className="chat-empty">
            Try: <em>&ldquo;What identifies a network slice in the 5G System?&rdquo;</em>
          </div>
        )}
        {messages.map((m, i) => (
          <MessageBubble key={i} message={m} />
        ))}
        <div ref={bottomRef} />
      </div>

      <form className="chat-input-row" onSubmit={handleSubmit}>
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about registration, AKA, PDU sessions, NG-RAN architecture…"
          disabled={busy}
        />
        <button type="submit" disabled={busy || !input.trim()}>
          {busy ? "Working…" : "Ask"}
        </button>
      </form>
    </div>
  );
}

function replaceLast(messages: Message[], next: Message): Message[] {
  return [...messages.slice(0, -1), next];
}
