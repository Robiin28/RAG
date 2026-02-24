import { useMemo, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8101";

const STARTER_PROMPTS = [
  "I had an accident 20 days ago. What should I do step by step?",
  "What documents do I need for a collision claim?",
  "Can you explain waiting period and deductible in simple terms?"
];

function formatAnswer(text) {
  return (text || "").split("\n").filter(Boolean);
}

export default function App() {
  const [sessionId, setSessionId] = useState("");
  const [userInput, setUserInput] = useState("");
  const [claimId, setClaimId] = useState("");
  const [policyId, setPolicyId] = useState("");
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      mode: "general",
      text: "Hi, describe your incident and I will guide you with policy/process steps grounded in documents.",
      followUp: [],
      citations: []
    }
  ]);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");

  const canSend = useMemo(() => userInput.trim().length > 0 && !sending, [userInput, sending]);

  async function sendMessage(messageText) {
    const text = messageText.trim();
    if (!text) return;
    setSending(true);
    setError("");
    setMessages((prev) => [...prev, { role: "user", text }]);
    setUserInput("");

    try {
      const body = {
        session_id: sessionId || undefined,
        message: text,
        context: {
          claim_id: claimId || undefined,
          policy_id: policyId || undefined,
          channel: "chat"
        },
        filters: {
          department: "claims",
          access_level: "public"
        }
      };
      const response = await fetch(`${API_BASE}/chat/message`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });

      if (!response.ok) {
        throw new Error(`Request failed with ${response.status}`);
      }
      const data = await response.json();
      if (!sessionId && data.session_id) setSessionId(data.session_id);

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer || "",
          mode: data.mode || "general",
          citations: data.citations || [],
          followUp: data.follow_up_questions || []
        }
      ]);
    } catch (e) {
      setError(`Failed to reach assistant: ${e.message}`);
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="page">
      <aside className="sidebar">
        <h1>Claims Desk</h1>
        <p>Interactive help-desk test chat</p>
        <label>Session ID</label>
        <input value={sessionId} onChange={(e) => setSessionId(e.target.value)} placeholder="auto-generated" />
        <label>Claim ID (optional)</label>
        <input value={claimId} onChange={(e) => setClaimId(e.target.value)} placeholder="CLM-1001" />
        <label>Policy ID (optional)</label>
        <input value={policyId} onChange={(e) => setPolicyId(e.target.value)} placeholder="POL-1001" />
        <div className="starter-box">
          <strong>Starter prompts</strong>
          {STARTER_PROMPTS.map((prompt) => (
            <button key={prompt} onClick={() => sendMessage(prompt)} disabled={sending}>
              {prompt}
            </button>
          ))}
        </div>
      </aside>

      <main className="chat-panel">
        <div className="messages">
          {messages.map((msg, idx) => (
            <div key={`${msg.role}-${idx}`} className={`message ${msg.role}`}>
              <div className="bubble">
                {formatAnswer(msg.text).map((line) => (
                  <p key={line}>{line}</p>
                ))}
                {msg.followUp?.length ? (
                  <div className="follow-up">
                    {msg.followUp.map((q) => (
                      <p key={q}>{q}</p>
                    ))}
                  </div>
                ) : null}
                {null}
              </div>
            </div>
          ))}
        </div>

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            if (canSend) sendMessage(userInput);
          }}
        >
          <input
            value={userInput}
            onChange={(e) => setUserInput(e.target.value)}
            placeholder="Describe your incident in normal language..."
          />
          <button type="submit" disabled={!canSend}>
            {sending ? "..." : "Send"}
          </button>
        </form>
        {error ? <div className="error">{error}</div> : null}
      </main>
    </div>
  );
}
