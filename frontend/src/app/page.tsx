"use client";

import { useEffect, useRef, useState } from "react";
import { Send, FlaskConical, Trash2 } from "lucide-react";
import ChatMessage from "@/components/ChatMessage";
import ThinkingDots from "@/components/ThinkingDots";
import { streamChat } from "@/lib/api";
import type { DrugSource, Message } from "@/lib/types";

// ── tiny id helper (crypto.randomUUID not always available in older browsers) ──
function makeId(): string {
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

const SUGGESTIONS = [
  "What are the side effects of Amlodipine?",
  "Which drugs treat hypertension?",
  "Can I take Metformin with Aspirin?",
  "What ingredients does Lisinopril contain?",
];

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-scroll on new content
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isStreaming]);

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [input]);

  const handleSubmit = async () => {
    const text = input.trim();
    if (!text || isStreaming) return;

    setInput("");

    // Add user message
    const userMsg: Message = { id: makeId(), role: "user", content: text };

    // Add placeholder assistant message
    const assistantId = makeId();
    const assistantPlaceholder: Message = {
      id: assistantId,
      role: "assistant",
      content: "",
      sources: [],
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
    setIsStreaming(true);

    let contentBuffer = "";

    await streamChat({
      message: text,
      history: messages,
      onSources: (sources: DrugSource[]) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, sources } : m
          )
        );
      },
      onToken: (token: string) => {
        contentBuffer += token;
        const snapshot = contentBuffer;
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, content: snapshot } : m
          )
        );
      },
      onDone: () => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, isStreaming: false } : m
          )
        );
        setIsStreaming(false);
      },
      onError: (errMsg: string) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  content: `⚠️ Error: ${errMsg}`,
                  isStreaming: false,
                }
              : m
          )
        );
        setIsStreaming(false);
      },
    });
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="flex h-screen overflow-hidden">
      {/* ── Sidebar ─────────────────────────────────────────────── */}
      <aside className="hidden md:flex w-64 flex-col bg-slate-800 border-r border-slate-700 p-5">
        {/* Logo */}
        <div className="flex items-center gap-2 mb-8">
          <div className="w-9 h-9 rounded-xl bg-blue-600 flex items-center justify-center">
            <FlaskConical size={20} className="text-white" />
          </div>
          <div>
            <h1 className="font-bold text-white leading-tight">MedRelate AI</h1>
            <p className="text-xs text-slate-400">Graph RAG · Pharma</p>
          </div>
        </div>

        {/* Quick questions */}
        <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-3">
          Quick questions
        </p>
        <div className="flex flex-col gap-2">
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              disabled={isStreaming}
              onClick={() => {
                setInput(s);
                textareaRef.current?.focus();
              }}
              className="text-left text-xs text-slate-300 bg-slate-700 hover:bg-slate-600 disabled:opacity-40 rounded-lg px-3 py-2 transition-colors"
            >
              {s}
            </button>
          ))}
        </div>

        {/* Clear chat */}
        <div className="mt-auto">
          <button
            onClick={() => setMessages([])}
            disabled={isStreaming || messages.length === 0}
            className="flex items-center gap-2 text-xs text-slate-400 hover:text-red-400 disabled:opacity-40 transition-colors"
          >
            <Trash2 size={13} />
            Clear conversation
          </button>
        </div>
      </aside>

      {/* ── Main chat area ───────────────────────────────────────── */}
      <main className="flex flex-col flex-1 min-w-0">
        {/* Header */}
        <header className="flex-shrink-0 flex items-center justify-between px-6 py-4 border-b border-slate-700 bg-slate-800/60 backdrop-blur">
          <div className="flex items-center gap-2 md:hidden">
            <FlaskConical size={18} className="text-blue-400" />
            <span className="font-semibold">MedRelate AI</span>
          </div>
          <div className="hidden md:block" />
          <span className="text-xs text-slate-500">
            Powered by GPT-4o-mini · Neo4j Vector Search
          </span>
        </header>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto py-4 space-y-1">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center h-full text-center px-4">
              <div className="w-16 h-16 rounded-2xl bg-blue-600/20 border border-blue-500/30 flex items-center justify-center mb-4">
                <FlaskConical size={32} className="text-blue-400" />
              </div>
              <h2 className="text-xl font-bold text-white mb-2">
                Ask MedRelate AI
              </h2>
              <p className="text-slate-400 text-sm max-w-sm">
                Ask about drug side effects, ingredients, interactions, and
                diseases. Answers are grounded in your Neo4j knowledge graph.
              </p>
              <div className="mt-6 flex flex-wrap gap-2 justify-center">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    onClick={() => {
                      setInput(s);
                      textareaRef.current?.focus();
                    }}
                    className="text-xs bg-slate-700 hover:bg-slate-600 text-slate-300 px-3 py-1.5 rounded-full border border-slate-600 transition-colors"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg) => (
            <ChatMessage key={msg.id} message={msg} />
          ))}

          {isStreaming && messages[messages.length - 1]?.content === "" && (
            <ThinkingDots />
          )}

          <div ref={bottomRef} />
        </div>

        {/* Input bar */}
        <div className="flex-shrink-0 px-4 py-4 border-t border-slate-700 bg-slate-800/60">
          <div className="flex items-end gap-3 bg-slate-700 rounded-2xl px-4 py-3 focus-within:ring-2 focus-within:ring-blue-500 transition-shadow">
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isStreaming}
              placeholder="Ask about a drug, ingredient, side effect…  (Enter to send, Shift+Enter for newline)"
              className="flex-1 bg-transparent text-sm text-slate-100 placeholder-slate-500 resize-none outline-none max-h-40 disabled:opacity-60"
            />
            <button
              onClick={handleSubmit}
              disabled={isStreaming || !input.trim()}
              className="flex-shrink-0 w-9 h-9 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:bg-slate-600 flex items-center justify-center transition-colors"
            >
              <Send size={16} className="text-white" />
            </button>
          </div>
          <p className="text-center text-xs text-slate-600 mt-2">
            MedRelate AI can make mistakes. Always verify with a medical professional.
          </p>
        </div>
      </main>
    </div>
  );
}
