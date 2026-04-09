import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import SourcesPanel from "./SourcesPanel";
import type { Message } from "@/lib/types";

interface Props {
  message: Message;
}

export default function ChatMessage({ message }: Props) {
  const isUser = message.role === "user";

  return (
    <div className={`flex items-start gap-3 px-4 py-2 ${isUser ? "flex-row-reverse" : ""}`}>
      {/* Avatar */}
      <div
        className={`flex-shrink-0 w-8 h-8 rounded-full flex items-center justify-center text-xs font-bold ${
          isUser ? "bg-indigo-500 text-white" : "bg-blue-600 text-white"
        }`}
      >
        {isUser ? "You" : "AI"}
      </div>

      {/* Bubble */}
      <div
        className={`max-w-[75%] rounded-2xl px-4 py-3 ${
          isUser
            ? "bg-indigo-600 text-white rounded-tr-sm"
            : "bg-slate-700 text-slate-100 rounded-tl-sm"
        }`}
      >
        {isUser ? (
          <p className="text-sm whitespace-pre-wrap">{message.content}</p>
        ) : (
          <>
            <div
              className={`prose prose-invert prose-sm max-w-none
                prose-p:my-1 prose-ul:my-1 prose-ol:my-1 prose-li:my-0
                prose-table:text-xs prose-th:px-2 prose-td:px-2
                ${message.isStreaming ? "after:inline-block after:w-0.5 after:h-4 after:ml-0.5 after:bg-blue-400 after:animate-pulse after:align-middle" : ""}
              `}
            >
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {message.content || "\u00a0"}
              </ReactMarkdown>
            </div>

            {message.sources && <SourcesPanel sources={message.sources} />}
          </>
        )}
      </div>
    </div>
  );
}
