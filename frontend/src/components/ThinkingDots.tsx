export default function ThinkingDots() {
  return (
    <div className="flex items-start gap-3 px-4 py-2">
      {/* Avatar */}
      <div className="flex-shrink-0 w-8 h-8 rounded-full bg-blue-600 flex items-center justify-center text-xs font-bold text-white">
        AI
      </div>
      <div className="flex items-center gap-1.5 bg-slate-700 rounded-2xl rounded-tl-sm px-4 py-3">
        <span className="text-slate-400 text-sm mr-1">AI is thinking</span>
        <span
          className="w-1.5 h-1.5 rounded-full bg-blue-400 animate-bounce"
          style={{ animationDelay: "0ms" }}
        />
        <span
          className="w-1.5 h-1.5 rounded-full bg-blue-400 animate-bounce"
          style={{ animationDelay: "150ms" }}
        />
        <span
          className="w-1.5 h-1.5 rounded-full bg-blue-400 animate-bounce"
          style={{ animationDelay: "300ms" }}
        />
      </div>
    </div>
  );
}
