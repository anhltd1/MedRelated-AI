import type { DrugSource, Message } from "./types";

const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://localhost:8000";

interface StreamChatParams {
  message: string;
  history: Message[];
  onToken: (token: string) => void;
  onSources: (sources: DrugSource[]) => void;
  onDone: () => void;
  onError: (message: string) => void;
}

/**
 * Calls POST /api/chat and parses the SSE stream.
 *
 * SSE protocol:
 *   event: sources   data: {"drugs": [...]}
 *   event: token     data: {"content": "..."}
 *   event: error     data: {"message": "..."}
 *   event: done      data: {}
 */
export async function streamChat({
  message,
  history,
  onToken,
  onSources,
  onDone,
  onError,
}: StreamChatParams): Promise<void> {
  let response: Response;

  try {
    response = await fetch(`${BACKEND_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        history: history.map((m) => ({ role: m.role, content: m.content })),
      }),
    });
  } catch (err) {
    onError(`Cannot reach the backend: ${err}`);
    return;
  }

  if (!response.ok) {
    onError(`Server returned HTTP ${response.status}`);
    return;
  }

  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // SSE events are separated by double newlines
      const rawEvents = buffer.split("\n\n");
      buffer = rawEvents.pop() ?? "";

      for (const raw of rawEvents) {
        if (!raw.trim()) continue;

        let eventType = "";
        let eventData = "";

        for (const line of raw.split("\n")) {
          if (line.startsWith("event: ")) eventType = line.slice(7).trim();
          else if (line.startsWith("data: ")) eventData = line.slice(6).trim();
        }

        if (!eventType || !eventData) continue;

        try {
          const payload = JSON.parse(eventData);
          if (eventType === "sources") onSources(payload.drugs);
          else if (eventType === "token") onToken(payload.content);
          else if (eventType === "done") onDone();
          else if (eventType === "error") onError(payload.message);
        } catch {
          console.error("Failed to parse SSE payload:", eventData);
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}
