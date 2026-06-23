import { useCallback, useEffect, useRef, useState } from "react";

// ---------------------------------------------------------------------------
// Stable session ID (persisted in localStorage)
// ---------------------------------------------------------------------------

function getOrCreateSessionId(): string {
  const KEY = "nova-session-id";
  let id = localStorage.getItem(KEY);
  if (!id) {
    id = crypto.randomUUID();
    localStorage.setItem(KEY, id);
  }
  return id;
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface StepEvent {
  node: string;
  label: string;
  detail: string;
}

export interface TokenEvent {
  text: string;
}

export interface DoneEvent {
  final_answer: string | null;
  confidence_score: number;
  steps_taken: StepEvent[];
  iteration: number;
  elapsed_seconds: number;
}

export interface ErrorEvent {
  message: string;
}

export type SSEEventData = StepEvent | TokenEvent | DoneEvent | ErrorEvent;

export interface SSEState {
  /** Accumulated answer text assembled from token events */
  answer: string;
  /** Steps taken in the current / most recent run */
  steps: StepEvent[];
  /** Response metadata populated after done event */
  done: DoneEvent | null;
  /** Whether a stream is currently active */
  isStreaming: boolean;
  /** Error message if the stream failed */
  error: string | null;
}

export interface SSEActions {
  /** Start streaming a query to the backend */
  startStream: (query: string) => Promise<void>;
  /** Abort the current stream immediately */
  stopStream: () => void;
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const SSE_ENDPOINT = "/api/v1/chat/stream";

// ---------------------------------------------------------------------------
// Hook
// ---------------------------------------------------------------------------

export function useSSE(): SSEState & SSEActions {
  const [answer, setAnswer] = useState<string>("");
  const [steps, setSteps] = useState<StepEvent[]>([]);
  const [done, setDone] = useState<DoneEvent | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const answerRef = useRef<string>("");
  const stepsRef = useRef<StepEvent[]>([]);

  // Reset all state (except we keep steps for the timeline display)
  const reset = useCallback(() => {
    setAnswer("");
    setDone(null);
    setError(null);
    answerRef.current = "";
    stepsRef.current = [];
  }, []);

  // -----------------------------------------------------------------------
  // SSE line parser
  // -----------------------------------------------------------------------

  const parseSSELine = useCallback(
    (line: string) => {
      if (!line.startsWith("data: ")) return;
      const jsonStr = line.slice(6).trim();
      if (!jsonStr) return;

      try {
        const parsed = JSON.parse(jsonStr);
        const { event, data } = parsed as {
          event: string;
          data: unknown;
        };

        switch (event) {
          case "step": {
            const step = data as StepEvent;
            stepsRef.current = [...stepsRef.current, step];
            setSteps(stepsRef.current);
            break;
          }
          case "token": {
            const token = data as string;
            answerRef.current += token;
            setAnswer(answerRef.current);
            break;
          }
          case "done": {
            const doneData = data as DoneEvent;
            setDone(doneData);
            setIsStreaming(false);
            break;
          }
          case "error": {
            const errData = data as ErrorEvent;
            setError(errData.message ?? "Unknown error");
            setIsStreaming(false);
            break;
          }
        }
      } catch {
        // Skip malformed JSON lines silently
      }
    },
    [],
  );

  // -----------------------------------------------------------------------
  // Start stream
  // -----------------------------------------------------------------------

  const startStream = useCallback(
    async (query: string) => {
      // Abort any in-flight stream
      abortRef.current?.abort();

      reset();
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const response = await fetch(SSE_ENDPOINT, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, thread_id: getOrCreateSessionId() }),
          signal: controller.signal,
        });

        if (!response.ok) {
          const text = await response.text().catch(() => "");
          throw new Error(
            `Server error ${response.status}: ${text || response.statusText}`,
          );
        }

        const reader = response.body?.getReader();
        if (!reader) throw new Error("Response body is not readable");

        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { done: streamDone, value } = await reader.read();
          if (streamDone) break;

          buffer += decoder.decode(value, { stream: true });

          // Split on double newline (SSE boundary)
          const parts = buffer.split("\n\n");
          buffer = parts.pop() ?? "";

          for (const part of parts) {
            const lines = part.split("\n");
            for (const line of lines) {
              parseSSELine(line);
            }
          }
        }

        // Flush remaining buffer
        if (buffer.trim()) {
          const lines = buffer.trim().split("\n");
          for (const line of lines) {
            parseSSELine(line);
          }
        }

        // If we never got a done/error event, streaming just ended
        setIsStreaming(false);
      } catch (err: unknown) {
        if (err instanceof DOMException && err.name === "AbortError") {
          // User stopped the stream – not an error
          setIsStreaming(false);
          return;
        }
        const message = err instanceof Error ? err.message : "Unknown error";
        setError(message);
        setIsStreaming(false);
      }
    },
    [reset, parseSSELine],
  );

  // -----------------------------------------------------------------------
  // Stop stream
  // -----------------------------------------------------------------------

  const stopStream = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
  }, []);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  return {
    answer,
    steps,
    done,
    isStreaming,
    error,
    startStream,
    stopStream,
  };
}
