import { type FormEvent, useRef, useState } from "react";
import type { SSEActions, SSEState } from "../hooks/useSSE";
import AgentTimeline from "./AgentTimeline";
import MarkdownRenderer from "./MarkdownRenderer";
import { SparkleIcon, CopyIcon, SendIcon } from "./Icons";

interface ChatInterfaceProps extends SSEState, SSEActions {}

export default function ChatInterface({
  answer,
  steps,
  done,
  isStreaming,
  error,
  startStream,
  stopStream,
}: ChatInterfaceProps) {
  const [input, setInput] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const chatContainerRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const q = input.trim();
    if (!q || isStreaming) return;
    setInput("");
    startStream(q);
    requestAnimationFrame(scrollToBottom);
  };

  const handleCopy = async () => {
    if (!answer) return;
    try {
      await navigator.clipboard.writeText(answer);
    } catch {
      // Clipboard not available
    }
  };

  return (
    <div className="flex flex-col h-full">
      <header className="shrink-0 border-b border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900 px-5 py-3">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-lg font-bold text-gray-900 dark:text-gray-100">
              NovaAgent
            </h1>
            <p className="text-xs text-gray-500 dark:text-gray-400">
              Multi-agent reasoning system
            </p>
          </div>
          {done && (
            <div className="hidden sm:flex items-center gap-3 text-xs text-gray-500 dark:text-gray-400">
              <span>
                Confidence:{" "}
                <span
                  className={`font-semibold ${
                    done.confidence_score >= 0.8
                      ? "text-emerald-600 dark:text-emerald-400"
                      : done.confidence_score >= 0.5
                        ? "text-amber-600 dark:text-amber-400"
                        : "text-rose-600 dark:text-rose-400"
                  }`}
                >
                  {(done.confidence_score * 100).toFixed(0)}%
                </span>
              </span>
              <span>{done.iteration} iteration{done.iteration !== 1 ? "s" : ""}</span>
              <span>{done.elapsed_seconds.toFixed(1)}s</span>
            </div>
          )}
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        <aside className="hidden md:block w-72 shrink-0 border-r border-gray-200 dark:border-gray-700 p-3 overflow-y-auto bg-gray-50/50 dark:bg-gray-900/50">
          <AgentTimeline steps={steps} isStreaming={isStreaming} />
        </aside>

        <div
          ref={chatContainerRef}
          className="flex-1 overflow-y-auto px-4 py-4 space-y-4 scroll-smooth"
        >
          {!answer && !isStreaming && !error && (
            <div className="flex flex-col items-center justify-center h-full text-center text-gray-400 dark:text-gray-500">
              <SparkleIcon className="mb-4 text-gray-300 dark:text-gray-600" />
              <p className="text-lg font-medium">Ask NovaAgent anything</p>
              <p className="text-sm mt-1 max-w-md">
                Decomposes queries, retrieves knowledge, reasons step-by-step,
                executes code, and validates answers — all autonomously.
              </p>
            </div>
          )}

          {(answer || isStreaming) && (
            <div className="max-w-3xl mx-auto">
              <div className="rounded-xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900 p-4 shadow-sm">
                <div className="flex items-start justify-between mb-2">
                  <span className="text-xs font-semibold text-gray-500 dark:text-gray-400 uppercase tracking-wider">
                    NovaAgent
                  </span>
                  {!isStreaming && answer && (
                    <button
                      type="button"
                      onClick={handleCopy}
                      className="text-xs text-gray-400 hover:text-gray-600 dark:hover:text-gray-300 transition-colors flex items-center gap-1"
                      aria-label="Copy answer"
                    >
                      <CopyIcon />
                      Copy
                    </button>
                  )}
                </div>
                <div className="prose prose-sm dark:prose-invert max-w-none break-words text-gray-800 dark:text-gray-200">
                  <MarkdownRenderer content={answer} />
                  {isStreaming && (
                    <span className="inline-block w-1.5 h-4 ml-0.5 bg-blue-500 animate-pulse" />
                  )}
                </div>
              </div>
            </div>
          )}

          {error && (
            <div className="max-w-3xl mx-auto">
              <div className="rounded-xl border border-rose-200 dark:border-rose-800 bg-rose-50 dark:bg-rose-950/50 p-4 text-sm text-rose-700 dark:text-rose-300">
                <strong>Error:</strong> {error}
              </div>
            </div>
          )}

          <div className="md:hidden max-w-3xl mx-auto">
            <AgentTimeline steps={steps} isStreaming={isStreaming} />
          </div>

          <div ref={messagesEndRef} />
        </div>
      </div>

      <footer className="shrink-0 border-t border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900 px-4 py-3">
        <form onSubmit={handleSubmit} className="max-w-3xl mx-auto flex gap-2">
          <input
            ref={inputRef}
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask NovaAgent anything..."
            disabled={isStreaming}
            aria-label="Your question"
            className="flex-1 min-w-0 rounded-xl border border-gray-300 dark:border-gray-600 bg-gray-50 dark:bg-gray-800 px-4 py-2.5 text-sm text-gray-900 dark:text-gray-100 placeholder-gray-400 dark:placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent disabled:opacity-50 transition-colors"
          />

          {isStreaming ? (
            <button
              type="button"
              onClick={stopStream}
              className="shrink-0 rounded-xl bg-red-500 hover:bg-red-600 text-white px-4 py-2.5 text-sm font-medium transition-colors flex items-center gap-1.5"
              aria-label="Stop streaming"
            >
              <span className="w-2 h-2 rounded-sm bg-white inline-block" />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              aria-label="Send message"
              className="shrink-0 rounded-xl bg-blue-600 hover:bg-blue-700 disabled:bg-gray-300 dark:disabled:bg-gray-700 text-white px-5 py-2.5 text-sm font-medium transition-colors disabled:cursor-not-allowed flex items-center gap-1.5"
            >
              <SendIcon />
              Send
            </button>
          )}
        </form>
      </footer>
    </div>
  );
}
