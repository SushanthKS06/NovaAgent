import { useMemo, useState } from "react";
import type { StepEvent } from "../hooks/useSSE";
import { BrainIcon, SearchIcon, BoltIcon, PlayIcon, CheckIcon, GearIcon } from "./Icons";

const NODE_META: Record<string, { label: string; color: string; Icon: React.ComponentType<{ className?: string }> }> = {
  orchestrator: {
    label: "Orchestrator",
    color: "border-l-blue-500 bg-blue-50 dark:bg-blue-950/40",
    Icon: BrainIcon,
  },
  retriever: {
    label: "Retriever",
    color: "border-l-amber-500 bg-amber-50 dark:bg-amber-950/40",
    Icon: SearchIcon,
  },
  reasoner: {
    label: "Reasoner",
    color: "border-l-violet-500 bg-violet-50 dark:bg-violet-950/40",
    Icon: BoltIcon,
  },
  executor: {
    label: "Executor",
    color: "border-l-emerald-500 bg-emerald-50 dark:bg-emerald-950/40",
    Icon: PlayIcon,
  },
  judge: {
    label: "Judge",
    color: "border-l-rose-500 bg-rose-50 dark:bg-rose-950/40",
    Icon: CheckIcon,
  },
};

const DEFAULT_META = {
  label: "Agent",
  color: "border-l-gray-400 bg-gray-50 dark:bg-gray-800",
  Icon: () => <span className="w-2 h-2 rounded-full bg-gray-400 inline-block" />,
};

interface AgentTimelineProps {
  steps: StepEvent[];
  isStreaming: boolean;
  className?: string;
}

export default function AgentTimeline({
  steps,
  isStreaming,
  className = "",
}: AgentTimelineProps) {
  const [collapsed, setCollapsed] = useState(false);

  const merged = useMemo(() => {
    const groups: StepEvent[] = [];
    for (const s of steps) {
      const last = groups[groups.length - 1];
      if (last && last.node === s.node) {
        last.detail = s.detail;
        continue;
      }
      groups.push({ ...s });
    }
    return groups;
  }, [steps]);

  return (
    <div
      className={`rounded-xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900 overflow-hidden ${className}`}
    >
      <button
        type="button"
        onClick={() => setCollapsed((c) => !c)}
        className="flex w-full items-center justify-between px-4 py-3 text-sm font-semibold text-gray-700 dark:text-gray-200 hover:bg-gray-50 dark:hover:bg-gray-800 transition-colors"
        aria-label={collapsed ? "Expand agent steps" : "Collapse agent steps"}
      >
        <span className="flex items-center gap-2">
          <GearIcon className="text-xs" />
          <span>Agent Steps</span>
          {isStreaming && (
            <span className="inline-flex gap-1" aria-label="Streaming in progress">
              <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-bounce [animation-delay:0ms]" />
              <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-bounce [animation-delay:150ms]" />
              <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-bounce [animation-delay:300ms]" />
            </span>
          )}
          {!isStreaming && steps.length > 0 && (
            <span className="text-xs text-gray-400 font-normal">
              ({steps.length} step{steps.length !== 1 ? "s" : ""})
            </span>
          )}
        </span>
        <svg
          className={`w-4 h-4 transition-transform ${collapsed ? "rotate-180" : ""}`}
          fill="none"
          stroke="currentColor"
          viewBox="0 0 24 24"
          aria-hidden="true"
        >
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 15l7-7 7 7" />
        </svg>
      </button>

      {!collapsed && (
        <div className="px-3 pb-3 space-y-1.5 max-h-96 overflow-y-auto">
          {merged.length === 0 && !isStreaming && (
            <p className="text-xs text-gray-400 text-center py-4">
              Waiting for a query...
            </p>
          )}
          {merged.length === 0 && isStreaming && (
            <div className="flex items-center gap-2 py-3 px-3 text-xs text-gray-400">
              <span className="w-2 h-2 rounded-full bg-blue-400 animate-pulse" />
              Waiting for first step...
            </div>
          )}
          {merged.map((step, idx) => {
            const meta = NODE_META[step.node] ?? DEFAULT_META;
            const isLast = idx === merged.length - 1;
            return (
              <div
                key={`${step.node}-${idx}`}
                className={`relative border-l-2 pl-3 py-2 pr-2 rounded-r-lg text-xs transition-all ${meta.color} ${
                  isLast && isStreaming ? "ring-1 ring-blue-300 dark:ring-blue-600" : ""
                }`}
                role="listitem"
              >
                <div className="flex items-center gap-1.5">
                  <meta.Icon className="text-xs" />
                  <span className="font-medium text-gray-700 dark:text-gray-200">
                    {meta.label}
                  </span>
                  {isLast && isStreaming && (
                    <span className="ml-auto">
                      <span className="w-1.5 h-1.5 rounded-full bg-blue-400 animate-pulse inline-block" />
                    </span>
                  )}
                </div>
                {step.detail && (
                  <p className="mt-0.5 text-gray-500 dark:text-gray-400 leading-relaxed line-clamp-2">
                    {step.detail}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
