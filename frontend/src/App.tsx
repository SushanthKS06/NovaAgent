import { useState, useEffect } from "react";
import ChatInterface from "./components/ChatInterface";
import { useSSE } from "./hooks/useSSE";
import { SunIcon, MoonIcon } from "./components/Icons";

type Theme = "light" | "dark";

export default function App() {
  const [theme, setTheme] = useState<Theme>("light");
  const sse = useSSE();

  useEffect(() => {
    const stored = localStorage.getItem("nova-theme") as Theme | null;
    if (stored) {
      setTheme(stored);
      document.documentElement.classList.toggle("dark", stored === "dark");
    } else {
      const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
      setTheme(prefersDark ? "dark" : "light");
      document.documentElement.classList.toggle("dark", prefersDark);
    }
  }, []);

  const toggleTheme = () => {
    const next = theme === "light" ? "dark" : "light";
    setTheme(next);
    document.documentElement.classList.toggle("dark", next === "dark");
    localStorage.setItem("nova-theme", next);
  };

  return (
    <div className="flex flex-col h-dvh">
      <div className="shrink-0 flex items-center justify-between px-4 py-1.5 border-b border-gray-200 dark:border-gray-700 bg-gray-100/50 dark:bg-gray-900/50">
        <span className="text-[10px] text-gray-400 dark:text-gray-500">
          {sse.isStreaming ? "Streaming..." : "Ready"}
        </span>
        <button
          type="button"
          onClick={toggleTheme}
          className="text-xs text-gray-500 dark:text-gray-400 hover:text-gray-700 dark:hover:text-gray-200 transition-colors px-2 py-0.5 rounded hover:bg-gray-200 dark:hover:bg-gray-800 flex items-center gap-1.5"
          aria-label={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
        >
          {theme === "light" ? (
            <>
              <MoonIcon />
              <span>Dark</span>
            </>
          ) : (
            <>
              <SunIcon />
              <span>Light</span>
            </>
          )}
        </button>
      </div>

      <ChatInterface {...sse} />
    </div>
  );
}
