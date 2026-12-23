"use client";

import { MessageSquare, Moon, MoreHorizontal, PanelLeftClose, Pencil, Plus, Search, Sun, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { ChatThread, Health } from "@/lib/types";

function group(threads: ChatThread[]) {
  const now = Date.now();
  const day = 86_400_000;
  const out: Record<string, ChatThread[]> = { Today: [], "Previous 7 days": [], Older: [] };
  for (const t of threads) {
    const ts = Date.parse((t.updated_at || t.created_at || "").replace(" ", "T") + "Z");
    const age = Number.isNaN(ts) ? 0 : now - ts;
    (age < day ? out.Today : age < 7 * day ? out["Previous 7 days"] : out.Older).push(t);
  }
  return Object.entries(out).filter(([, v]) => v.length);
}

export function Sidebar({
  threads,
  activeId,
  health,
  dark,
  onToggleTheme,
  onSelect,
  onNew,
  onRename,
  onDelete,
  onCollapse,
}: {
  threads: ChatThread[];
  activeId: string;
  health: Health | null;
  dark: boolean;
  onToggleTheme: () => void;
  onSelect: (id: string) => void;
  onNew: () => void;
  onRename: (id: string, title: string) => void;
  onDelete: (id: string) => void;
  onCollapse: () => void;
}) {
  const [filter, setFilter] = useState("");
  const [menu, setMenu] = useState<string | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");

  useEffect(() => {
    const close = () => setMenu(null);
    window.addEventListener("click", close);
    return () => window.removeEventListener("click", close);
  }, []);

  const groups = useMemo(
    () => group(threads.filter((t) => t.title.toLowerCase().includes(filter.toLowerCase()))),
    [threads, filter],
  );

  const llm = health?.llm ?? "";
  const llmLabel = !health ? "Backend offline" : llm === "extractive" ? "Extractive mode (no LLM)" : llm.replace(/^(\w+):/, "$1 · ");

  return (
    <aside className="flex h-full w-[264px] shrink-0 flex-col border-r border-line bg-panel/60">
      <div className="flex h-14 items-center justify-between px-3">
        <div className="flex items-center gap-2 px-1">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-accent to-fuchsia-500 font-bold text-white shadow-soft">
            R
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-tight">Recall</div>
            <div className="text-[10px] text-subtle">multimodal document Q&amp;A</div>
          </div>
        </div>
        <button className="icon-btn" onClick={onCollapse} title="Collapse sidebar">
          <PanelLeftClose className="h-4 w-4" />
        </button>
      </div>

      <div className="space-y-2 px-3">
        <button className="btn-outline w-full justify-start" onClick={onNew}>
          <Plus className="h-4 w-4" /> New chat
          <kbd className="ml-auto rounded border border-line px-1 font-mono text-[10px] text-subtle">Ctrl K</kbd>
        </button>
        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-subtle" />
          <input
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Search chats"
            className="w-full rounded-lg border border-transparent bg-elev py-1.5 pl-8 pr-2 text-sm outline-none placeholder:text-subtle focus:border-line"
          />
        </div>
      </div>

      <nav className="mt-3 flex-1 overflow-y-auto px-2 pb-3">
        {groups.length === 0 && <p className="px-3 py-6 text-center text-xs text-subtle">No chats yet</p>}
        {groups.map(([label, items]) => (
          <div key={label} className="mb-3">
            <div className="px-2 pb-1 text-[11px] font-medium text-subtle">{label}</div>
            {items.map((t) => {
              const active = t.id === activeId;
              return (
                <div
                  key={t.id}
                  onClick={() => editing !== t.id && onSelect(t.id)}
                  className={`group relative flex cursor-pointer items-center gap-2 rounded-lg px-2 py-1.5 text-sm transition ${
                    active ? "bg-elev text-fg" : "text-muted hover:bg-elev/70 hover:text-fg"
                  }`}
                >
                  <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-60" />
                  {editing === t.id ? (
                    <input
                      autoFocus
                      value={draft}
                      onChange={(e) => setDraft(e.target.value)}
                      onBlur={() => {
                        if (draft.trim()) onRename(t.id, draft.trim());
                        setEditing(null);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                        if (e.key === "Escape") setEditing(null);
                      }}
                      className="min-w-0 flex-1 rounded border border-accent/50 bg-panel px-1 text-sm outline-none"
                    />
                  ) : (
                    <span className="min-w-0 flex-1 truncate">{t.title}</span>
                  )}
                  <button
                    className={`rounded p-0.5 text-subtle hover:text-fg ${menu === t.id ? "opacity-100" : "opacity-0 group-hover:opacity-100"}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      setMenu(menu === t.id ? null : t.id);
                    }}
                    aria-label="Chat options"
                  >
                    <MoreHorizontal className="h-4 w-4" />
                  </button>
                  {menu === t.id && (
                    <div onClick={(e) => e.stopPropagation()} className="absolute right-1 top-8 z-30 w-36 rounded-xl border border-line bg-panel p-1 shadow-pop">
                      <button
                        className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-sm hover:bg-elev"
                        onClick={() => {
                          setMenu(null);
                          setEditing(t.id);
                          setDraft(t.title);
                        }}
                      >
                        <Pencil className="h-3.5 w-3.5" /> Rename
                      </button>
                      <button
                        className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-sm text-bad hover:bg-bad/10"
                        onClick={() => {
                          setMenu(null);
                          if (confirm(`Delete “${t.title}” and its documents?`)) onDelete(t.id);
                        }}
                      >
                        <Trash2 className="h-3.5 w-3.5" /> Delete
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        ))}
      </nav>

      <div className="flex items-center gap-2 border-t border-line px-3 py-2.5">
        <span className={`h-2 w-2 shrink-0 rounded-full ${!health ? "bg-bad" : llm === "extractive" ? "bg-warn" : "bg-ok"}`} />
        <span className="min-w-0 flex-1 truncate text-[11px] text-subtle" title={llm}>
          {llmLabel}
        </span>
        <button className="icon-btn h-7 w-7" onClick={onToggleTheme} title="Toggle theme">
          {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
        </button>
      </div>
    </aside>
  );
}
