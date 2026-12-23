"use client";

import { AnimatePresence, motion } from "framer-motion";
import { FileUp, PanelLeftOpen, PanelRight } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Composer, type ComposerHandle } from "@/components/Composer";
import { DocumentBar, type PendingUpload } from "@/components/DocumentBar";
import { Suggestions, UploadHero } from "@/components/EmptyState";
import { Message } from "@/components/Message";
import { Sidebar } from "@/components/Sidebar";
import { SourcesPanel } from "@/components/SourcesPanel";
import { api, askStream } from "@/lib/api";
import type { ChatMessage, ChatThread, DocumentInfo, Health } from "@/lib/types";

const ACCEPT = ".pdf,.png,.jpg,.jpeg,.webp,.bmp,.gif,.tiff";
const now = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const uid = () => Math.random().toString(36).slice(2, 10);

export default function Page() {
  const [threads, setThreads] = useState<ChatThread[]>([]);
  const [activeId, setActiveId] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [pending, setPending] = useState<PendingUpload[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [panel, setPanel] = useState<{ messageId: string; focusId?: number } | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [dark, setDark] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [dragging, setDragging] = useState(false);
  const [hasSamples, setHasSamples] = useState(false);
  const [samplesLoading, setSamplesLoading] = useState(false);

  const fileInput = useRef<HTMLInputElement>(null);
  const composer = useRef<ComposerHandle>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const stickToBottom = useRef(true);

  // ---------------------------------------------------------------- bootstrap
  useEffect(() => {
    setDark(document.documentElement.classList.contains("dark"));
    // Poll health: every 15 s when up, every 3 s while the backend is unreachable.
    let timer: ReturnType<typeof setTimeout>;
    const ping = () =>
      api
        .health()
        .then((h) => {
          setHealth(h);
          timer = setTimeout(ping, 15000);
        })
        .catch(() => {
          setHealth(null);
          timer = setTimeout(ping, 3000);
        });
    ping();
    api.samples().then((s) => setHasSamples(s.length > 0)).catch(() => {});
    (async () => {
      try {
        const list = await api.threads();
        setThreads(list);
        if (list.length) setActiveId(list[0].id);
        else {
          const t = await api.createThread();
          setThreads([t]);
          setActiveId(t.id);
        }
      } catch {
        /* backend offline: health dot shows it */
      }
    })();
    return () => clearTimeout(timer);
  }, []);

  const toggleTheme = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.classList.toggle("dark", next);
    localStorage.setItem("theme", next ? "dark" : "light");
  };

  const refreshThreads = useCallback(() => api.threads().then(setThreads).catch(() => {}), []);

  const refreshDocs = useCallback(async (id: string, selectNew: string[] = []) => {
    const docs = await api.documents(id);
    setDocuments(docs);
    setSelected((prev) => {
      const names = new Set(docs.map((d) => d.doc_name));
      return Array.from(new Set([...prev.filter((n) => names.has(n)), ...selectNew.filter((n) => names.has(n))]));
    });
    return docs;
  }, []);

  // ------------------------------------------------------------- thread load
  useEffect(() => {
    if (!activeId) return;
    abortRef.current?.abort();
    setPanel(null);
    setPending([]);
    let cancelled = false;
    (async () => {
      try {
        const [msgs, docs, used] = await Promise.all([api.messages(activeId), api.documents(activeId), api.threadDocs(activeId)]);
        if (cancelled) return;
        setMessages(msgs);
        setDocuments(docs);
        const names = new Set(docs.map((d) => d.doc_name));
        const keep = used.filter((n) => names.has(n));
        setSelected(keep.length ? keep : docs.map((d) => d.doc_name));
        stickToBottom.current = true;
      } catch {
        if (!cancelled) setMessages([]);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeId]);

  // ---------------------------------------------------------------- scroll
  useEffect(() => {
    const el = scroller.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  // ---------------------------------------------------------------- uploads
  const upload = useCallback(
    async (files: File[]) => {
      if (!files.length || !activeId) return;
      const ok = files.filter((f) => ACCEPT.split(",").some((ext) => f.name.toLowerCase().endsWith(ext)));
      const id = uid();
      if (ok.length < files.length) {
        setPending((p) => [...p, { id: uid(), names: [], progress: 0, error: "Only PDF and image files are supported." }]);
      }
      if (!ok.length) return;
      setPending((p) => [...p, { id, names: ok.map((f) => f.name), progress: 0 }]);
      try {
        const res = await api.upload(activeId, ok, (fr) =>
          setPending((p) => p.map((x) => (x.id === id ? { ...x, progress: fr } : x))),
        );
        setPending((p) => p.filter((x) => x.id !== id));
        await refreshDocs(activeId, res.map((r) => r.doc_name));
      } catch (e) {
        setPending((p) => p.map((x) => (x.id === id ? { ...x, error: (e as Error).message } : x)));
      }
    },
    [activeId, refreshDocs],
  );

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const files = Array.from(e.clipboardData?.files ?? []).map((f) =>
        f.name && f.name !== "image.png" ? f : new File([f], `pasted-${Date.now()}.${f.type.split("/")[1] || "png"}`, { type: f.type }),
      );
      if (files.length) {
        e.preventDefault();
        upload(files);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [upload]);

  const loadSamples = useCallback(async () => {
    if (!activeId) return;
    setSamplesLoading(true);
    try {
      const res = await api.loadSamples(activeId);
      await refreshDocs(activeId, res.map((r) => r.doc_name));
    } catch (e) {
      setPending((p) => [...p, { id: uid(), names: [], progress: 0, error: (e as Error).message }]);
    } finally {
      setSamplesLoading(false);
    }
  }, [activeId, refreshDocs]);

  // --------------------------------------------------------------- threads
  const newChat = useCallback(async () => {
    try {
      const t = await api.createThread();
      setThreads((ts) => [t, ...ts]);
      setActiveId(t.id);
      setMessages([]);
      setDocuments([]);
      setSelected([]);
      setTimeout(() => composer.current?.focus(), 50);
    } catch {
      /* offline */
    }
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        newChat();
      }
      if (e.key === "Escape") setPanel(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [newChat]);

  const deleteThread = async (id: string) => {
    await api.deleteThread(id).catch(() => {});
    const rest = threads.filter((t) => t.id !== id);
    setThreads(rest);
    if (id === activeId) {
      if (rest.length) setActiveId(rest[0].id);
      else newChat();
    }
  };

  // ------------------------------------------------------------------- ask
  const send = async (text?: string) => {
    const query = (text ?? input).trim();
    if (!query || busy || !selected.length) return;
    setInput("");
    setBusy(true);
    stickToBottom.current = true;

    const aId = `a-${uid()}`;
    setMessages((m) => [
      ...m,
      { id: `u-${uid()}`, sender: "user", text: query, timestamp: now() },
      { id: aId, sender: "assistant", text: "", timestamp: now(), stage: "retrieving" },
    ]);
    const patch = (fn: (m: ChatMessage) => ChatMessage) => setMessages((ms) => ms.map((m) => (m.id === aId ? fn(m) : m)));

    // Tokens can arrive faster than React should re-render markdown;
    // buffer them and flush once per animation frame.
    let buf = "";
    let raf = 0;
    const flush = () => {
      raf = 0;
      if (!buf) return;
      const chunk = buf;
      buf = "";
      patch((m) => ({ ...m, text: m.text + chunk }));
    };

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      await askStream(
        activeId,
        query,
        selected,
        {
          onStage: (stage) => patch((m) => ({ ...m, stage })),
          onSources: (d) =>
            patch((m) => ({
              ...m,
              response: { answer: "", guarded: false, error: null, ...d, timings: d.timings },
            })),
          onToken: (t) => {
            buf += t;
            if (!raf) raf = requestAnimationFrame(flush);
          },
          onDone: (res) => {
            cancelAnimationFrame(raf);
            buf = "";
            patch((m) => ({ ...m, text: res.answer, response: res, stage: "done" }));
          },
          onError: (message) => patch((m) => ({ ...m, text: message, stage: "error" })),
        },
        ctrl.signal,
      );
    } catch (e) {
      if ((e as Error).name === "AbortError") {
        flush();
        patch((m) => ({ ...m, stage: "done", text: m.text || "_Stopped._" }));
      } else {
        patch((m) => ({ ...m, stage: "error", text: (e as Error).message || "Could not reach the backend." }));
      }
    } finally {
      setBusy(false);
      abortRef.current = null;
      refreshThreads();
    }
  };

  // ------------------------------------------------------------------ view
  const panelMsg = panel ? messages.find((m) => m.id === panel.messageId) : undefined;
  const panelQuery = useMemo(() => {
    if (!panelMsg) return "";
    const i = messages.indexOf(panelMsg);
    return panelMsg.response?.standalone_query || messages[i - 1]?.text || "";
  }, [panelMsg, messages]);
  const activeTitle = threads.find((t) => t.id === activeId)?.title ?? "New chat";
  const lastAnswer = [...messages].reverse().find((m) => m.sender === "assistant" && m.response);

  const disabledReason = !documents.length
    ? "Upload a document to start asking questions…"
    : !selected.length
      ? "Select at least one document above…"
      : undefined;

  return (
    <div
      className="flex h-screen w-full overflow-hidden"
      onDragEnter={(e) => {
        if (e.dataTransfer.types.includes("Files")) setDragging(true);
      }}
    >
      <input
        ref={fileInput}
        type="file"
        multiple
        accept={ACCEPT}
        className="hidden"
        onChange={(e) => {
          upload(Array.from(e.target.files ?? []));
          e.target.value = "";
        }}
      />

      <AnimatePresence initial={false}>
        {sidebarOpen && (
          <motion.div initial={{ width: 0 }} animate={{ width: 264 }} exit={{ width: 0 }} transition={{ duration: 0.2 }} className="overflow-hidden">
            <Sidebar
              threads={threads}
              activeId={activeId}
              health={health}
              dark={dark}
              onToggleTheme={toggleTheme}
              onSelect={setActiveId}
              onNew={newChat}
              onRename={(id, title) => {
                setThreads((ts) => ts.map((t) => (t.id === id ? { ...t, title } : t)));
                api.renameThread(id, title).catch(() => {});
              }}
              onDelete={deleteThread}
              onCollapse={() => setSidebarOpen(false)}
            />
          </motion.div>
        )}
      </AnimatePresence>

      <main className="relative flex min-w-0 flex-1 flex-col">
        <header className="flex min-h-14 flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-4 py-2">
          {!sidebarOpen && (
            <button className="icon-btn" onClick={() => setSidebarOpen(true)} title="Open sidebar">
              <PanelLeftOpen className="h-4 w-4" />
            </button>
          )}
          <h1 className="mr-2 max-w-[260px] truncate text-sm font-semibold">{activeTitle}</h1>
          <div className="min-w-0 flex-1">
            <DocumentBar
              documents={documents}
              selected={selected}
              pending={pending}
              onToggle={(n) => setSelected((s) => (s.includes(n) ? s.filter((x) => x !== n) : [...s, n]))}
              onToggleAll={() => setSelected((s) => (s.length === documents.length ? [] : documents.map((d) => d.doc_name)))}
              onDelete={async (n) => {
                await api.deleteDocument(activeId, n).catch(() => {});
                refreshDocs(activeId);
              }}
              onAdd={() => fileInput.current?.click()}
              onDismissError={(id) => setPending((p) => p.filter((x) => x.id !== id))}
            />
          </div>
          {lastAnswer && !panel && (
            <button className="icon-btn" title="Show sources" onClick={() => setPanel({ messageId: lastAnswer.id })}>
              <PanelRight className="h-4 w-4" />
            </button>
          )}
        </header>

        <div
          ref={scroller}
          className="flex-1 overflow-y-auto"
          onScroll={(e) => {
            const el = e.currentTarget;
            stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
        >
          <div className="mx-auto w-full max-w-3xl px-4 py-8">
            {messages.length === 0 ? (
              documents.length === 0 && pending.length === 0 ? (
                <UploadHero
                  onUpload={() => fileInput.current?.click()}
                  onSamples={loadSamples}
                  samplesLoading={samplesLoading}
                  hasSamples={hasSamples}
                  health={health}
                />
              ) : (
                <Suggestions documents={documents} onPick={(q) => send(q)} />
              )
            ) : (
              <div className="space-y-8">
                {messages.map((m) => (
                  <Message
                    key={m.id}
                    msg={m}
                    docCount={selected.length}
                    onOpenSource={(messageId, focusId) => setPanel({ messageId, focusId })}
                  />
                ))}
              </div>
            )}
          </div>
        </div>

        <div className="px-4 pb-4">
          <Composer
            ref={composer}
            value={input}
            onChange={setInput}
            onSubmit={() => send()}
            onStop={() => abortRef.current?.abort()}
            onAttach={() => fileInput.current?.click()}
            busy={busy}
            disabledReason={disabledReason}
            hint={selected.length ? `Searching ${selected.length} of ${documents.length} document${documents.length === 1 ? "" : "s"}` : undefined}
          />
        </div>

        <AnimatePresence>
          {dragging && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="absolute inset-0 z-50 flex items-center justify-center bg-bg/85 backdrop-blur-sm"
              onDragOver={(e) => e.preventDefault()}
              onDragLeave={(e) => {
                if (e.currentTarget === e.target) setDragging(false);
              }}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                upload(Array.from(e.dataTransfer.files));
              }}
            >
              <div className="pointer-events-none flex flex-col items-center rounded-2xl border-2 border-dashed border-accent/60 bg-panel px-16 py-12 shadow-pop">
                <FileUp className="h-8 w-8 text-accent" />
                <div className="mt-3 font-medium">Drop to add to this chat</div>
                <div className="mt-1 text-xs text-subtle">PDFs and images</div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      <AnimatePresence>
        {panel && panelMsg && (
          <SourcesPanel response={panelMsg.response} query={panelQuery} focusId={panel.focusId} onClose={() => setPanel(null)} />
        )}
      </AnimatePresence>
    </div>
  );
}
