"use client";

import { motion } from "framer-motion";
import { AlertTriangle, Check, Copy, FileText, Image as ImageIcon, Search, Sparkles, Zap } from "lucide-react";
import { useState } from "react";
import { figureSrc } from "@/lib/api";
import type { ChatMessage, Source } from "@/lib/types";
import { Markdown } from "./Markdown";

const fmtMs = (ms?: number) => (ms == null ? "–" : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      className="icon-btn h-7 w-7"
      title="Copy answer"
      onClick={() => {
        navigator.clipboard.writeText(text);
        setDone(true);
        setTimeout(() => setDone(false), 1500);
      }}
    >
      {done ? <Check className="h-3.5 w-3.5 text-ok" /> : <Copy className="h-3.5 w-3.5" />}
    </button>
  );
}

function StageLine({ msg, docCount }: { msg: ChatMessage; docCount: number }) {
  const sources = msg.response?.sources ?? [];
  const label =
    msg.stage === "retrieving"
      ? `Searching ${docCount} document${docCount === 1 ? "" : "s"}…`
      : `Read ${sources.length} source${sources.length === 1 ? "" : "s"} · writing answer…`;
  return (
    <div className="flex items-center gap-2 text-sm text-muted">
      <span className="relative flex h-2 w-2">
        <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-accent/60" />
        <span className="relative inline-flex h-2 w-2 rounded-full bg-accent" />
      </span>
      {label}
    </div>
  );
}

function Figures({ sources, onOpen }: { sources: Source[]; onOpen: (id: number) => void }) {
  const figs = sources.filter((s) => s.modality === "image" && s.figure_url);
  if (!figs.length) return null;
  return (
    <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3">
      {figs.map((f) => (
        <button
          key={f.id}
          onClick={() => onOpen(f.id)}
          className="group overflow-hidden rounded-xl border border-line bg-panel text-left transition hover:border-accent/50 hover:shadow-soft"
        >
          <div className="flex aspect-[4/3] items-center justify-center bg-white p-2">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={figureSrc(f.figure_url!)} alt={f.caption ?? "figure"} className="max-h-full max-w-full object-contain transition group-hover:scale-[1.03]" />
          </div>
          <div className="flex items-center gap-1.5 border-t border-line px-2.5 py-1.5 text-[11px] text-muted">
            <span className="rounded bg-accent/10 px-1 font-mono font-semibold text-accent">{f.id}</span>
            <span className="truncate">{f.doc_name}</span>
            <span className="ml-auto shrink-0 text-subtle">p.{f.page_number}</span>
          </div>
        </button>
      ))}
    </div>
  );
}

export function Message({
  msg,
  docCount,
  onOpenSource,
}: {
  msg: ChatMessage;
  docCount: number;
  onOpenSource: (messageId: string, sourceId?: number) => void;
}) {
  if (msg.sender === "user") {
    return (
      <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="flex justify-end">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-elev px-4 py-2.5 text-[15px] leading-7 text-fg">
          {msg.text}
        </div>
      </motion.div>
    );
  }

  const res = msg.response;
  const sources = res?.sources ?? [];
  const streaming = msg.stage === "retrieving" || msg.stage === "generating";
  const textSources = sources.filter((s) => s.modality === "text");
  const t = res?.timings;
  const open = (id?: number) => onOpenSource(msg.id, id);

  return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="group flex gap-3">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-accent to-fuchsia-500 text-white shadow-soft">
        <Sparkles className="h-3.5 w-3.5" />
      </div>
      <div className="min-w-0 flex-1">
        {res?.standalone_query && (
          <div className="mb-2 flex items-center gap-1.5 text-xs text-subtle">
            <Search className="h-3 w-3" /> Searched for “{res.standalone_query}”
          </div>
        )}

        {streaming && !msg.text && <StageLine msg={msg} docCount={docCount} />}

        {msg.stage === "error" ? (
          <div className="flex items-start gap-2 rounded-xl border border-bad/30 bg-bad/5 px-3 py-2 text-sm text-bad">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{msg.text}</span>
          </div>
        ) : (
          msg.text && (
            <div className={res?.guarded ? "rounded-xl border border-warn/30 bg-warn/5 px-4 py-3" : ""}>
              <Markdown text={msg.text} sources={sources} onCite={open} streaming={msg.stage === "generating"} />
            </div>
          )
        )}

        <Figures sources={sources} onOpen={open} />

        {!streaming && msg.stage !== "error" && (
          <div className="mt-3 flex flex-wrap items-center gap-2">
            {textSources.slice(0, 4).map((s) => (
              <button
                key={s.id}
                onClick={() => open(s.id)}
                className="chip max-w-[220px] transition hover:border-accent/40 hover:text-fg"
                title={`${s.doc_name} · page ${s.page_number}`}
              >
                <span className="font-mono font-semibold text-accent">{s.id}</span>
                <FileText className="h-3 w-3 shrink-0" />
                <span className="truncate">{s.doc_name}</span>
                <span className="shrink-0 text-subtle">p.{s.page_number}</span>
              </button>
            ))}
            {sources.length > 0 && (
              <button onClick={() => open()} className="chip transition hover:border-accent/40 hover:text-fg">
                {sources.some((s) => s.modality === "image") && <ImageIcon className="h-3 w-3" />}
                All {sources.length} sources
              </button>
            )}
            <div className="ml-auto flex items-center gap-1 opacity-70 transition group-hover:opacity-100">
              {t?.total_ms != null && (
                <span
                  className="flex items-center gap-1 font-mono text-[11px] text-subtle"
                  title={[
                    t.rewrite_ms != null && `query rewrite ${fmtMs(t.rewrite_ms)}`,
                    `retrieval ${fmtMs(t.retrieval_ms)} (embed ${fmtMs(t.embed_ms)}, rerank ${fmtMs(t.rerank_ms)})`,
                    `first token ${fmtMs(t.ttft_ms)}`,
                    `total ${fmtMs(t.total_ms)}`,
                    res?.provider && `model ${res.provider}`,
                  ]
                    .filter(Boolean)
                    .join("\n")}
                >
                  <Zap className="h-3 w-3" />
                  {fmtMs(t.retrieval_ms)} retrieval · {fmtMs(t.ttft_ms)} first token · {fmtMs(t.total_ms)}
                </span>
              )}
              <CopyButton text={msg.text} />
            </div>
          </div>
        )}
      </div>
    </motion.div>
  );
}
