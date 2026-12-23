"use client";

import { motion } from "framer-motion";
import { FileText, Image as ImageIcon, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { figureSrc } from "@/lib/api";
import type { AskResponse, Source } from "@/lib/types";

const STOP = new Set("the a an and or of to in on for is are was were what how why when which who does do i my me it this that with by be at from as can".split(" "));

function highlight(text: string, query: string) {
  const terms = query
    .toLowerCase()
    .split(/[^a-z0-9@.\-/]+/)
    .filter((t) => t.length > 2 && !STOP.has(t))
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!terms.length) return text;
  const re = new RegExp(`(${terms.join("|")})`, "gi");
  return text.split(re).map((part, i) => (i % 2 ? <mark key={i}>{part}</mark> : part));
}

function SourceCard({ s, query, focused }: { s: Source; query: string; focused: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    if (focused) ref.current?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [focused]);
  const pct = Math.round(s.relevance * 100);

  return (
    <div
      ref={ref}
      className={`card p-3 transition ${focused ? "border-accent/60 ring-2 ring-accent/20" : ""}`}
    >
      <div className="flex items-center gap-2 text-xs">
        <span className="flex h-5 min-w-5 items-center justify-center rounded-md bg-accent/10 px-1 font-mono font-semibold text-accent">
          {s.id}
        </span>
        {s.modality === "image" ? <ImageIcon className="h-3.5 w-3.5 text-fuchsia-500" /> : <FileText className="h-3.5 w-3.5 text-subtle" />}
        <span className="truncate font-medium text-fg">{s.doc_name}</span>
        <span className="ml-auto shrink-0 text-subtle">page {s.page_number ?? "?"}</span>
      </div>

      <div className="mt-2 flex items-center gap-2">
        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-elev">
          <div className="h-full rounded-full bg-gradient-to-r from-accent to-fuchsia-500" style={{ width: `${Math.max(pct, 3)}%` }} />
        </div>
        <span className="w-14 text-right font-mono text-[11px] text-subtle" title="Relative match score (cross-encoder rank fused with hybrid rank)">
          {s.modality === "image" ? `score ${pct}` : `${pct}%`}
        </span>
      </div>
      {(s.dense_rank || s.bm25_rank) && (
        <div className="mt-2 flex gap-1.5">
          {s.dense_rank && <span className="chip py-0.5 text-[10px]">semantic #{s.dense_rank}</span>}
          {s.bm25_rank && <span className="chip py-0.5 text-[10px]">keyword #{s.bm25_rank}</span>}
        </div>
      )}

      {s.modality === "image" && s.figure_url && (
        <a href={figureSrc(s.figure_url)} target="_blank" rel="noreferrer" className="mt-3 block overflow-hidden rounded-lg border border-line bg-white p-2">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={figureSrc(s.figure_url)} alt={s.caption ?? "figure"} className="mx-auto max-h-64 object-contain" />
        </a>
      )}
      {s.modality === "image" && s.caption && <p className="mt-2 text-xs italic text-muted">{s.caption}</p>}

      {s.modality === "text" && s.text && (
        <button onClick={() => setExpanded((e) => !e)} className="mt-2 block w-full text-left">
          <p className={`text-[13px] leading-6 text-muted ${expanded ? "" : "line-clamp-6"}`}>{highlight(s.text, query)}</p>
          {s.text.length > 400 && <span className="mt-1 block text-[11px] font-medium text-accent">{expanded ? "Show less" : "Show more"}</span>}
        </button>
      )}
    </div>
  );
}

export function SourcesPanel({
  response,
  query,
  focusId,
  onClose,
}: {
  response?: AskResponse;
  query: string;
  focusId?: number;
  onClose: () => void;
}) {
  const sources = useMemo(() => response?.sources ?? [], [response]);
  return (
    <motion.aside
      initial={{ x: 24, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      exit={{ x: 24, opacity: 0 }}
      transition={{ duration: 0.2 }}
      className="flex h-full w-[380px] shrink-0 flex-col border-l border-line bg-panel/60 backdrop-blur"
    >
      <div className="flex h-14 items-center justify-between border-b border-line px-4">
        <div>
          <div className="text-sm font-semibold">Sources</div>
          <div className="text-[11px] text-subtle">
            {sources.length} retrieved · {response?.routed_docs?.length ?? 0} document{response?.routed_docs?.length === 1 ? "" : "s"} searched
          </div>
        </div>
        <button className="icon-btn" onClick={onClose} aria-label="Close sources">
          <X className="h-4 w-4" />
        </button>
      </div>
      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {sources.length === 0 ? (
          <p className="text-sm text-subtle">No sources for this answer.</p>
        ) : (
          sources.map((s) => <SourceCard key={s.id} s={s} query={query} focused={s.id === focusId} />)
        )}
      </div>
    </motion.aside>
  );
}
