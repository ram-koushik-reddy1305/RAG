"use client";

import { AlertTriangle, Check, FileText, Image as ImageIcon, Loader2, Plus, X } from "lucide-react";
import type { DocumentInfo } from "@/lib/types";

export interface PendingUpload {
  id: string;
  names: string[];
  progress: number; // 0..1 bytes sent; 1 => server is indexing
  error?: string;
}

export function DocumentBar({
  documents,
  selected,
  pending,
  onToggle,
  onToggleAll,
  onDelete,
  onAdd,
  onDismissError,
}: {
  documents: DocumentInfo[];
  selected: string[];
  pending: PendingUpload[];
  onToggle: (name: string) => void;
  onToggleAll: () => void;
  onDelete: (name: string) => void;
  onAdd: () => void;
  onDismissError: (id: string) => void;
}) {
  if (!documents.length && !pending.length) return null;
  const allOn = documents.length > 0 && selected.length === documents.length;

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {documents.length > 1 && (
        <button onClick={onToggleAll} className="chip transition hover:text-fg">
          {allOn ? "Deselect all" : "Select all"}
        </button>
      )}
      {documents.map((d) => {
        const on = selected.includes(d.doc_name);
        const Icon = d.kind === "image" ? ImageIcon : FileText;
        const stats =
          d.kind === "image"
            ? "image"
            : `${d.pages ?? "?"} pages · ${d.chunk_count} passages · ${d.figure_count} figures`;
        return (
          <div
            key={d.doc_name}
            className={`group flex items-center gap-1.5 rounded-full border py-1 pl-1.5 pr-1 text-xs transition ${
              on ? "border-accent/40 bg-accent/10 text-fg" : "border-line bg-panel text-subtle hover:text-muted"
            }`}
            title={`${d.doc_name}\n${stats}${d.scanned_warning ? "\nLittle extractable text (scanned PDF?)" : ""}`}
          >
            <button onClick={() => onToggle(d.doc_name)} className="flex items-center gap-1.5">
              <span
                className={`flex h-4 w-4 items-center justify-center rounded-full border ${
                  on ? "border-accent bg-accent text-accent-fg" : "border-line"
                }`}
              >
                {on && <Check className="h-2.5 w-2.5" strokeWidth={3} />}
              </span>
              <Icon className="h-3 w-3" />
              <span className="max-w-[180px] truncate">{d.doc_name}</span>
              {d.scanned_warning && <AlertTriangle className="h-3 w-3 text-warn" />}
            </button>
            <button
              onClick={() => confirm(`Remove ${d.doc_name} from this chat?`) && onDelete(d.doc_name)}
              className="rounded-full p-0.5 opacity-0 transition hover:bg-bad/10 hover:text-bad group-hover:opacity-100"
              aria-label={`Remove ${d.doc_name}`}
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        );
      })}
      {pending.map((p) =>
        p.error ? (
          <div key={p.id} className="flex items-center gap-1.5 rounded-full border border-bad/30 bg-bad/5 px-2.5 py-1 text-xs text-bad">
            <AlertTriangle className="h-3 w-3" />
            <span className="max-w-[320px] truncate" title={p.error}>
              {p.error}
            </span>
            <button onClick={() => onDismissError(p.id)} aria-label="Dismiss">
              <X className="h-3 w-3" />
            </button>
          </div>
        ) : (
          <div key={p.id} className="relative flex items-center gap-1.5 overflow-hidden rounded-full border border-line bg-panel px-2.5 py-1 text-xs text-muted">
            <span className="absolute inset-y-0 left-0 bg-accent/10 transition-all" style={{ width: `${Math.round(p.progress * 100)}%` }} />
            <Loader2 className="relative h-3 w-3 animate-spin text-accent" />
            <span className="relative max-w-[220px] truncate">
              {p.progress < 1 ? "Uploading" : "Indexing"} {p.names.length > 1 ? `${p.names.length} files` : p.names[0]}
            </span>
          </div>
        ),
      )}
      <button onClick={onAdd} className="chip transition hover:border-accent/40 hover:text-fg">
        <Plus className="h-3 w-3" /> Add
      </button>
    </div>
  );
}
