"use client";

import { motion } from "framer-motion";
import { BookOpen, FileUp, Image as ImageIcon, Layers, Loader2, Quote, ShieldCheck, Zap } from "lucide-react";
import type { DocumentInfo, Health } from "@/lib/types";

const FEATURES = [
  { icon: Layers, title: "Hybrid retrieval", text: "Semantic + keyword search, fused and reranked by a cross-encoder." },
  { icon: Quote, title: "Cited answers", text: "Every claim links to the exact passage and page it came from." },
  { icon: ImageIcon, title: "Figures too", text: "Charts and diagrams are retrieved and shown alongside answers." },
  { icon: Zap, title: "Streams instantly", text: "Sources appear in milliseconds; the answer streams token by token." },
];

export function UploadHero({
  onUpload,
  onSamples,
  samplesLoading,
  hasSamples,
  health,
}: {
  onUpload: () => void;
  onSamples: () => void;
  samplesLoading: boolean;
  hasSamples: boolean;
  health: Health | null;
}) {
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="mx-auto flex max-w-2xl flex-col items-center pt-[10vh] text-center">
      <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
        Ask your documents <span className="bg-gradient-to-r from-accent to-fuchsia-500 bg-clip-text text-transparent">anything</span>
      </h1>
      <p className="mt-3 max-w-md text-[15px] text-muted">
        Upload PDFs or images and get grounded, cited answers in seconds.
      </p>
      <button
        onClick={onUpload}
        className="group mt-8 flex w-full flex-col items-center rounded-2xl border-2 border-dashed border-line bg-panel/50 px-6 py-10 transition hover:border-accent/50 hover:bg-accent/5"
      >
        <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-accent/10 text-accent transition group-hover:scale-105">
          <FileUp className="h-6 w-6" />
        </div>
        <div className="mt-3 text-sm font-medium">Drop files here, paste with Ctrl+V, or click to browse</div>
        <div className="mt-1 text-xs text-subtle">
          PDF, PNG, JPG, WEBP · multiple files at once{health?.demo && health.max_upload_mb ? ` · up to ${health.max_upload_mb} MB each` : ""}
        </div>
      </button>
      {hasSamples && (
        <button
          onClick={onSamples}
          disabled={samplesLoading}
          className="mt-3 inline-flex items-center gap-2 rounded-full border border-line bg-panel px-4 py-2 text-sm font-medium transition hover:border-accent/50 hover:text-accent disabled:opacity-60"
        >
          {samplesLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <BookOpen className="h-4 w-4" />}
          {samplesLoading ? "Loading sample documents…" : "No PDF handy? Try 4 sample documents"}
        </button>
      )}
      {health?.demo && (
        <p className="mt-4 flex items-center gap-1.5 text-xs text-subtle">
          <ShieldCheck className="h-3.5 w-3.5" />
          Demo: your chats are private to this browser and deleted after {health.retention_hours ?? 24} h
          {health.questions_per_day ? ` · ${health.questions_per_day} questions a day` : ""}
        </p>
      )}
      <div className="mt-8 grid w-full grid-cols-1 gap-3 text-left sm:grid-cols-2">
        {FEATURES.map((f) => (
          <div key={f.title} className="card flex gap-3 p-3.5">
            <f.icon className="mt-0.5 h-4 w-4 shrink-0 text-accent" />
            <div>
              <div className="text-sm font-medium">{f.title}</div>
              <div className="mt-0.5 text-xs leading-5 text-muted">{f.text}</div>
            </div>
          </div>
        ))}
      </div>
    </motion.div>
  );
}

export function Suggestions({ documents, onPick }: { documents: DocumentInfo[]; onPick: (q: string) => void }) {
  const first = documents[0]?.doc_name.replace(/\.[a-z]+$/i, "").replace(/[_-]+/g, " ");
  const hasFigures = documents.some((d) => d.figure_count > 0 || d.kind === "image");
  const isSamples = documents.some((d) => d.doc_name === "orion_handbook.pdf") && documents.some((d) => d.doc_name === "lumen_paper.pdf");
  const prompts = isSamples
    ? [
        "How long is paid parental leave?",
        "What does error code E07 mean and how do I fix it?",
        "Show the LUMEN architecture diagram",
        "How does LUMEN compare with ColBERTv2?",
      ]
    : [
    documents.length > 1 ? "Summarize each document in two sentences" : `Summarize ${first ?? "this document"}`,
    "What are the most important numbers and facts?",
    hasFigures ? "Show the key figures and explain what they illustrate" : "What questions does this document answer?",
    documents.length > 1 ? "Compare these documents: what do they have in common?" : "List any rules, limits or requirements it states",
      ];
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="mx-auto max-w-2xl pt-[14vh] text-center">
      <h2 className="text-2xl font-semibold tracking-tight">What would you like to know?</h2>
      <p className="mt-2 text-sm text-muted">
        {documents.length} document{documents.length === 1 ? "" : "s"} ready. Pick a starting point or ask your own question.
      </p>
      <div className="mt-8 grid grid-cols-1 gap-2.5 text-left sm:grid-cols-2">
        {prompts.map((p) => (
          <button key={p} onClick={() => onPick(p)} className="card p-3.5 text-sm text-muted transition hover:border-accent/40 hover:text-fg">
            {p}
          </button>
        ))}
      </div>
    </motion.div>
  );
}
