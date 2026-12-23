"use client";

import { memo, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import type { Source } from "@/lib/types";

/** Turn "[1]", "[1][3]", "[1, 2]" into markdown links the renderer
 *  can recognise, skipping fenced/inline code. */
function linkCitations(text: string): string {
  return text
    .split(/(```[\s\S]*?```|`[^`]*`)/g)
    .map((part, i) =>
      i % 2 === 1
        ? part
        : part
            // LaTeX-style delimiters -> remark-math delimiters
            .replace(/\\\[([\s\S]*?)\\\]/g, (_, m) => `$$${m}$$`)
            .replace(/\\\(([\s\S]*?)\\\)/g, (_, m) => `$${m}$`)
            // gpt-oss style citations: 【1】 or 【1†L3-L5】 -> [1]
            .replace(/【\s*(\d{1,2})[^】]{0,40}】/g, "[$1]")
            .replace(/\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\](?!\()/g, (_, nums: string) =>
              nums
                .split(",")
                .map((n) => `[${n.trim()}](#cite-${n.trim()})`)
                .join(""),
            ),
    )
    .join("");
}

function CitationChip({
  n,
  source,
  onOpen,
}: {
  n: number;
  source?: Source;
  onOpen?: (id: number) => void;
}) {
  const [hover, setHover] = useState(false);
  return (
    <span className="relative inline-block align-baseline" onMouseEnter={() => setHover(true)} onMouseLeave={() => setHover(false)}>
      <button
        type="button"
        onClick={() => onOpen?.(n)}
        className="cite mx-0.5 inline-flex h-[18px] min-w-[18px] -translate-y-[1px] items-center justify-center rounded-md bg-accent/10 px-1 font-mono text-[11px] font-semibold text-accent ring-1 ring-inset ring-accent/25 transition hover:bg-accent hover:text-accent-fg"
        aria-label={`Source ${n}`}
      >
        {n}
      </button>
      {hover && source && (
        <span className="pointer-events-none absolute bottom-full left-1/2 z-40 mb-2 block w-80 -translate-x-1/2 rounded-xl border border-line bg-panel p-3 text-left text-xs leading-5 text-muted shadow-pop">
          <span className="mb-1.5 flex items-center justify-between gap-2 font-medium text-fg">
            <span className="truncate">{source.doc_name}</span>
            <span className="shrink-0 text-subtle">
              {source.modality === "image" ? "figure · " : ""}p.{source.page_number ?? "?"}
            </span>
          </span>
          {source.modality === "image" && source.figure_url ? (
            <span className="block text-subtle">{source.caption || "Figure"}</span>
          ) : (
            <span className="line-clamp-5 block">{source.text}</span>
          )}
        </span>
      )}
    </span>
  );
}

function MarkdownImpl({
  text,
  sources,
  onCite,
  streaming,
}: {
  text: string;
  sources?: Source[];
  onCite?: (id: number) => void;
  streaming?: boolean;
}) {
  const byId = new Map((sources ?? []).map((s) => [s.id, s]));
  return (
    <div className={`prose-answer ${streaming ? "streaming" : ""}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, [remarkMath, { singleDollarTextMath: true }]]}
        rehypePlugins={[rehypeKatex]}
        components={{
          a({ href, children, ...props }) {
            if (href?.startsWith("#cite-")) {
              const n = Number(href.slice(6));
              return <CitationChip n={n} source={byId.get(n)} onOpen={onCite} />;
            }
            return (
              <a href={href} target="_blank" rel="noreferrer" {...props}>
                {children}
              </a>
            );
          },
        }}
      >
        {linkCitations(text)}
      </ReactMarkdown>
    </div>
  );
}

export const Markdown = memo(MarkdownImpl);
