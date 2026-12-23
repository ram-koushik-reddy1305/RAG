"use client";

import { ArrowUp, Paperclip, Square } from "lucide-react";
import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";

export interface ComposerHandle {
  focus: () => void;
}

export const Composer = forwardRef<
  ComposerHandle,
  {
    value: string;
    onChange: (v: string) => void;
    onSubmit: () => void;
    onStop: () => void;
    onAttach: () => void;
    busy: boolean;
    disabledReason?: string;
    hint?: string;
  }
>(function Composer({ value, onChange, onSubmit, onStop, onAttach, busy, disabledReason, hint }, ref) {
  const ta = useRef<HTMLTextAreaElement>(null);
  useImperativeHandle(ref, () => ({ focus: () => ta.current?.focus() }));

  useEffect(() => {
    const el = ta.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [value]);

  const canSend = !busy && !disabledReason && value.trim().length > 0;

  return (
    <div className="mx-auto w-full max-w-3xl">
      <div className="rounded-2xl border border-line bg-panel shadow-soft transition focus-within:border-accent/50 focus-within:ring-4 focus-within:ring-accent/10">
        <textarea
          ref={ta}
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              if (canSend) onSubmit();
            }
          }}
          placeholder={disabledReason ?? "Ask anything about your documents…"}
          className="block w-full resize-none bg-transparent px-4 pb-1 pt-3.5 text-[15px] leading-6 outline-none placeholder:text-subtle"
        />
        <div className="flex items-center justify-between px-2 pb-2">
          <button className="icon-btn" onClick={onAttach} title="Add PDFs or images (or paste / drop)">
            <Paperclip className="h-4 w-4" />
          </button>
          <div className="flex items-center gap-2">
            {hint && <span className="hidden text-[11px] text-subtle sm:inline">{hint}</span>}
            {busy ? (
              <button onClick={onStop} className="flex h-8 w-8 items-center justify-center rounded-lg bg-fg text-bg transition hover:opacity-80" title="Stop">
                <Square className="h-3 w-3 fill-current" />
              </button>
            ) : (
              <button
                onClick={onSubmit}
                disabled={!canSend}
                className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent text-accent-fg transition hover:bg-accent/90 disabled:bg-elev disabled:text-subtle"
                title="Send (Enter)"
              >
                <ArrowUp className="h-4 w-4" strokeWidth={2.5} />
              </button>
            )}
          </div>
        </div>
      </div>
      <p className="mt-2 text-center text-[11px] text-subtle">
        Answers cite their sources. Click a <span className="font-mono text-accent">[n]</span> to inspect the exact passage.
      </p>
    </div>
  );
});
