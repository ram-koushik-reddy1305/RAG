import type {
  AskResponse,
  ChatMessage,
  ChatThread,
  DocumentInfo,
  Health,
  Source,
  Timings,
  UploadResponse,
} from "./types";
import { visitorId } from "./visitor";

// Empty string = same origin (the deployed build is served by the backend itself).
export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

/** fetch with the visitor id header (see lib/visitor.ts). */
const req = (path: string, init: RequestInit = {}) =>
  fetch(`${API_BASE}${path}`, { ...init, headers: { ...(init.headers ?? {}), "X-Visitor-Id": visitorId() } });

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* not JSON */
    }
    throw new Error(msg);
  }
  return res.json();
}

const enc = encodeURIComponent;

export const api = {
  health: () => req(`/health`).then((r) => handle<Health>(r)),

  threads: () => req(`/chat/threads`).then((r) => handle<ChatThread[]>(r)),
  createThread: (title = "New chat") =>
    req(`/chat/threads?title=${enc(title)}`, { method: "POST" }).then((r) => handle<ChatThread>(r)),
  renameThread: (id: string, title: string) =>
    req(`/chat/threads/${enc(id)}?title=${enc(title)}`, { method: "PUT" }).then((r) => handle(r)),
  deleteThread: (id: string) =>
    req(`/chat/threads/${enc(id)}`, { method: "DELETE" }).then((r) => handle(r)),
  messages: (id: string) =>
    req(`/chat/threads/${enc(id)}/messages`).then((r) => handle<ChatMessage[]>(r)),
  threadDocs: (id: string) =>
    req(`/chat/threads/${enc(id)}/docs`).then((r) => handle<string[]>(r)),

  documents: (sessionId: string) =>
    req(`/documents?session_id=${enc(sessionId)}`)
      .then((r) => handle<{ documents: DocumentInfo[] }>(r))
      .then((d) => d.documents),
  deleteDocument: (sessionId: string, name: string) =>
    req(`/documents/${enc(name)}?session_id=${enc(sessionId)}`, { method: "DELETE" }).then((r) =>
      handle(r),
    ),

  samples: () => req(`/documents/samples`).then((r) => handle<string[]>(r)),
  loadSamples: (sessionId: string) => {
    const form = new FormData();
    form.append("session_id", sessionId);
    return req(`/documents/samples`, { method: "POST", body: form }).then((r) => handle<UploadResponse[]>(r));
  },

  /** Upload with byte-level progress (fetch can't report upload progress). */
  upload(sessionId: string, files: File[], onProgress?: (fraction: number) => void): Promise<UploadResponse[]> {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      form.append("session_id", sessionId);
      files.forEach((f) => form.append("files", f));
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${API_BASE}/documents/upload`);
      xhr.setRequestHeader("X-Visitor-Id", visitorId());
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
      xhr.onload = () => {
        try {
          const body = JSON.parse(xhr.responseText);
          if (xhr.status >= 200 && xhr.status < 300) resolve(body);
          else reject(new Error(typeof body.detail === "string" ? body.detail : `Upload failed (${xhr.status})`));
        } catch {
          reject(new Error(`Upload failed (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error("Could not reach the backend. Is it running on " + API_BASE + "?"));
      xhr.send(form);
    });
  },
};

export interface StreamHandlers {
  onStage?: (stage: "retrieving" | "generating") => void;
  onSources?: (data: {
    sources: Source[];
    figure_urls: string[];
    routed_docs: string[];
    standalone_query: string | null;
    timings: Timings;
  }) => void;
  onToken?: (text: string) => void;
  onDone?: (res: AskResponse) => void;
  onError?: (message: string) => void;
}

/** POST /chat/ask/stream and dispatch Server-Sent Events as they arrive. */
export async function askStream(
  sessionId: string,
  query: string,
  selectedDocs: string[],
  h: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const res = await req(`/chat/ask/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ session_id: sessionId, query, selected_docs: selectedDocs }),
    signal,
  });
  if (!res.ok || !res.body) {
    await handle(res);
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      let event = "message";
      let data = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (!data) continue;
      const payload = JSON.parse(data);
      if (event === "status") h.onStage?.(payload.stage);
      else if (event === "sources") h.onSources?.(payload);
      else if (event === "token") h.onToken?.(payload.t);
      else if (event === "done") h.onDone?.(payload);
      else if (event === "error") h.onError?.(payload.message);
    }
  }
}

export const figureSrc = (path: string) => (path.startsWith("http") ? path : `${API_BASE}${path}`);
