export interface DocumentInfo {
  doc_name: string;
  scanned_warning: boolean;
  kind: "pdf" | "image";
  pages: number | null;
  chunk_count: number;
  figure_count: number;
}

export interface UploadResponse {
  doc_name: string;
  kind: "pdf" | "image";
  pages: number | null;
  chunk_count: number;
  figure_count: number;
  has_text: boolean;
  scanned_warning: boolean;
  ingest_ms: number;
}

export interface Source {
  id: number;
  doc_name: string;
  page_number: number | null;
  modality: "text" | "image";
  text: string | null;
  caption: string | null;
  figure_url: string | null;
  relevance: number;
  dense_rank: number | null;
  bm25_rank: number | null;
}

export interface Timings {
  rewrite_ms?: number;
  embed_ms?: number;
  dense_ms?: number;
  bm25_ms?: number;
  rerank_ms?: number;
  figures_ms?: number;
  retrieval_ms?: number;
  ttft_ms?: number;
  generation_ms?: number;
  total_ms?: number;
}

export interface AskResponse {
  answer: string;
  sources: Source[];
  figure_urls: string[];
  guarded: boolean;
  error: string | null;
  routed_docs: string[];
  selected_docs?: string[];
  standalone_query?: string | null;
  provider?: string | null;
  timings?: Timings;
}

export type Stage = "retrieving" | "generating" | "done" | "error";

export interface ChatMessage {
  id: string;
  sender: "user" | "assistant";
  text: string;
  timestamp: string;
  response?: AskResponse;
  /** client-only, while streaming */
  stage?: Stage;
}

export interface ChatThread {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface Health {
  status: string;
  llm: string;
  models_warm: Record<string, boolean>;
  demo?: boolean;
  questions_per_day?: number | null;
  retention_hours?: number | null;
  max_upload_mb?: number;
}
