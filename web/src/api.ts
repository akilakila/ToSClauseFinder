export interface Category {
  id: string; label: string; case_id: number; case_title: string;
  question: string; keywords: string; regex: string | null;
}
export interface Method { id: string; label: string; description: string }
export interface Meta { categories: Category[]; methods: Method[]; phrasings: { id: string; label: string }[]; llm_model: string }
export interface CorpusDoc { doc_id: number; service: string; name: string; url: string; annotated: string[] }
export interface LoadedDoc { key: string; title: string; url: string | null; source: string; n_passages: number; annotated: string[] }
export interface Hit { pidx: number; score: number; text: string; annotated: boolean; llm_judged: boolean }
export interface MethodResult { method: string; available: boolean; hits: Hit[]; annotated_ranks: number[] }
export interface SearchResponse { query: string; terms: string[]; regex: string | null; annotated: number[]; results: MethodResult[] }
export interface ScanCell { score: number; pidx: number; found: boolean | null }
export interface ScanRow { category: string; label: string; annotated: boolean | null; methods: Record<string, ScanCell | null> }
export interface ScanResponse { phrasing: string; calibrated: boolean; rows: ScanRow[] }
export type Row = Record<string, string | number | null>;
export interface Results {
  retrieval_macro: Row[]; retrieval_by_category: Row[]; detection: Row[];
  llm_retrieval: Row[]; llm_detection: Row[]; alignment: Row[];
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).detail ?? msg; } catch { /* keep status text */ }
    throw new Error(msg);
  }
  return r.json();
}
const post = <T,>(path: string, body: unknown) =>
  req<T>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  meta: () => req<Meta>("/api/meta"),
  corpus: () => req<CorpusDoc[]>("/api/corpus"),
  loadCorpus: (doc_id: number) => post<LoadedDoc>("/api/documents", { source: "corpus", doc_id }),
  loadText: (text: string, title?: string) => post<LoadedDoc>("/api/documents", { source: "text", text, title }),
  loadUrl: (url: string) => post<LoadedDoc>("/api/documents", { source: "url", url }),
  upload: (file: File) => {
    const f = new FormData();
    f.append("file", file);
    return req<LoadedDoc>("/api/documents/upload", { method: "POST", body: f });
  },
  passages: (key: string) => req<{ passages: string[]; gold: Record<string, number[]> }>(`/api/documents/${encodeURIComponent(key)}/passages`),
  search: (body: { key: string; methods: string[]; k: number; category?: string; phrasing?: string; query?: string }) =>
    post<SearchResponse>("/api/search", body),
  scan: (body: { key: string; methods: string[]; phrasing: string }) => post<ScanResponse>("/api/scan", body),
  results: () => req<Results>("/api/results"),
};
