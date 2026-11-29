import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  AlertCircle,
  BookOpen,
  Check,
  ChevronDown,
  ChevronRight,
  ClipboardList,
  FileText,
  LoaderCircle,
  MessageSquareText,
  Send,
  Trash2,
  Upload,
  X,
} from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000';
const CITATION_RE = /\[([^\[\]]+?,\s*[^\[\]]+?,\s*Pages?\s*\d+(?:-\d+)?)\]/g;

interface HealthResponse {
  status: string;
  indexed_papers: number;
  total_chunks: number;
  generation_model: string;
  embedding_model: string;
}

interface Paper {
  paper_id: string;
  paper_title: string;
  source_filename: string;
  chunk_count: number;
  table_count: number;
  sections: string[];
  max_page: number;
}

interface PreviewChunk {
  section: string;
  page_number: number;
  chunk_type: string;
  excerpt: string;
}

interface PreviewResponse {
  preview_id: string;
  paper_title: string;
  source_filename: string;
  total_pages: number;
  sections_detected: string[];
  table_count: number;
  chunk_count: number;
  quality_warnings: string[];
  sample_chunks: PreviewChunk[];
}

interface IngestResponse {
  paper_id: string;
  paper_title: string;
  source_filename: string;
  total_pages: number;
  sections_detected: string[];
  table_count: number;
  chunks_indexed: number;
  ingestion_latency_ms: number;
  quality_warnings: string[];
}

interface SourceEvidence {
  chunk_id: string;
  paper_id: string;
  paper_title: string;
  source_filename: string;
  section: string;
  page_number: number;
  page_end: number;
  chunk_type: string;
  citation_tag: string;
  content: string;
  dense_rank?: number | null;
  dense_score?: number | null;
  bm25_rank?: number | null;
  bm25_score?: number | null;
  rrf_score: number;
  rerank_score?: number | null;
  final_score: number;
}

interface QueryResponse {
  query: string;
  answer: string;
  insufficient_evidence: boolean;
  missing_information?: string | null;
  cited_sources: string[];
  sources: SourceEvidence[];
  retrieval_latency_ms: number;
  generation_latency_ms: number;
  total_latency_ms: number;
  model_used: string;
}

interface EvalSummary {
  configuration: string;
  faithfulness: number;
  answer_relevance: number;
  context_precision: number;
  citation_compliance_rate: number;
  abstention_accuracy?: number | null;
  total_cases: number;
}

interface EvalRun {
  summary: EvalSummary;
}

interface EvalReport {
  available?: boolean;
  dataset_size?: number;
  paper_title?: string;
  paper_titles?: string[];
  eval_model?: string;
  generated_at_utc?: string;
  runs?: EvalRun[];
}

interface ChatTurn {
  id: string;
  question: string;
  response: QueryResponse;
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = (await response.json()) as { detail?: string };
      message = body.detail || message;
    } catch {
      // Keep the status-based message when the backend does not return JSON.
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

function IconButton({
  label,
  onClick,
  children,
  className = '',
  disabled = false,
}: {
  label: string;
  onClick: () => void;
  children: ReactNode;
  className?: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      onClick={onClick}
      disabled={disabled}
      className={`rounded-lg p-2 text-slate-500 transition hover:bg-slate-100 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-50 ${className}`}
    >
      {children}
    </button>
  );
}

function formatScore(value: number | null | undefined) {
  return value == null ? '—' : value.toFixed(3);
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [papers, setPapers] = useState<Paper[]>([]);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [question, setQuestion] = useState('');
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [topK, setTopK] = useState(5);
  const [useReranker, setUseReranker] = useState(true);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [acceptWarnings, setAcceptWarnings] = useState(false);
  const [deletingPaper, setDeletingPaper] = useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sidebarBusy, setSidebarBusy] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<'evidence' | 'evaluation'>('evidence');
  const [selectedSource, setSelectedSource] = useState<SourceEvidence | null>(null);
  const [evalReport, setEvalReport] = useState<EvalReport | null>(null);
  const [evalLoading, setEvalLoading] = useState(false);
  const [evalError, setEvalError] = useState<string | null>(null);
  const [showPaperFilter, setShowPaperFilter] = useState(false);
  const [expandedSource, setExpandedSource] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const latestResponse = turns.at(-1)?.response ?? null;

  const refreshLibrary = useCallback(async () => {
    setSidebarBusy(true);
    try {
      const [healthData, paperData] = await Promise.all([
        api<HealthResponse>('/health'),
        api<{ papers: Paper[]; total_papers: number }>('/papers'),
      ]);
      setHealth(healthData);
      setPapers(paperData.papers);
      setError(null);
    } catch (err) {
      setHealth(null);
      setError(err instanceof Error ? err.message : 'Could not connect to the paper library.');
    } finally {
      setSidebarBusy(false);
    }
  }, []);

  useEffect(() => {
    void refreshLibrary();
  }, [refreshLibrary]);

  useEffect(() => {
    if (!error) return;
    const timer = window.setTimeout(() => setError(null), 5000);
    return () => window.clearTimeout(timer);
  }, [error]);

  useEffect(() => {
    if (!uploadSuccess) return;
    const timer = window.setTimeout(() => setUploadSuccess(null), 5000);
    return () => window.clearTimeout(timer);
  }, [uploadSuccess]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [turns, loading]);

  const loadEvaluation = useCallback(async () => {
    setEvalLoading(true);
    setEvalError(null);
    try {
      const report = await api<EvalReport>('/evaluation/latest');
      setEvalReport(report);
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : 'Could not load evaluation results.');
    } finally {
      setEvalLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadEvaluation();
  }, [loadEvaluation]);

  const openCitation = useCallback((citation: string, response: QueryResponse) => {
    const source = response.sources.find((item) => item.citation_tag === citation);
    if (source) {
      setSelectedSource(source);
      setExpandedSource(source.chunk_id);
    }
    setDrawerTab('evidence');
    setDrawerOpen(true);
  }, []);

  const selectPdf = async (file?: File) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setError('Please choose a PDF file.');
      return;
    }
    setUploading(true);
    setError(null);
    setUploadSuccess(null);
    try {
      const body = new FormData();
      body.append('file', file);
      const data = await api<PreviewResponse>('/papers/preview', { method: 'POST', body });
      setPreview(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not upload and index this PDF.');
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const confirmIndex = async () => {
    if (!preview) return;
    setUploading(true);
    setError(null);
    try {
      const result = await api<IngestResponse>('/papers/ingest/confirm', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preview_id: preview.preview_id, accept_quality_warnings: acceptWarnings }),
      });
      setPreview(null);
      setAcceptWarnings(false);
      setUploadSuccess(`Added “${result.paper_title}” · ${result.chunks_indexed} passages indexed.`);
      await refreshLibrary();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not index this paper.');
    } finally {
      setUploading(false);
    }
  };

  const cancelPreview = async () => {
    if (preview) {
      try {
        await api<{ discarded: boolean }>(`/papers/preview/${encodeURIComponent(preview.preview_id)}`, { method: 'DELETE' });
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Could not discard the preview.');
      }
    }
    setPreview(null);
    setAcceptWarnings(false);
  };

  const deletePaper = async (paper: Paper) => {
    if (!window.confirm(`Remove “${paper.paper_title}” from your library?`)) return;
    setDeletingPaper(paper.paper_id);
    setError(null);
    try {
      await api(`/papers/${encodeURIComponent(paper.paper_id)}`, { method: 'DELETE' });
      setSelectedPaperIds((ids) => ids.filter((id) => id !== paper.paper_id));
      await refreshLibrary();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not remove this paper.');
    } finally {
      setDeletingPaper(null);
    }
  };

  const submitQuestion = async () => {
    const cleanQuestion = question.trim();
    if (!cleanQuestion || loading || papers.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const response = await api<QueryResponse>('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: cleanQuestion,
          paper_ids: selectedPaperIds.length ? selectedPaperIds : null,
          top_k: topK,
          use_reranker: useReranker,
        }),
      });
      setTurns((existing) => [...existing, { id: crypto.randomUUID(), question: cleanQuestion, response }]);
      setQuestion('');
      setDrawerTab('evidence');
      setDrawerOpen(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not answer this question.');
    } finally {
      setLoading(false);
    }
  };

  const selectedPaperLabels = useMemo(
    () => papers.filter((paper) => selectedPaperIds.includes(paper.paper_id)).map((paper) => paper.paper_title),
    [papers, selectedPaperIds],
  );

  const citationText = (text: string, response: QueryResponse) => {
    const parts: React.ReactNode[] = [];
    let cursor = 0;
    for (const match of text.matchAll(CITATION_RE)) {
      const start = match.index ?? 0;
      if (start > cursor) parts.push(text.slice(cursor, start));
      const citation = match[0];
      parts.push(
        <button
          key={`${start}-${citation}`}
          type="button"
          onClick={() => openCitation(citation, response)}
          className="mx-0.5 inline rounded bg-indigo-50 px-1.5 py-0.5 text-left text-sm font-medium text-indigo-800 underline decoration-indigo-300 underline-offset-2 hover:bg-indigo-100"
          aria-label={`Open source evidence: ${citation}`}
        >
          {citation}
        </button>,
      );
      cursor = start + citation.length;
    }
    if (cursor < text.length) parts.push(text.slice(cursor));
    return parts;
  };

  const latestSources = latestResponse?.sources ?? [];
  const evalRuns = evalReport?.runs ?? [];

  return (
    <div className="flex h-screen min-h-[640px] bg-slate-100 text-slate-900">
      <aside className="flex w-[280px] shrink-0 flex-col border-r border-slate-200 bg-white">
        <div className="flex items-center gap-3 border-b border-slate-200 px-5 py-5">
          <div className="rounded-xl bg-indigo-700 p-2 text-white"><BookOpen size={20} /></div>
          <div className="min-w-0 flex-1">
            <div className="font-semibold tracking-tight">Paper RAG</div>
            <div className="mt-1 flex items-center gap-2 text-xs text-slate-500">
              <span className={`h-2 w-2 rounded-full ${health?.status === 'ok' ? 'bg-emerald-500' : 'bg-rose-500'}`} />
              {health?.status === 'ok' ? 'Connected' : 'Backend unavailable'}
            </div>
          </div>
          <IconButton label="Refresh paper library" onClick={() => void refreshLibrary()} disabled={sidebarBusy}>
            {sidebarBusy ? <LoaderCircle size={17} className="animate-spin" /> : <ChevronDown size={17} />}
          </IconButton>
        </div>

        <div className="p-4">
          <input
            ref={fileInputRef}
            type="file"
            accept="application/pdf,.pdf"
            className="hidden"
            aria-label="Choose a PDF to upload"
            onChange={(event) => void selectPdf(event.currentTarget.files?.[0])}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading || !health}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-700 px-4 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {uploading ? <LoaderCircle size={17} className="animate-spin" /> : <Upload size={17} />}
            {uploading ? 'Preparing PDF…' : 'Upload Paper'}
          </button>
          <p className="mt-2 text-center text-xs text-slate-500">Review the extraction before adding it to your library.</p>
        </div>

        <div className="flex items-center justify-between px-5 pb-3 pt-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">Your library</h2>
          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-600">{papers.length}</span>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-3 pb-4">
          {sidebarBusy && papers.length === 0 ? (
            <div className="flex items-center gap-2 px-3 py-5 text-sm text-slate-500"><LoaderCircle size={16} className="animate-spin" /> Loading papers</div>
          ) : papers.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-300 px-4 py-6 text-center">
              <FileText size={22} className="mx-auto text-slate-400" />
              <p className="mt-2 text-sm font-medium">No papers yet</p>
              <p className="mt-1 text-xs leading-5 text-slate-500">Upload a PDF to build your research library.</p>
            </div>
          ) : papers.map((paper) => (
            <div key={paper.paper_id} className="group mb-1 flex items-start gap-2 rounded-xl px-2 py-3 hover:bg-slate-50">
              <FileText size={17} className="mt-0.5 shrink-0 text-indigo-600" />
              <div className="min-w-0 flex-1">
                <div className="line-clamp-2 text-sm font-medium leading-5" title={paper.paper_title}>{paper.paper_title}</div>
                <div className="mt-1 truncate text-xs text-slate-500" title={paper.source_filename}>{paper.source_filename}</div>
                <div className="mt-1 text-xs text-slate-400">{paper.chunk_count} passages · {paper.max_page} pages</div>
              </div>
              <IconButton
                label={`Delete ${paper.paper_title}`}
                onClick={() => void deletePaper(paper)}
                disabled={deletingPaper === paper.paper_id}
                className="opacity-0 group-hover:opacity-100 focus:opacity-100"
              >
                {deletingPaper === paper.paper_id ? <LoaderCircle size={15} className="animate-spin" /> : <Trash2 size={15} />}
              </IconButton>
            </div>
          ))}
        </div>
        <div className="border-t border-slate-200 px-5 py-3 text-xs text-slate-500">
          {health ? `${health.indexed_papers} papers · ${health.total_chunks} passages indexed` : 'Waiting for API connection'}
        </div>
      </aside>

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-[72px] shrink-0 items-center justify-between border-b border-slate-200 bg-white px-7">
          <div>
            <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-indigo-700"><MessageSquareText size={14} /> Research assistant</div>
            <h1 className="mt-1 text-lg font-semibold">Ask your papers</h1>
          </div>
          {latestResponse && (
            <button
              type="button"
              onClick={() => { setDrawerTab('evidence'); setDrawerOpen(true); }}
              className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-700 hover:bg-slate-50"
            >
              <ClipboardList size={16} /> Sources <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs">{latestSources.length}</span>
            </button>
          )}
        </header>

        {error && (
          <div role="alert" className="fixed right-5 top-5 z-[70] flex max-w-md items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900 shadow-lg">
            <AlertCircle size={18} className="mt-0.5 shrink-0" />
            <span className="flex-1">{error}</span>
            <IconButton label="Dismiss error" onClick={() => setError(null)}><X size={16} /></IconButton>
          </div>
        )}
        {uploadSuccess && <div role="status" className="fixed right-5 top-5 z-[70] max-w-md rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-900 shadow-lg">{uploadSuccess}</div>}

        <section className="min-h-0 flex-1 overflow-y-auto px-5 py-6 sm:px-8" aria-label="Question and answer messages">
          {turns.length === 0 ? (
            <div className="mx-auto flex min-h-full max-w-3xl flex-col items-center justify-center pb-16 text-center">
              <div className="rounded-2xl bg-indigo-100 p-4 text-indigo-800"><BookOpen size={28} /></div>
              <h2 className="mt-5 text-2xl font-semibold tracking-tight">What would you like to learn?</h2>
              <p className="mt-2 max-w-xl text-sm leading-6 text-slate-600">Ask about methods, findings, or limitations. Answers include citations you can open to inspect the source passage.</p>
              <div className="mt-7 grid w-full max-w-2xl gap-3 sm:grid-cols-3">
                {['What were the main findings?', 'How did the authors conduct the study?', 'What limitations are discussed?'].map((prompt) => (
                  <button key={prompt} type="button" onClick={() => { setQuestion(prompt); textareaRef.current?.focus(); }} disabled={!papers.length} className="rounded-xl border border-slate-200 bg-white px-4 py-3 text-left text-sm text-slate-700 shadow-sm hover:border-indigo-300 hover:bg-indigo-50 disabled:opacity-50">{prompt}</button>
                ))}
              </div>
              {!papers.length && <p className="mt-4 text-sm text-slate-500">Upload a paper in the left panel to get started.</p>}
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-8">
              {turns.map((turn) => (
                <article key={turn.id} className="space-y-5">
                  <div className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl rounded-br-md bg-indigo-700 px-4 py-3 text-sm leading-6 text-white shadow-sm">{turn.question}</div>
                  </div>
                  <div className="flex items-start gap-3">
                    <div className="mt-1 rounded-lg bg-slate-200 p-2 text-slate-700"><BookOpen size={17} /></div>
                    <div className="min-w-0 flex-1 rounded-2xl rounded-tl-md border border-slate-200 bg-white p-5 shadow-sm">
                      {turn.response.insufficient_evidence && (
                        <div className="mb-4 flex gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-950">
                          <AlertCircle size={17} className="mt-0.5 shrink-0" />
                          <div><div className="font-semibold">Not enough evidence in these papers</div><p className="mt-1">{turn.response.missing_information || 'Try adding a related paper or asking a narrower question.'}</p></div>
                        </div>
                      )}
                      <div className="whitespace-pre-wrap text-sm leading-7 text-slate-800">{citationText(turn.response.answer, turn.response)}</div>
                      <div className="mt-4 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-slate-100 pt-3 text-xs text-slate-500">
                        <span>Retrieved in {turn.response.retrieval_latency_ms.toFixed(0)} ms</span><span aria-hidden="true">·</span><span>Generated in {turn.response.generation_latency_ms.toFixed(0)} ms</span>
                        <span className="rounded-full bg-slate-100 px-2 py-0.5">{turn.response.model_used}</span>
                        <button type="button" onClick={() => { setDrawerTab('evidence'); setDrawerOpen(true); }} className="ml-auto font-medium text-indigo-700 hover:underline">Review {turn.response.sources.length} sources</button>
                      </div>
                    </div>
                  </div>
                </article>
              ))}
              {loading && <div className="flex items-center gap-3 text-sm text-slate-500"><LoaderCircle size={18} className="animate-spin text-indigo-700" /> Searching the papers and drafting an evidence-based answer…</div>}
              <div ref={messagesEndRef} />
            </div>
          )}
        </section>

        <footer className="shrink-0 border-t border-slate-200 bg-white px-5 py-4 sm:px-8">
          <div className="mx-auto max-w-3xl">
            {selectedPaperLabels.length > 0 && <div className="mb-2 text-xs text-slate-500">Searching: {selectedPaperLabels.join(', ')}</div>}
            <div className="rounded-2xl border border-slate-300 bg-white shadow-sm focus-within:border-indigo-400 focus-within:ring-2 focus-within:ring-indigo-100">
              <textarea
                ref={textareaRef}
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && !event.shiftKey) {
                    event.preventDefault();
                    void submitQuestion();
                  }
                }}
                aria-label="Ask a question about your papers"
                placeholder={papers.length ? 'Ask a question about your papers…' : 'Upload a paper to start asking questions'}
                disabled={!papers.length || loading}
                rows={2}
                className="block max-h-40 min-h-[56px] w-full resize-y rounded-t-2xl bg-transparent px-4 pt-4 text-sm outline-none placeholder:text-slate-400 disabled:cursor-not-allowed"
              />
              <div className="flex flex-wrap items-center gap-2 border-t border-slate-100 px-3 py-2">
                <div className="relative">
                  <button type="button" aria-expanded={showPaperFilter} onClick={() => setShowPaperFilter((value) => !value)} className="flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs text-slate-600 hover:bg-slate-100">
                    <FileText size={14} /> Papers{selectedPaperIds.length ? ` (${selectedPaperIds.length})` : ' (all)'} <ChevronDown size={13} />
                  </button>
                  {showPaperFilter && (
                    <div className="absolute bottom-10 left-0 z-20 max-h-64 w-72 overflow-y-auto rounded-xl border border-slate-200 bg-white p-2 shadow-xl">
                      <button type="button" onClick={() => setSelectedPaperIds([])} className="w-full rounded-lg px-2 py-2 text-left text-xs font-medium text-indigo-700 hover:bg-indigo-50">Search all papers</button>
                      {papers.map((paper) => (
                        <label key={paper.paper_id} className="flex cursor-pointer items-start gap-2 rounded-lg px-2 py-2 text-xs hover:bg-slate-50">
                          <input type="checkbox" checked={selectedPaperIds.includes(paper.paper_id)} onChange={(event) => setSelectedPaperIds((ids) => event.target.checked ? [...ids, paper.paper_id] : ids.filter((id) => id !== paper.paper_id))} className="mt-0.5 accent-indigo-700" />
                          <span>{paper.paper_title}</span>
                        </label>
                      ))}
                    </div>
                  )}
                </div>
                <label className="flex items-center gap-2 px-2 text-xs text-slate-600" title="Number of evidence passages to retrieve">
                  Top {topK}<input aria-label="Number of evidence passages" type="range" min="1" max="15" value={topK} onChange={(event) => setTopK(Number(event.target.value))} className="w-20 accent-indigo-700" />
                </label>
                <label className="flex items-center gap-2 px-2 text-xs text-slate-600">
                  <input aria-label="Use reranker" type="checkbox" checked={useReranker} onChange={(event) => setUseReranker(event.target.checked)} className="accent-indigo-700" /> Rerank
                </label>
                <span className="flex-1" />
                <button type="button" onClick={() => void submitQuestion()} disabled={!question.trim() || !papers.length || loading} className="flex items-center gap-2 rounded-xl bg-indigo-700 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-800 disabled:cursor-not-allowed disabled:opacity-50">
                  {loading ? <LoaderCircle size={16} className="animate-spin" /> : <Send size={15} />} Ask
                </button>
              </div>
            </div>
            <div className="mt-2 text-center text-[11px] text-slate-400">Press Enter to ask · Shift+Enter for a new line · Answers are grounded in your library</div>
          </div>
        </footer>
      </main>

      {drawerOpen && (
        <>
          <button type="button" aria-label="Close evidence drawer" onClick={() => setDrawerOpen(false)} className="fixed inset-0 z-30 bg-slate-950/20 lg:hidden" />
          <aside className="fixed inset-y-0 right-0 z-40 flex w-full max-w-[360px] flex-col border-l border-slate-200 bg-white shadow-2xl lg:static lg:z-auto lg:shadow-none">
            <header className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
              <div><div className="text-xs font-medium uppercase tracking-wider text-slate-500">Research details</div><h2 className="mt-1 font-semibold">Sources & evaluation</h2></div>
              <IconButton label="Close source drawer" onClick={() => setDrawerOpen(false)}><X size={18} /></IconButton>
            </header>
            <div className="grid grid-cols-2 border-b border-slate-200 p-2">
              <button type="button" onClick={() => setDrawerTab('evidence')} className={`flex items-center justify-center gap-2 rounded-lg px-3 py-2 text-sm ${drawerTab === 'evidence' ? 'bg-indigo-50 font-semibold text-indigo-800' : 'text-slate-600 hover:bg-slate-50'}`}><BookOpen size={15} /> Evidence</button>
              <button type="button" onClick={() => { setDrawerTab('evaluation'); if (!evalReport) void loadEvaluation(); }} className={`flex items-center justify-center gap-2 rounded-lg px-3 py-2 text-sm ${drawerTab === 'evaluation' ? 'bg-indigo-50 font-semibold text-indigo-800' : 'text-slate-600 hover:bg-slate-50'}`}><ClipboardList size={15} /> Evaluation</button>
            </div>
            {drawerTab === 'evidence' ? (
              <div className="min-h-0 flex-1 overflow-y-auto p-4">
                {latestResponse && <p className="mb-3 line-clamp-3 text-xs leading-5 text-slate-500">Question: {latestResponse.query}</p>}
                {latestSources.length === 0 ? <div className="py-10 text-center text-sm text-slate-500">Ask a question to see supporting passages.</div> : latestSources.map((source, index) => {
                  const expanded = expandedSource === source.chunk_id;
                  const selected = selectedSource?.chunk_id === source.chunk_id;
                  const maxRrf = Math.max(...latestSources.map((item) => item.rrf_score), 0.0001);
                  const rerankValues = latestSources.map((item) => item.rerank_score ?? 0);
                  const maxRerank = Math.max(...rerankValues.map((value) => Math.abs(value)), 0.0001);
                  return (
                    <div key={source.chunk_id} className={`mb-3 rounded-xl border ${selected ? 'border-indigo-300 ring-2 ring-indigo-100' : 'border-slate-200'}`}>
                      <button type="button" aria-expanded={expanded} onClick={() => { setExpandedSource(expanded ? null : source.chunk_id); setSelectedSource(source); }} className="w-full p-3 text-left">
                        <div className="flex items-start gap-2"><span className="rounded-md bg-slate-100 px-2 py-1 text-[10px] font-semibold uppercase text-slate-600">{source.chunk_type}</span><span className="flex-1 text-sm font-medium leading-5">{source.paper_title}</span>{expanded ? <ChevronDown size={15} /> : <ChevronRight size={15} />}</div>
                        <div className="mt-2 text-xs text-slate-500">{source.section} · {source.page_number === source.page_end ? `Page ${source.page_number}` : `Pages ${source.page_number}–${source.page_end}`}</div>
                        <div className="mt-3 space-y-2">
                          <ScoreBar label="RRF score" value={source.rrf_score} max={maxRrf} />
                          <ScoreBar label="Rerank score" value={source.rerank_score} max={maxRerank} />
                        </div>
                      </button>
                      {expanded && <div className="border-t border-slate-100 px-3 pb-3 pt-2"><p className="whitespace-pre-wrap text-xs leading-5 text-slate-700">{source.content}</p><div className="mt-2 text-[11px] text-slate-400">{source.source_filename}</div></div>}
                      {index === 0 && !selectedSource && <span className="sr-only">Top retrieved source</span>}
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="min-h-0 flex-1 overflow-y-auto p-4">
                {evalLoading ? <div className="flex items-center gap-2 py-8 text-sm text-slate-500"><LoaderCircle size={17} className="animate-spin" /> Loading evaluation…</div> : evalError ? <div role="alert" className="rounded-xl bg-rose-50 p-3 text-sm text-rose-900">{evalError}</div> : !evalReport?.available || !evalRuns.length ? <div className="py-8 text-center text-sm text-slate-500">No benchmark report is available yet.</div> : (
                  <>
                    <p className="mb-3 text-xs leading-5 text-slate-500">{evalReport.dataset_size ?? 0} questions · Judge: {evalReport.eval_model || 'not listed'}</p>
                    <div className="mb-4 rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">Papers: {(evalReport.paper_titles ?? (evalReport.paper_title ? [evalReport.paper_title] : [])).join('; ') || '—'}</div>
                    <div className="overflow-x-auto rounded-xl border border-slate-200">
                      <table className="w-full min-w-[620px] border-collapse text-left text-xs">
                        <thead className="bg-slate-50 text-slate-500"><tr><th className="px-3 py-2 font-medium">Configuration</th><th className="px-2 py-2 font-medium">Faithfulness</th><th className="px-2 py-2 font-medium">Relevance</th><th className="px-2 py-2 font-medium">Context P@K</th><th className="px-2 py-2 font-medium">Citations</th><th className="px-2 py-2 font-medium">Abstention</th></tr></thead>
                        <tbody className="divide-y divide-slate-100">
                          {evalRuns.slice(0, 2).map((run) => <EvalTableRow key={run.summary.configuration} summary={run.summary} />)}
                          {evalRuns.length === 1 && <tr className="text-slate-400"><td className="px-3 py-3">Baseline (dense-only)</td><td className="px-2 py-3" colSpan={5}>Not included in this benchmark run</td></tr>}
                        </tbody>
                      </table>
                    </div>
                    {evalReport.generated_at_utc && <p className="mt-3 text-[11px] text-slate-400">Generated {new Date(evalReport.generated_at_utc).toLocaleString()}</p>}
                  </>
                )}
              </div>
            )}
          </aside>
        </>
      )}

      {preview && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/40 p-4">
          <section role="dialog" aria-modal="true" aria-labelledby="preview-title" className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-2xl bg-white shadow-2xl">
            <header className="sticky top-0 flex items-center justify-between border-b border-slate-200 bg-white px-6 py-4">
              <div><div className="text-xs font-medium uppercase tracking-wider text-indigo-700">PDF preview</div><h2 id="preview-title" className="mt-1 text-lg font-semibold">Review before indexing</h2></div>
              <IconButton label="Cancel preview" onClick={() => void cancelPreview()}><X size={18} /></IconButton>
            </header>
            <div className="space-y-5 px-6 py-5">
              <div><h3 className="font-semibold">{preview.paper_title}</h3><p className="mt-1 text-sm text-slate-500">{preview.source_filename}</p></div>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <PreviewStat label="Pages" value={preview.total_pages} /><PreviewStat label="Sections" value={preview.sections_detected.length} /><PreviewStat label="Tables" value={preview.table_count} /><PreviewStat label="Passages" value={preview.chunk_count} />
              </div>
              <div className="flex flex-wrap gap-2">{preview.sections_detected.map((section) => <span key={section} className="rounded-full bg-slate-100 px-2.5 py-1 text-xs text-slate-700">{section}</span>)}</div>
              {preview.sample_chunks.slice(0, 3).map((sample, index) => <div key={`${sample.section}-${sample.page_number}-${index}`} className="rounded-xl border border-slate-200 p-3"><div className="text-xs font-medium text-slate-700">{sample.section} · Page {sample.page_number} · {sample.chunk_type}</div><p className="mt-2 text-xs leading-5 text-slate-600">{sample.excerpt.slice(0, 200)}{sample.excerpt.length > 200 ? '…' : ''}</p></div>)}
              {preview.quality_warnings.length > 0 && <div className="rounded-xl border border-amber-200 bg-amber-50 p-4"><div className="flex items-center gap-2 text-sm font-semibold text-amber-950"><AlertCircle size={17} /> Extraction warnings</div><ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-amber-900">{preview.quality_warnings.map((warning, index) => <li key={`${index}-${warning}`}>{warning}</li>)}</ul><label className="mt-3 flex cursor-pointer items-start gap-2 text-sm text-amber-950"><input type="checkbox" checked={acceptWarnings} onChange={(event) => setAcceptWarnings(event.target.checked)} className="mt-1 accent-amber-700" />I acknowledge the warnings and want to index this paper.</label></div>}
            </div>
            <footer className="sticky bottom-0 flex justify-end gap-3 border-t border-slate-200 bg-white px-6 py-4">
              <button type="button" onClick={() => void cancelPreview()} disabled={uploading} className="rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50">Cancel</button>
              <button type="button" onClick={() => void confirmIndex()} disabled={uploading || (preview.quality_warnings.length > 0 && !acceptWarnings)} className="flex items-center gap-2 rounded-xl bg-indigo-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-800 disabled:cursor-not-allowed disabled:opacity-50">{uploading ? <LoaderCircle size={16} className="animate-spin" /> : <Check size={16} />} Index Paper</button>
            </footer>
          </section>
        </div>
      )}

    </div>
  );
}

function ScoreBar({ label, value, max = 1 }: { label: string; value: number | null | undefined; max?: number }) {
  const percent = value == null ? 0 : Math.max(0, Math.min(100, Math.abs(value) / max * 100));
  return <div className="flex items-center gap-2 text-[10px] text-slate-500"><span className="w-[76px] shrink-0">{label}</span><span className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-100"><span className="block h-full rounded-full bg-indigo-500" style={{ width: `${percent}%` }} /></span><span className="w-9 text-right tabular-nums">{formatScore(value)}</span></div>;
}

function PreviewStat({ label, value }: { label: string; value: number }) {
  return <div className="rounded-xl bg-slate-50 p-3"><div className="text-lg font-semibold tabular-nums">{value}</div><div className="text-xs text-slate-500">{label}</div></div>;
}

function EvalTableRow({ summary }: { summary: EvalSummary }) {
  const values = [summary.faithfulness, summary.answer_relevance, summary.context_precision, summary.citation_compliance_rate, summary.abstention_accuracy];
  return <tr><td className="max-w-32 px-3 py-3 font-medium text-slate-700">{summary.configuration}</td>{values.map((value, index) => <td key={index} className={`px-2 py-3 tabular-nums ${value == null ? 'text-slate-400' : value >= 0.8 ? 'text-emerald-700' : value >= 0.5 ? 'text-amber-700' : 'text-rose-700'}`}>{value == null ? 'N/A' : `${(value * 100).toFixed(1)}%`}</td>)}</tr>;
}
