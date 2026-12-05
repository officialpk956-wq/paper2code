'use client';

import { useState, useEffect } from 'react';
import dynamic from 'next/dynamic';
import Link from 'next/link';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { apiGet, apiPost, SANDBOX_REQUEST_TIMEOUT_MS } from '@/lib/api';
import { findArch } from '@/lib/crosslinks';
import ArchDiagramView from '@/components/arch/ArchDiagramView';
import { paperToArchSlug } from '@/components/arch/archFlows';
import { FLAGSHIP_META, FLAGSHIP_GRAPH, FLAGSHIP_BLUEPRINT, FLAGSHIP_CODE } from '@/data/flagship-papers';
import { loader } from '@monaco-editor/react';
import { PaperChallenges } from '@/components/paper/PaperChallenges';
import { paperFailure } from '@/lib/paper-processing';

loader.config({ paths: { vs: '/monaco-editor/vs' } });
const MonacoEditor = dynamic(() => import('@monaco-editor/react'), { ssr: false });

type Tab = 'summary' | 'graph' | 'blueprint' | 'executable' | 'challenges' | 'tutor' | 'implement';

const TAB_LIST: { id: Tab; label: string }[] = [
  { id: 'summary',    label: 'Summary' },
  { id: 'graph',      label: 'Knowledge Graph' },
  { id: 'blueprint',  label: 'Blueprint' },
  { id: 'executable', label: 'Executable' },
  { id: 'challenges', label: 'Challenges' },
  { id: 'tutor',      label: 'AI Tutor' },
  { id: 'implement',  label: 'Implement' },
];

type PaperMeta = {
  title: string; authors: string; year: number | string | null; abstract: string; color: string;
  archSlug?: string; archName?: string;
  contributions: string[];
  status?: string;
};

type UnknownRecord = Record<string, unknown>;

function isRecord(value: unknown): value is UnknownRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function optionalString(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() ? value.trim() : undefined;
}

// Generated summaries embed **bold** / *italic* markers; they render as literal asterisks
// here. Only tight pairs are stripped, so `a * b` in real abstracts is left alone.
const plain = (text: string) => text.replace(/\*{1,2}(?=\S)([^*\n]+?)(?<=\S)\*{1,2}/g, '$1');

function normalizeAuthors(value: unknown): string {
  if (typeof value === 'string' && value.trim()) return value.trim();
  if (Array.isArray(value)) {
    const authors = value.filter((author): author is string => typeof author === 'string' && Boolean(author.trim()));
    if (authors.length > 0) return authors.join(', ');
  }
  return 'Authors unavailable';
}

function normalizeContributions(root: UnknownRecord, metadata: UnknownRecord): string[] {
  const direct = root.contributions ?? metadata.contributions;
  if (Array.isArray(direct)) {
    return direct
      .filter((entry): entry is string => typeof entry === 'string' && Boolean(entry.trim()))
      .map(plain);
  }

  if (!Array.isArray(root.module_summary)) return [];
  return root.module_summary.flatMap((module) => {
    if (!isRecord(module)) return [];
    const contribution = optionalString(module.explanation) ?? optionalString(module.layer_name);
    return contribution ? [plain(contribution)] : [];
  });
}

/**
 * The paper endpoint originally returned a flat PaperMeta object. It now returns
 * `{ metadata, module_summary, ... }`. Normalize both contracts at the network
 * boundary so rendering never depends on nullable or shifted backend fields.
 */
function normalizePaperMeta(payload: unknown): PaperMeta | null {
  if (!isRecord(payload)) return null;

  const metadata = isRecord(payload.metadata) ? payload.metadata : payload;
  const title = optionalString(metadata.title) ?? optionalString(metadata.full_title);
  if (!title) return null;

  const rawYear = metadata.year;
  const year = typeof rawYear === 'number' && Number.isFinite(rawYear)
    ? rawYear
    : optionalString(rawYear);

  return {
    title,
    authors: normalizeAuthors(metadata.authors),
    year: year ?? null,
    abstract: plain(optionalString(metadata.abstract) ?? 'No abstract is available for this paper yet.'),
    color: optionalString(metadata.color) ?? '#D4825E',
    archSlug: optionalString(metadata.archSlug) ?? optionalString(metadata.arch_slug),
    archName: optionalString(metadata.archName) ?? optionalString(metadata.arch_name),
    contributions: normalizeContributions(payload, metadata),
    status: optionalString(metadata.status),
  };
}

type Challenge = { num: string; title: string; difficulty: 'Easy' | 'Medium' | 'Hard'; href: string };

type GraphNode = { id: string; label?: string; x?: number; y?: number; color?: string };
type GraphEdge = { source: string; target: string };
type GraphData = { status?: string; nodes?: GraphNode[]; edges?: GraphEdge[] };

// Generated blueprints carry type/shape instead of a description; flagship ones have a description.
type BlueprintComponent = { name: string; description?: string; type?: string; shape?: number[] };

const describeComponent = (c: BlueprintComponent) =>
  c.description ??
  [c.type, Array.isArray(c.shape) ? `output (${c.shape.join(', ')})` : ''].filter(Boolean).join(' · ');
type BlueprintData = { status?: string; components?: BlueprintComponent[]; confidence_score?: number };

type VerificationReport = {
  passed?: boolean;
  status?: string;
  entrypoint_class?: string;
  input_shape?: number[];
  output_shape?: number[];
  error?: string;
  checks?: Record<string, boolean>;
  total_attempts?: number;
  attempts?: VerificationAttempt[];
  fidelity?: FidelityReport | null;
};

type VerificationAttempt = {
  attempt?: number;
  code_source?: string;
  error?: string | null;
  report?: { error?: string | null } | null;
};

type FidelityCheck = { name?: string; passed?: boolean; detail?: string };
type FidelityReport = { score?: number; checks?: FidelityCheck[]; mismatches?: string[] };

type PaperChunk = {
  id?: number;
  section?: string;
  page?: number | null;
  chunk_type?: string;
  text?: string;
};

type ExecutableData = {
  status?: string;
  code?: string;
  language?: string;
  verification_report?: VerificationReport | null;
  last_generation_error?: string | null;
  compiled?: { code_source?: string } | null;
};

type EvidenceEntry = {
  status: 'cited' | 'inferred' | 'default';
  chunk_ids: number[];
  pages?: number[];
  value?: unknown;
  quote?: string;
};

type EvidenceMap = Record<string, EvidenceEntry>;

function normalizeEvidence(value: unknown): EvidenceMap {
  if (!isRecord(value)) return {};
  const entries: EvidenceMap = {};
  for (const [field, entry] of Object.entries(value)) {
    if (!isRecord(entry)) continue;
    const status = entry.status;
    if (status !== 'cited' && status !== 'inferred' && status !== 'default') continue;
    entries[field] = {
      status,
      chunk_ids: Array.isArray(entry.chunk_ids)
        ? entry.chunk_ids.filter((id): id is number => typeof id === 'number')
        : [],
      pages: Array.isArray(entry.pages)
        ? entry.pages.filter((page): page is number => typeof page === 'number')
        : [],
      value: entry.value,
      quote: optionalString(entry.quote),
    };
  }
  return entries;
}

function normalizeChunks(value: unknown): PaperChunk[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((chunk) => {
    if (!isRecord(chunk)) return [];
    return [{
      id: typeof chunk.id === 'number' ? chunk.id : undefined,
      section: optionalString(chunk.section),
      page: typeof chunk.page === 'number' ? chunk.page : null,
      chunk_type: optionalString(chunk.chunk_type) ?? 'text',
      text: optionalString(chunk.text),
    }];
  });
}

function normalizeVerificationReport(value: unknown): VerificationReport | null {
  return isRecord(value) ? value as VerificationReport : null;
}

function EvidencePanel({ evidence, title = 'Evidence', legacyLabels = false }: { evidence: EvidenceMap; title?: string; legacyLabels?: boolean }) {
  const items = Object.entries(evidence);
  const hasCitations = items.some(([, item]) => item.status === 'cited');

  return (
    <div className="rounded-xl border border-[#383530] bg-[#262421] p-5">
      <div className="flex items-center justify-between gap-3 mb-3">
        <div className="text-[13px] font-semibold text-white">{title}</div>
        <span className="text-[10px] text-[#8D877C]">Verified quotes only</span>
      </div>
      {!hasCitations && (
        <p className="mb-3 text-[12px] leading-relaxed text-[#D2A64A]">
          No verified citations: values were inferred from the model&apos;s reading of the paper.
        </p>
      )}
      {items.length > 0 && (
        <div className="space-y-2 text-[11px] text-[#B3AEA8]">
          {items.map(([field, item]) => (
            <div key={field} className="rounded bg-[#2D2B28] px-3 py-2.5">
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                <span className="text-white font-medium">{field}</span>
                {item.value !== undefined && <span className="font-mono text-[#E4DDD4]">= {String(item.value)}</span>}
                <span className={'rounded px-2 py-0.5 text-[10px] font-semibold ' +
                  (item.status === 'cited' ? 'bg-[#7DB37D]/10 text-[#7DB37D]' : 'bg-[#D2A64A]/10 text-[#D2A64A]')}>
                  {legacyLabels && item.status === 'cited'
                    ? `Cited${item.pages && item.pages.length > 0 ? ` (page ${item.pages.join(', ')})` : ''}`
                    : item.status === 'cited' ? 'cited' : 'inferred'}
                </span>
              </div>
              {item.status === 'cited' && item.pages && item.pages.length > 0 && (
                <div className="mt-1 text-[#8D877C]">Page {item.pages.join(', ')}</div>
              )}
              {item.status === 'cited' && item.quote && <p className="mt-1.5 italic text-[#B3AEA8]">“{item.quote}”</p>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function GenerationPanel({ report, codeSource }: { report: VerificationReport | null; codeSource?: string }) {
  const attempts = Array.isArray(report?.attempts) ? report.attempts : [];
  const totalAttempts = typeof report?.total_attempts === 'number' ? report.total_attempts : attempts.length;
  const fidelity = report?.fidelity;
  const failedChecks = Array.isArray(fidelity?.checks)
    ? fidelity.checks.filter((check) => check.passed === false).map((check) => check.name || check.detail || 'unnamed check')
    : [];

  return (
    <div className="rounded-xl border border-[#383530] bg-[#262421] p-5">
      <div className="text-[13px] font-semibold text-white mb-3">Generation</div>
      <div className="grid gap-2 text-[12px] text-[#B3AEA8] sm:grid-cols-3">
        <div>Attempts: <span className="text-white">{totalAttempts} / 3</span></div>
        <div>Source: <span className="text-white">{codeSource || 'unavailable'}</span></div>
        <div>Fidelity: <span className="text-white">{typeof fidelity?.score === 'number' ? `${Math.round(fidelity.score * 100)}%` : 'unavailable'}</span></div>
      </div>
      {attempts.length > 0 && (
        <div className="mt-3 space-y-2">
          {attempts.map((attempt, index) => {
            const attemptError = attempt.error ?? attempt.report?.error;
            return (
              <div key={`${attempt.attempt ?? index}-${attempt.code_source ?? 'unknown'}`} className="rounded bg-[#2D2B28] px-3 py-2 text-[11px] text-[#B3AEA8]">
                Attempt {attempt.attempt ?? index + 1}{attempt.code_source ? ` · ${attempt.code_source}` : ''}
                {attemptError ? <div className="mt-1 text-[#CF6F66]">{attemptError}</div> : <div className="mt-1 text-[#7DB37D]">No reported error</div>}
              </div>
            );
          })}
        </div>
      )}
      {failedChecks.length > 0 && <div className="mt-3 text-[11px] text-[#D2A64A]">Fidelity mismatches: {failedChecks.join(', ')}</div>}
      {Array.isArray(fidelity?.mismatches) && fidelity.mismatches.length > 0 && <div className="mt-1 text-[11px] text-[#B3AEA8]">{fidelity.mismatches.join(' · ')}</div>}
    </div>
  );
}

function ChunkPanel({ chunks, textSource }: { chunks: PaperChunk[]; textSource?: string }) {
  return (
    <div className="rounded-xl border border-[#383530] bg-[#262421] p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="text-[13px] font-semibold text-white">Retrieved source chunks</div>
        {textSource && <span className="text-[10px] uppercase tracking-wide text-[#B3AEA8]">Text source: {textSource}</span>}
      </div>
      {textSource === 'ocr' && <p className="mb-3 text-[12px] text-[#D2A64A]">OCR&apos;d text can be noisier than the original PDF text layer.</p>}
      {chunks.length === 0 ? <p className="text-[12px] text-[#8D877C]">No persisted source chunks are available for this paper.</p> : (
        <div className="space-y-2">
          {chunks.slice(0, 12).map((chunk, index) => (
            <div key={chunk.id ?? index} className="rounded bg-[#2D2B28] px-3 py-2.5 text-[11px] text-[#B3AEA8]">
              <div className="flex flex-wrap gap-2">
                <span className="rounded bg-[#D4825E]/10 px-2 py-0.5 text-[#E8A98C]">{chunk.chunk_type || 'text'}</span>
                {chunk.section && <span>{chunk.section}</span>}
                {chunk.page != null && <span>Page {chunk.page}</span>}
              </div>
              {chunk.text && <p className="mt-1.5 leading-relaxed">{chunk.text}</p>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

type ImplData = {
  status: string;
  starter_code: string;
  shapes: Record<string, { input: number[]; output: number[] }>;
  layer_docs: Record<string, { summary: string; use_case?: string }>;
};

const PAPER_CHALLENGES: Record<string, Challenge[]> = {
  'attention-is-all-you-need': [
    { num: '#010', title: 'Scaled Dot-Product Attention', difficulty: 'Hard',   href: '/dojo/ml-attention' },
    { num: '#006', title: 'Softmax Function',             difficulty: 'Medium', href: '/dojo/ml-softmax' },
    { num: '#005', title: 'Dot Product',                  difficulty: 'Easy',   href: '/dojo/numpy-dot-product' },
    { num: '#009', title: 'Gradient Descent Step',        difficulty: 'Medium', href: '/dojo/ml-gradient-descent' },
  ],
  resnet: [
    { num: '#003', title: 'ReLU Activation',              difficulty: 'Easy',   href: '/dojo/ml-relu' },
    { num: '#004', title: 'Mean Squared Error',           difficulty: 'Medium', href: '/dojo/ml-mse' },
    { num: '#002', title: 'Sigmoid Activation',           difficulty: 'Easy',   href: '/dojo/ml-sigmoid' },
    { num: '#007', title: 'Min-Max Normalization',        difficulty: 'Medium', href: '/dojo/ml-normalize' },
  ],
  bert: [
    { num: '#010', title: 'Scaled Dot-Product Attention', difficulty: 'Hard',   href: '/dojo/ml-attention' },
    { num: '#006', title: 'Softmax Function',             difficulty: 'Medium', href: '/dojo/ml-softmax' },
    { num: '#008', title: 'Binary Cross-Entropy Loss',    difficulty: 'Medium', href: '/dojo/ml-cross-entropy' },
    { num: '#009', title: 'Gradient Descent Step',        difficulty: 'Medium', href: '/dojo/ml-gradient-descent' },
  ],
  vit: [
    { num: '#010', title: 'Scaled Dot-Product Attention', difficulty: 'Hard',   href: '/dojo/ml-attention' },
    { num: '#006', title: 'Softmax Function',             difficulty: 'Medium', href: '/dojo/ml-softmax' },
    { num: '#007', title: 'Min-Max Normalization',        difficulty: 'Medium', href: '/dojo/ml-normalize' },
    { num: '#005', title: 'Dot Product',                  difficulty: 'Easy',   href: '/dojo/numpy-dot-product' },
  ],
  lora: [
    { num: '#005', title: 'Dot Product',                  difficulty: 'Easy',   href: '/dojo/numpy-dot-product' },
    { num: '#009', title: 'Gradient Descent Step',        difficulty: 'Medium', href: '/dojo/ml-gradient-descent' },
    { num: '#010', title: 'Scaled Dot-Product Attention', difficulty: 'Hard',   href: '/dojo/ml-attention' },
    { num: '#001', title: 'Create a NumPy Array',         difficulty: 'Easy',   href: '/dojo/numpy-array-creation' },
  ],
  'flash-attention': [
    { num: '#010', title: 'Scaled Dot-Product Attention', difficulty: 'Hard',   href: '/dojo/ml-attention' },
    { num: '#006', title: 'Softmax Function',             difficulty: 'Medium', href: '/dojo/ml-softmax' },
    { num: '#005', title: 'Dot Product',                  difficulty: 'Easy',   href: '/dojo/numpy-dot-product' },
    { num: '#007', title: 'Min-Max Normalization',        difficulty: 'Medium', href: '/dojo/ml-normalize' },
  ],
};

const DIFF_COLOR: Record<string, string> = {
  Easy: 'text-[#7DB37D]', Medium: 'text-[#D2A64A]', Hard: 'text-[#CF6F66]',
};

const FLAGSHIP_TITLE_WORDS: Record<string, string> = {
  'attention-is-all-you-need': 'attention',
  'resnet': 'residual',
  'bert': 'bert',
  'vit': 'image is worth',
  'lora': 'lora',
  'flash-attention': 'flashattention',
};

export default function WorkspacePaperClient({ id }: { id: string }) {
  // Navigating between papers must discard cached tabs and in-flight UI state.
  return <WorkspaceContent key={id} id={id} />;
}

function WorkspaceContent({ id }: { id: string }) {
  const [tab, setTab] = useState<Tab>('summary');
  
  // Data states
  const [meta, setMeta] = useState<PaperMeta | null>(null);
  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [blueprintData, setBlueprintData] = useState<BlueprintData | null>(null);
  const [executableData, setExecutableData] = useState<ExecutableData | null>(null);
  const [evidence, setEvidence] = useState<EvidenceMap>({});
  const [chunks, setChunks] = useState<PaperChunk[]>([]);
  const [textSource, setTextSource] = useState<string | undefined>();
  const [verificationReport, setVerificationReport] = useState<VerificationReport | null>(null);
  const [codeSource, setCodeSource] = useState<string | undefined>();
  const [needsReview, setNeedsReview] = useState(false);
  const [implData, setImplData] = useState<ImplData | null>(null);
  const [implCode, setImplCode] = useState('');
  const [generatedRunState, setGeneratedRunState] = useState<'idle' | 'running' | 'passed' | 'failed'>('idle');
  const [generatedRunOutput, setGeneratedRunOutput] = useState('');
  
  // UI states
  const [loading, setLoading] = useState(true);
  const [tabLoading, setTabLoading] = useState(false);
  const [error, setError] = useState('');
  // Library papers were never given a blueprint/executable graph: an expected state, not an error.
  const [notGenerated, setNotGenerated] = useState<Record<string, boolean>>({});
  const markNotGenerated = (tabKey: string, err: unknown) => {
    if (!/not generated yet/i.test((err as Error).message ?? '')) return false;
    setNotGenerated(prev => ({ ...prev, [tabKey]: true }));
    return true;
  };
  
  // Tutor chat state
  const [numericId, setNumericId] = useState<number | null>(null);
  const [chat, setChat] = useState<{ role: 'user' | 'assistant'; text: string }[]>([
    { role: 'assistant', text: 'Ask me anything about this paper. I can explain the architecture, compare it with related work, and discuss implementation details.' },
  ]);
  const [input, setInput] = useState('');
  const [tutorLoading, setTutorLoading] = useState(false);
  const [tutorSessionId, setTutorSessionId] = useState<string | null>(null);

  useEffect(() => {
    setError('');
    fetchSummary();
  }, [id]);

  useEffect(() => {
    setError('');
    if (tab === 'graph') fetchGraph();
    else if (tab === 'blueprint') fetchBlueprint();
    else if (tab === 'executable') fetchExecutable();
    else if (tab === 'implement') fetchImplement();
  }, [tab, id]);

  const fetchSummary = async () => {
    setLoading(true);
    setError('');
    setMeta(null);
    setEvidence({});
    setChunks([]);
    setTextSource(undefined);
    setVerificationReport(null);
    setCodeSource(undefined);

    if (FLAGSHIP_META[id]) {
      setMeta({ ...FLAGSHIP_META[id] });
      setLoading(false);
      apiGet<{ papers?: {id: number, title: string}[] } | null>('/api/papers')
        .then(data => {
          const papers = Array.isArray(data?.papers) ? data.papers : [];
          const found = papers.find(p => p.id.toString() === id ||
            p.title.toLowerCase().includes(FLAGSHIP_TITLE_WORDS[id] ?? ''));
          if (found) setNumericId(found.id);
        })
        .catch(() => {});
      return;
    }
    try {
      const data = await apiGet<unknown>(`/api/papers/${id}`);
      const normalizedMeta = normalizePaperMeta(data);
      setMeta(normalizedMeta);
      if (isRecord(data)) {
        setNeedsReview(data.generation_status === 'needs_review');
        setEvidence(normalizeEvidence(data.evidence));
        setChunks(normalizeChunks(data.chunks));
        setVerificationReport(normalizeVerificationReport(data.verification_report));
        const ingestion = isRecord(data.ingestion) ? data.ingestion : {};
        setTextSource(optionalString(ingestion.text_source));
        const compiled = isRecord(data.generated_code_compiled) ? data.generated_code_compiled : {};
        setCodeSource(optionalString(compiled.code_source));
      }

      const parsedId = Number.parseInt(id, 10);
      setNumericId(Number.isFinite(parsedId) ? parsedId : null);
    } catch (err: unknown) {
      setError((err as Error).message || 'Failed to load summary');
    } finally {
      setLoading(false);
    }
  };

  const fetchGraph = async (refresh = false) => {
    if (graphData && !refresh) return;
    if (FLAGSHIP_GRAPH[id]) { setGraphData(FLAGSHIP_GRAPH[id]); return; }
    setTabLoading(true);
    try {
      const data = await apiGet<GraphData>(`/api/papers/${id}/knowledge-graph`);
      setGraphData(data);
    } catch (err: unknown) {
      setError((err as Error).message || 'Failed to load graph');
    } finally {
      setTabLoading(false);
    }
  };

  const fetchBlueprint = async (refresh = false) => {
    if (blueprintData && !refresh) return;
    if (FLAGSHIP_BLUEPRINT[id]) { setBlueprintData(FLAGSHIP_BLUEPRINT[id]); return; }
    setTabLoading(true);
    try {
      const data = await apiGet<BlueprintData>(`/api/papers/${id}/blueprint`);
      setBlueprintData(data);
    } catch (err: unknown) {
      if (!markNotGenerated('blueprint', err)) setError((err as Error).message || 'Failed to load blueprint');
    } finally {
      setTabLoading(false);
    }
  };

  const fetchExecutable = async (refresh = false) => {
    if (executableData && !refresh) return;
    if (FLAGSHIP_CODE[id]) { setExecutableData(FLAGSHIP_CODE[id]); return; }
    setTabLoading(true);
    try {
      const data = await apiGet<ExecutableData>(`/api/papers/${id}/executable-graph`);
      setExecutableData(data);
      setVerificationReport(data.verification_report ?? verificationReport);
      setCodeSource(optionalString(data.compiled?.code_source) ?? codeSource);
    } catch (err: unknown) {
      if (!markNotGenerated('executable', err)) setError((err as Error).message || 'Failed to load executable code');
    } finally {
      setTabLoading(false);
    }
  };

  const fetchImplement = async () => {
    if (implData) return;
    setTabLoading(true);
    try {
      const data = await apiGet<ImplData>(`/api/papers/${id}/implement`);
      setImplData(data);
      setImplCode(data.starter_code);
    } catch (err: unknown) {
      setError((err as Error).message || 'Failed to load implementation');
    } finally {
      setTabLoading(false);
    }
  };

  const runGeneratedCode = async () => {
    if (!executableData?.code || generatedRunState === 'running') return;
    setGeneratedRunState('running');
    setGeneratedRunOutput('');
    try {
      const result = await apiPost<{ stdout?: string; stderr?: string; exit_code?: number }>(
        '/api/dojo/execute',
        { code: executableData.code, stdin: '' },
        SANDBOX_REQUEST_TIMEOUT_MS,
      );
      const output = result.stdout || result.stderr || 'Execution finished without output.';
      setGeneratedRunOutput(output);
      setGeneratedRunState(result.exit_code === 0 && !result.stderr ? 'passed' : 'failed');
    } catch (err: unknown) {
      setGeneratedRunOutput((err as Error).message || 'Sandbox execution failed.');
      setGeneratedRunState('failed');
    }
  };

  // Poll for processing status
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (
      (tab === 'graph' && graphData?.status === 'processing') ||
      (tab === 'blueprint' && blueprintData?.status === 'processing') ||
      (tab === 'executable' && executableData?.status === 'processing')
    ) {
      // Schedule the next request only after a response updates the data.
      // This bypasses the completed-data cache without overlapping slow requests.
      timer = setTimeout(() => {
        if (tab === 'graph') fetchGraph(true);
        if (tab === 'blueprint') fetchBlueprint(true);
        if (tab === 'executable') fetchExecutable(true);
      }, 3000);
    }
    return () => clearTimeout(timer);
  }, [id, tab, graphData, blueprintData, executableData]);

  const sendMessage = async () => {
    const userMsg = input.trim();
    if (!userMsg || tutorLoading) return;
    setChat(prev => [...prev, { role: 'user', text: userMsg }]);
    setInput('');
    setTutorLoading(true);
    
    const nid = numericId ?? parseInt(id, 10);
    
    try {
      if (numericId !== null || !isNaN(parseInt(id, 10))) {
        // Use paper-specific RAG endpoint
        const res = await apiPost<{ answer: string; referenced_papers: number[] }>(
          `/api/papers/${nid}/ask`,
          { question: userMsg }
        );
        setChat(prev => [...prev, { role: 'assistant', text: res.answer }]);
        // Show referenced paper IDs as a soft follow-up message if any
        if (res.referenced_papers?.length > 0) {
          setChat(prev => [...prev, { 
            role: 'assistant', 
            text: `See also: ${res.referenced_papers.map(pid => `Paper #${pid}`).join(', ')}`
          }]);
        }
      } else {
        // Fallback: general tutor (should rarely hit)
        const res = await apiPost<{ answer: string; session_id: string }>('/api/tutor/ask', {
          query: userMsg,
          session_id: tutorSessionId,
          context_type: 'paper',
          context_data: { title: meta?.title ?? '', paper_id: id },
        });
        setTutorSessionId(res.session_id);
        setChat(prev => [...prev, { role: 'assistant', text: res.answer }]);
      }
    } catch (err: unknown) {
      setChat(prev => [...prev, { 
        role: 'assistant', 
        text: (err as Error)?.message || 'Sorry, I could not answer that question.' 
      }]);
    } finally {
      setTutorLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="flex flex-col bg-transparent text-white p-8" style={{ height: 'calc(100vh - 56px)' }}>
        <div className="animate-pulse space-y-4">
          <div className="h-4 bg-[#383530] rounded w-1/4" />
          <div className="h-8 bg-[#383530] rounded w-1/2" />
          <div className="h-4 bg-[#383530] rounded w-1/3" />
        </div>
      </div>
    );
  }

  if (!meta) {
    return (
      <div className="flex flex-col items-center justify-center gap-3 bg-transparent p-8 text-center text-white" style={{ height: 'calc(100vh - 56px)' }}>
        <h1 className="text-lg font-semibold">Paper workspace unavailable</h1>
        <p className="max-w-lg text-sm leading-relaxed text-[#B3AEA8]">
          {error
            ? `We couldn't load this paper workspace: ${error}`
            : 'No paper data is available for this workspace yet.'}
        </p>
        {error && <p className="max-w-lg text-sm text-[#B3AEA8]">{paperFailure(error).advice}</p>}
        <button type="button" onClick={fetchSummary} className="text-sm text-[#D4825E] underline">Retry workspace</button>
        <Link href="/papers" className="mt-2 rounded-lg border border-[#383530] px-4 py-2 text-sm text-[#B3AEA8] hover:text-white">
          Back to papers
        </Link>
      </div>
    );
  }

  const challenges = PAPER_CHALLENGES[id] ?? [];
  const archSlug = paperToArchSlug(id);

  return (
    <div className="flex flex-col bg-transparent text-white" style={{ height: 'calc(100vh - 56px)' }}>
      {/* HEADER */}
      <div className="border-b border-[#2D2B28] bg-[#211F1C] px-6 py-4 flex-shrink-0">
        {error && (
          <div role="alert" className="mb-4 bg-[#CF6F66]/10 border border-[#CF6F66]/20 px-4 py-2 text-xs text-[#CF6F66] rounded">
            Could not load data ({error})
            {['graph', 'blueprint', 'executable'].includes(tab) && <button type="button" className="ml-3 underline" onClick={() => {
              setError('');
              if (tab === 'graph') fetchGraph(true);
              if (tab === 'blueprint') fetchBlueprint(true);
              if (tab === 'executable') fetchExecutable(true);
            }}>Retry loading</button>}
          </div>
        )}
        <Link href="/papers" className="inline-flex items-center gap-1 text-[11px] text-[#787269] hover:text-white mb-3">← Research Hub</Link>
        <div className="flex items-start justify-between">
          <div>
            <div className="h-0.5 w-8 rounded-full mb-2" style={{ backgroundColor: meta.color }} />
            <h1 className="text-[18px] font-bold text-white leading-tight max-w-2xl">{meta.title}</h1>
            <div className="text-[12px] text-[#787269] mt-1">
              {meta.authors}{meta.year ? ` · ${meta.year}` : ''}
            </div>
            {(() => {
              const archNameMap: Record<string, string> = {
                'attention-is-all-you-need': 'Transformer',
                'resnet': 'ResNet',
                'bert': 'BERT',
                'vit': 'ViT',
                'lora': 'LoRA',
                'flash-attention': 'Flash Attention',
              };
              const archName = archNameMap[id];
              const archEntry = archName ? findArch(archName) : undefined;
              return (
                <div className="mt-3 flex gap-2">
                  <Link href="/papers?tab=library"
                    className="inline-flex items-center gap-1.5 text-[11px] font-medium rounded px-2.5 py-0.5 border border-[#38523E] bg-[#2D2B28] text-[#B3AEA8] hover:text-white hover:border-[#787269]">
                    View in Library →
                  </Link>
                  {archEntry && (
                    <Link href={`/architectures/${archEntry.slug}`}
                      className="inline-flex items-center gap-1.5 text-[11px] font-medium rounded px-2.5 py-0.5 border"
                      style={{ color: meta.color, borderColor: meta.color + '40', backgroundColor: meta.color + '10' }}>
                      Architecture: {archEntry.name} →
                    </Link>
                  )}
                </div>
              );
            })()}
          </div>
        </div>

        {/* Tabs */}
        <div className="flex gap-1 mt-4">
          {TAB_LIST.map(t => (
            <button key={t.id} type="button" onClick={() => setTab(t.id)}
              className={'px-3 py-1.5 text-[12px] rounded-md transition-colors ' +
                (tab === t.id ? 'bg-[#2D2B28] text-white font-semibold' : 'text-[#787269] hover:text-white')}>
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {/* BODY */}
      <div className="flex-1 overflow-y-auto p-6 relative">
        {tabLoading && (
          <div className="absolute inset-0 bg-[#24221F]/50 z-10 flex items-center justify-center">
            <div className="animate-pulse bg-[#262421] border border-[#383530] p-4 rounded-xl text-sm">Loading...</div>
          </div>
        )}

        {tab === 'summary' && (
          <div className="max-w-2xl space-y-6">
            {needsReview && <div role="alert" className="rounded-xl border border-[#D2A64A]/30 bg-[#D2A64A]/10 p-4 text-sm text-[#B3AEA8]">
              <h2 className="font-semibold text-[#D2A64A]">Generated output needs review</h2>
              <p className="mt-2">We could not verify all of the generated code. Compare the extracted evidence with the paper and review the validation report before using it.</p>
              <Link href="/papers?tab=workspace" className="mt-2 inline-block text-[#D4825E] underline">Try a clearer PDF</Link>
            </div>}
            {archSlug && (
              <div>
                <div className="text-[13px] font-semibold text-white mb-3">Architecture</div>
                <ArchDiagramView slug={archSlug} />
              </div>
            )}
            <div className="rounded-xl border border-[#383530] bg-[#262421] p-5">
              <div className="text-[13px] font-semibold text-white mb-3">Abstract</div>
              <p className="text-[13px] leading-relaxed text-[#B3AEA8]">{meta.abstract}</p>
            </div>
            {meta.contributions && meta.contributions.length > 0 && (
              <div className="rounded-xl border border-[#383530] bg-[#262421] p-5">
                <div className="text-[13px] font-semibold text-white mb-3">Key Contributions</div>
                <ul className="space-y-2 text-[13px] text-[#B3AEA8]">
                  {meta.contributions.map((c: string) => (
                    <li key={c} className="flex gap-2">
                      <span style={{ color: meta.color }}>→</span> {c}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            <EvidencePanel evidence={evidence} />
            <GenerationPanel report={verificationReport} codeSource={codeSource} />
            <ChunkPanel chunks={chunks} textSource={textSource} />
          </div>
        )}

        {tab === 'graph' && graphData?.status === 'processing' && (
          <div className="flex flex-col items-center justify-center h-full text-[#B3AEA8] text-sm">
            <div className="animate-spin mb-4 border-2 border-t-[#D4825E] border-r-transparent border-b-transparent border-l-transparent rounded-full w-8 h-8" />
            Still processing...
            <div className="w-64 bg-[#262421] rounded-full h-2 mt-4 overflow-hidden">
              <div className="bg-[#D4825E] h-full rounded-full animate-pulse w-1/2"></div>
            </div>
          </div>
        )}
        {tab === 'graph' && graphData?.status !== 'processing' && graphData?.nodes && (
          <div className="rounded-xl border border-[#383530] bg-[#262421] p-4" style={{ height: 520 }}>
            <div className="text-[13px] font-semibold text-white mb-4">Concept Graph</div>
            <svg viewBox="0 0 600 480" className="w-full h-[440px]">
              {graphData.edges?.map((edge: GraphEdge) => {
                const na = graphData.nodes?.find((n: GraphNode) => n.id === edge.source);
                const nb = graphData.nodes?.find((n: GraphNode) => n.id === edge.target);
                if (!na || !nb) return null;
                return <line key={edge.source + edge.target} x1={na.x || Math.random()*500} y1={na.y || Math.random()*400} x2={nb.x || Math.random()*500} y2={nb.y || Math.random()*400} stroke="#383530" strokeWidth={1.5} />;
              })}
              {graphData.nodes?.map((n: GraphNode) => {
                const nx = n.x || (Math.random() * 400 + 100);
                const ny = n.y || (Math.random() * 300 + 100);
                const color = n.color || '#D4825E';
                return (
                  <g key={n.id}>
                    <circle cx={nx} cy={ny} r={36} fill={color + '18'} stroke={color + '60'} strokeWidth={1.5} />
                    <text x={nx} y={ny + 1} textAnchor="middle" dominantBaseline="middle" fill={color} fontSize={12} fontWeight={600}>
                      {n.label}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        )}

        {(tab === 'blueprint' || tab === 'executable') && notGenerated[tab] && (
          <div className="rounded-xl border border-[#383530] bg-[#262421] p-6 text-sm text-[#B3AEA8]">
            No {tab === 'blueprint' ? 'blueprint' : 'executable code'} has been generated for this library paper.
            Upload a PDF in the Research Hub to generate one.
          </div>
        )}
        {tab === 'blueprint' && blueprintData?.status === 'processing' && (
          <div className="flex flex-col items-center justify-center h-full text-[#B3AEA8] text-sm">
            <div className="animate-spin mb-4 border-2 border-t-[#D4825E] border-r-transparent border-b-transparent border-l-transparent rounded-full w-8 h-8" />
            Still processing...
          </div>
        )}
        {tab === 'blueprint' && blueprintData?.status !== 'processing' && blueprintData?.components && (
          <div className="rounded-xl border border-[#383530] bg-[#262421] p-6">
            <div className="flex items-center justify-between border-b border-[#2D2B28] pb-4 mb-4">
              <div className="text-[13px] font-semibold text-white">Architecture Blueprint</div>
              {blueprintData.confidence_score !== undefined && blueprintData.confidence_score < 0.70 && (
                <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-[#CF6F66]/12 text-[#CF6F66] text-[11px] font-semibold border border-[#CF6F66]/20">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#CF6F66] animate-pulse" />
                  Approximate match ({Math.round(blueprintData.confidence_score * 100)}% confidence)
                </div>
              )}
            </div>
            {blueprintData.confidence_score !== undefined && blueprintData.confidence_score < 0.70 && (
              <div role="alert" className="mb-4 rounded-lg border border-[#D2A64A]/30 bg-[#D2A64A]/10 p-4 text-sm text-[#B3AEA8]">
                <p className="font-semibold text-[#D2A64A]">Check this blueprint against the paper</p>
                <p className="mt-2">Some connections or layer details are uncertain. Review the source diagrams and methods before using the generated code.</p>
                <Link href="/papers?tab=workspace" className="mt-2 inline-block text-[#D4825E] underline">Upload the full paper or a clearer PDF</Link>
              </div>
            )}
            <div className="text-sm text-[#B3AEA8]">
              {blueprintData.components?.map((c: BlueprintComponent) => (
                <div key={c.name} className="mb-2 p-2 bg-[#2D2B28] rounded">
                  <span className="font-semibold">{c.name}</span>: {describeComponent(c)}
                </div>
              ))}
            </div>
          </div>
        )}

        {tab === 'executable' && executableData?.status === 'processing' && (
          <div className="flex flex-col items-center justify-center h-full text-[#B3AEA8] text-sm">
            <div className="animate-spin mb-4 border-2 border-t-[#D4825E] border-r-transparent border-b-transparent border-l-transparent rounded-full w-8 h-8" />
            Still processing...
          </div>
        )}
        {tab === 'executable' && executableData?.status !== 'processing' && executableData?.code && (
          <div className="rounded-xl border border-[#383530] bg-[#211F1C] overflow-hidden">
            <div className="flex items-center justify-between border-b border-[#2D2B28] px-4 py-2.5">
              <div>
                <div className="text-[13px] font-semibold text-white">implementation.{executableData.language === 'python' ? 'py' : 'txt'}</div>
                <div className={'mt-1 text-[10px] font-semibold uppercase tracking-wide ' +
                  (executableData.verification_report?.passed ? 'text-[#7DB37D]' : 'text-[#D2A64A]')}>
                  {executableData.verification_report?.passed ? 'Phase 1 verified' : (executableData.status || 'Needs review')}
                </div>
              </div>
              <button type="button" onClick={runGeneratedCode} disabled={generatedRunState === 'running'} className="text-[12px] px-3 py-1 rounded-lg bg-[#D4825E] disabled:opacity-50 text-black font-semibold hover:bg-[#E8A98C]">
                {generatedRunState === 'running' ? 'Running…' : 'Run'}
              </button>
            </div>
            {executableData.verification_report && (
              <div className="border-b border-[#2D2B28] px-4 py-3 text-[11px] text-[#B3AEA8]">
                {executableData.verification_report.entrypoint_class && <span className="mr-4">Entrypoint: <span className="text-white">{executableData.verification_report.entrypoint_class}</span></span>}
                {executableData.verification_report.input_shape && executableData.verification_report.output_shape && (
                  <span>Shape: <span className="text-white">({executableData.verification_report.input_shape.join(', ')}) → ({executableData.verification_report.output_shape.join(', ')})</span></span>
                )}
                {(executableData.verification_report.error || executableData.last_generation_error) && (
                  <div className="mt-2 text-[#CF6F66]">{executableData.verification_report.error || executableData.last_generation_error}</div>
                )}
              </div>
            )}
            <pre className="p-4 text-[12px] text-[#B3AEA8] overflow-x-auto leading-relaxed font-mono whitespace-pre-wrap">
              {executableData.code}
            </pre>
            {generatedRunOutput && (
              <pre className={'border-t border-[#2D2B28] p-4 text-[12px] whitespace-pre-wrap ' + (generatedRunState === 'passed' ? 'text-[#7DB37D]' : 'text-[#CF6F66]')}>
                {generatedRunOutput}
              </pre>
            )}
          </div>
        )}

        {tab === 'graph' && Object.keys(evidence).length > 0 && (
          <div className="mt-4 max-w-2xl">
            <EvidencePanel evidence={evidence} title="Extraction evidence" legacyLabels />
          </div>
        )}

        {tab === 'challenges' && !PAPER_CHALLENGES[id] && /^\d+$/.test(id) && <PaperChallenges key={id} paperId={id} />}
        {tab === 'challenges' && (PAPER_CHALLENGES[id] || !/^\d+$/.test(id)) && (
          <div className="space-y-3 max-w-2xl">
            <div className="text-[12px] text-[#787269] mb-4">
              Curated Dojo practice related to <span className="text-white">{meta.title}</span>
            </div>
            {challenges.length === 0 && <p className="text-sm text-[#B3AEA8]">No curated exercises are available for this paper. <Link href="/dojo" className="text-[#D4825E] underline">Browse the Dojo</Link>.</p>}
            {challenges.map(p => (
              <div key={p.num} className="flex items-center justify-between rounded-xl border border-[#383530] bg-[#262421] px-4 py-3">
                <div>
                  <span className="text-[11px] text-[#787269] mr-2">{p.num}</span>
                  <span className="text-[14px] font-semibold text-white">{p.title}</span>
                </div>
                <div className="flex items-center gap-3">
                  <span className={DIFF_COLOR[p.difficulty] + ' text-[12px]'}>{p.difficulty}</span>
                  <Link href={p.href} className="text-[12px] px-3 py-1 rounded-lg bg-[#D4825E] text-black font-semibold hover:bg-[#E8A98C]">
                    Solve →
                  </Link>
                </div>
              </div>
            ))}
          </div>
        )}

        {tab === 'tutor' && (
          <div className="flex flex-col gap-3 max-w-2xl h-[480px]">
            <div className="flex-1 overflow-y-auto space-y-3 rounded-xl border border-[#383530] bg-[#262421] p-4">
              {chat.map((msg, i) => (
                <div key={i} className={msg.role === 'user' ? 'flex justify-end' : 'flex justify-start'}>
                  <div className={'max-w-[80%] rounded-xl px-4 py-2.5 text-[13px] leading-relaxed ' +
                    (msg.role === 'user' ? 'bg-[#D4825E] text-black font-medium' : 'bg-[#2D2B28] text-[#B3AEA8]')}>
                    {msg.role === 'user' ? (
                      msg.text
                    ) : (
                      <div className="[&_p]:mb-2 [&_p:last-child]:mb-0 [&_ol]:list-decimal [&_ol]:pl-5 [&_ul]:list-disc [&_ul]:pl-5 [&_li]:mb-1 [&_strong]:text-white [&_code]:text-[#D4825E]">
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.text}</ReactMarkdown>
                      </div>
                    )}
                  </div>
                </div>
              ))}
              {tutorLoading && (
                <div className="flex justify-start">
                  <div className="max-w-[80%] rounded-xl px-4 py-2.5 text-[13px] bg-[#2D2B28] text-[#B3AEA8] flex items-center gap-2">
                    <div className="w-1.5 h-1.5 bg-[#787269] rounded-full animate-bounce" />
                    <div className="w-1.5 h-1.5 bg-[#787269] rounded-full animate-bounce" style={{ animationDelay: '0.15s' }} />
                    <div className="w-1.5 h-1.5 bg-[#787269] rounded-full animate-bounce" style={{ animationDelay: '0.3s' }} />
                  </div>
                </div>
              )}
            </div>
            <div className="flex gap-2">
              <input value={input} onChange={e => setInput(e.target.value)}
                onKeyDown={e => e.key === 'Enter' && sendMessage()}
                placeholder="Ask about this paper..."
                disabled={tutorLoading}
                className="flex-1 bg-[#262421] border border-[#383530] rounded-xl px-4 py-2.5 text-[13px] text-white placeholder:text-[#787269] outline-none focus:border-[#D4825E]" />
              <button onClick={sendMessage} disabled={tutorLoading}
                className="px-4 py-2.5 rounded-xl bg-[#D4825E] text-black text-[13px] font-semibold hover:bg-[#E8A98C] disabled:opacity-50">Send</button>
            </div>
          </div>
        )}

        {tab === 'implement' && (
          <div className="flex h-full gap-4">
            {/* Left Pane: Editor */}
            <div className="flex flex-col w-[60%] h-full rounded-xl border border-[#383530] bg-[#211F1C] overflow-hidden">
              <div className="flex flex-col border-b border-[#2D2B28] px-4 py-3">
                <div className="text-[14px] font-bold text-white">Implement {meta.title}</div>
                <div className="text-[12px] text-[#B3AEA8] mt-1">Starter code generated from the architecture graph. Edit freely.</div>
                {implData?.status === "no_graph" && (
                  <div className="mt-2 bg-[#D2A64A]/10 border border-[#D2A64A]/20 text-[#D2A64A] px-3 py-2 text-[12px] rounded-lg">
                    No architecture graph available for this paper. Upload the paper PDF to extract architecture data.
                  </div>
                )}
              </div>
              <div className="flex-1 min-h-[400px]">
                <MonacoEditor
                  height="calc(100vh - 280px)"
                  language="python"
                  theme="vs-dark"
                  value={implCode}
                  onChange={v => setImplCode(v ?? '')}
                  options={{
                    fontSize: 13,
                    minimap: { enabled: false },
                    scrollBeyondLastLine: false,
                    fontFamily: 'JetBrains Mono, monospace',
                  }}
                />
              </div>
              <div className="border-t border-[#2D2B28] p-3 flex items-center justify-between">
                <Link
                  href={`/papers/${id}/implement`}
                  className="text-[12px] px-4 py-2 rounded-lg bg-[#D4825E] text-black font-semibold hover:bg-[#E8A98C]"
                >
                  Start Guided Implementation →
                </Link>

              </div>
            </div>

            {/* Right Pane: Shape Hints & Layer Guide */}
            <div className="flex flex-col w-[40%] h-full overflow-y-auto space-y-4">
              <div className="rounded-xl border border-[#383530] bg-[#262421] p-5">
                <div className="text-[10px] uppercase font-bold text-[#D4825E] tracking-wider mb-4">Tensor Shapes</div>
                {implData?.shapes && Object.keys(implData.shapes).length > 0 ? (
                  <div className="space-y-2">
                    {Object.entries(implData.shapes).map(([nodeId, shape]) => {
                      const inStr = Array.isArray(shape.input) ? `(${shape.input.join(', ')})` : String(shape.input);
                      const outStr = Array.isArray(shape.output) ? `(${shape.output.join(', ')})` : String(shape.output);
                      return (
                        <div key={nodeId} className="flex flex-col py-1 border-b border-[#2D2B28] last:border-0">
                          <span className="text-[11px] font-semibold text-white mb-1">{nodeId}</span>
                          <span className="text-[11px] font-mono text-[#B3AEA8]">{inStr} → {outStr}</span>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <div className="text-[12px] text-[#787269]">No shape information available.</div>
                )}
              </div>

              <div className="rounded-xl border border-[#383530] bg-[#262421] p-5">
                <div className="text-[10px] uppercase font-bold text-[#D4825E] tracking-wider mb-4">Layer Guide</div>
                {implData?.layer_docs && Object.keys(implData.layer_docs).length > 0 ? (
                  <div className="space-y-4">
                    {Object.entries(implData.layer_docs).map(([nodeId, doc]) => (
                      <div key={nodeId} className="flex flex-col pb-3 border-b border-[#2D2B28] last:border-0 last:pb-0">
                        <span className="text-[12px] font-semibold text-[#E4DDD4] mb-1">{nodeId}</span>
                        <span className="text-[11px] leading-relaxed text-[#787269]">{doc.summary}</span>
                        {doc.use_case && <span className="text-[11px] leading-relaxed text-[#787269] italic mt-1">Use case: {doc.use_case}</span>}
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-[12px] text-[#787269]">No layer documentation available.</div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
