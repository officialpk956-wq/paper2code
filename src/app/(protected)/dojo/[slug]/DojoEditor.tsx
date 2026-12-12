'use client';

import dynamic from 'next/dynamic';
import WorkspaceTutor from '@/components/tutor/WorkspaceTutor';
import Link from 'next/link';
import { useParams } from 'next/navigation';
import { useState, useEffect, useRef } from 'react';
import { PROBLEMS, getProblemBySlug, getProblemIndex } from '@/data/problems';
import { apiGet, apiPost, isLoggedIn, SANDBOX_REQUEST_TIMEOUT_MS } from '@/lib/api';
import { submissionIdentity, type PendingSubmission } from '@/lib/dojo-idempotency';
import { useAuthModal } from '@/components/AuthModalContext';
import { loader, type OnMount } from '@monaco-editor/react';

import { motion, AnimatePresence } from 'framer-motion';
import { Icon } from '@/components/ui/Icon';
import { Spinner } from '@/components/ui/Spinner';

// Self-hosted Monaco assets (scripts/copy-monaco-assets.mjs) — avoids the
// jsdelivr CDN default, whose editor.main.css failing to load leaves
// Monaco's raw <textarea> chrome unhidden (visible white box) and the
// cursor unstyled.
loader.config({ paths: { vs: '/monaco-editor/vs' } });

const MonacoEditor = dynamic(() => import('@monaco-editor/react'), { ssr: false });

type SlugMeta = { archSlug?: string; archName?: string; paperSlug?: string; paperTitle?: string; learnPath?: string; learnName?: string };
const SLUG_META: Record<string, SlugMeta> = {
  'numpy-array-creation': { learnPath: '/learn/mathematics', learnName: 'Mathematics' },
  'ml-sigmoid':           { archSlug: 'transformer', archName: 'Transformer', learnPath: '/learn/deep-learning', learnName: 'Deep Learning' },
  'ml-relu':              { archSlug: 'resnet', archName: 'ResNet', paperSlug: 'resnet', paperTitle: 'Deep Residual Learning', learnPath: '/learn/deep-learning', learnName: 'Deep Learning' },
  'ml-mse':               { archSlug: 'resnet', archName: 'ResNet', paperSlug: 'resnet', paperTitle: 'Deep Residual Learning', learnPath: '/learn/deep-learning', learnName: 'Deep Learning' },
  'numpy-dot-product':    { paperSlug: 'lora', paperTitle: 'LoRA', learnPath: '/learn/mathematics', learnName: 'Mathematics' },
  'ml-softmax':           { archSlug: 'transformer', archName: 'Transformer', paperSlug: 'attention-is-all-you-need', paperTitle: 'Attention Is All You Need', learnPath: '/learn/deep-learning', learnName: 'Deep Learning' },
  'ml-normalize':         { archSlug: 'vit', archName: 'ViT', paperSlug: 'vit', paperTitle: 'An Image is Worth 16×16 Words', learnPath: '/learn/computer-vision', learnName: 'Computer Vision' },
  'ml-cross-entropy':     { archSlug: 'bert', archName: 'BERT', paperSlug: 'bert', paperTitle: 'BERT', learnPath: '/learn/natural-language-processing', learnName: 'Natural Language Processing' },
  'ml-gradient-descent':  { paperSlug: 'lora', paperTitle: 'LoRA', learnPath: '/learn/deep-learning', learnName: 'Deep Learning' },
  'ml-attention':         { archSlug: 'transformer', archName: 'Transformer', paperSlug: 'attention-is-all-you-need', paperTitle: 'Attention Is All You Need', learnPath: '/learn/natural-language-processing', learnName: 'Natural Language Processing' },
};

type LeftTab   = 'description' | 'submissions' | 'notes';
type ConsoleTab = 'testcase' | 'result';
type RunState  = 'idle' | 'running' | 'passed' | 'failed' | 'error';

type CaseResult = {
  name?: string; kind: 'sample' | 'hidden'; passed: boolean;
  time_ms?: number; got?: string; expected?: string; explain?: string; feedback?: string;
};
type GradeResult = {
  passed: boolean; total?: number; num_passed?: number; time_ms?: number;
  cases?: CaseResult[]; stdout?: string; stderr?: string; compile_error?: string;
  status?: string; error?: string; task_id?: string; result?: GradeResult;
};

/* ── Per-case results (LeetCode-style, sample expandable / hidden locked) ── */
function CaseResults({ cases, numPassed, total }: { cases: CaseResult[]; numPassed: number; total: number }) {
  const [open, setOpen] = useState<number | null>(null);
  const allPass = numPassed === total && total > 0;
  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
        {allPass ? <Icon name="check" size={16} style={{ color: '#7DB37D' }} /> : <Icon name="x" size={16} style={{ color: '#CF6F66' }} />}
        <span style={{ fontSize: 13, fontWeight: 700, color: allPass ? '#7DB37D' : '#CF6F66' }}>
          {numPassed} / {total} tests passed
        </span>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        {cases.map((c, i) => {
          const isSample = c.kind === 'sample';
          const expandable = isSample && (c.got !== undefined || c.expected !== undefined);
          const isOpen = open === i;
          return (
            <div key={i} style={{ background: '#282622', border: '1px solid #2D2B28', borderRadius: 3, overflow: 'hidden' }}>
              <button
                onClick={() => expandable && setOpen(isOpen ? null : i)}
                style={{
                  width: '100%', display: 'flex', alignItems: 'center', gap: 8, padding: '8px 10px',
                  background: 'none', border: 'none', textAlign: 'left', cursor: expandable ? 'pointer' : 'default',
                }}
              >
                {c.passed
                  ? <Icon name="check" size={14} style={{ color: '#7DB37D', flexShrink: 0 }} />
                  : <Icon name="x" size={14} style={{ color: '#CF6F66', flexShrink: 0 }} />}
                {!isSample && null}
                <span style={{ fontSize: 12, color: '#E4DDD4' }}>
                  {isSample ? (c.name || `Test ${i + 1}`) : `Hidden test ${i + 1}`}
                </span>
                <span style={{ fontSize: 11, color: c.passed ? '#7DB37D' : '#CF6F66', marginLeft: 'auto' }}>
                  {c.passed ? 'Passed' : 'Failed'}{c.time_ms != null ? ` · ${c.time_ms}ms` : ''}
                </span>
                {expandable && (
                  <Icon name="chevron-down" size={13} style={{ color: '#BDB7AE', flexShrink: 0, transform: isOpen ? 'rotate(180deg)' : 'none', transition: 'transform .15s' }} />
                )}
              </button>
              {!c.passed && c.feedback && (
                <div style={{ padding: '0 10px 9px 32px', fontSize: 11.5, color: '#D2A64A', lineHeight: 1.5 }}>
                  Hint: {c.feedback}
                </div>
              )}
              {isOpen && expandable && (
                <div style={{ padding: '0 10px 10px 32px', fontSize: 11.5, fontFamily: 'JetBrains Mono, monospace', lineHeight: 1.7 }}>
                  {c.explain && <div style={{ color: '#BDB7AE', marginBottom: 5 }}># {c.explain}</div>}
                  {c.expected !== undefined && (
                    <div><span style={{ color: '#DC9674' }}>expected&nbsp;</span><span style={{ color: '#BDB7AE' }}>{c.expected}</span></div>
                  )}
                  {c.got !== undefined && (
                    <div><span style={{ color: c.passed ? '#7DB37D' : '#CF6F66' }}>got&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</span><span style={{ color: '#BDB7AE' }}>{c.got}</span></div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function LoadingDots() {
  return (
    <span className="inline-flex items-center gap-[3px]">
      {[0, 0.12, 0.24].map((delay, i) => (
        <motion.span
          key={i}
          className="block w-[4px] h-[4px] rounded-full bg-current"
          animate={{ y: [0, -4, 0] }}
          transition={{ duration: 0.5, repeat: Infinity, ease: 'easeInOut', delay }}
        />
      ))}
    </span>
  )
}

/* ── Timer ─────────────────────────────────────────────── */
function Timer() {
  const [secs, setSecs] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setSecs(s => s + 1), 1000);
    return () => clearInterval(id);
  }, []);
  const m = String(Math.floor(secs / 60)).padStart(2, '0');
  const s = String(secs % 60).padStart(2, '0');
  return <span className="font-mono text-sm text-white tabular-nums">{m}:{s}</span>;
}

/* ── Difficulty badge ───────────────────────────────────── */
function DiffBadge({ d }: { d: string }) {
  const cls =
    d === 'Easy'   ? 'bg-[#7DB37D]/12 text-[#7DB37D]' :
    d === 'Medium' ? 'bg-[#D2A64A]/12 text-[#D2A64A]' :
                     'bg-[#CF6F66]/12 text-[#CF6F66]';
  return (
    <span className={`text-xs font-semibold px-2 py-0.5 rounded-md ${cls}`}>{d}</span>
  );
}

/* ══════════════════════════════════════════════════════════
   PAGE
══════════════════════════════════════════════════════════ */
export default function DojoEditor({ children }: { children?: React.ReactNode }) {
  const params        = useParams<{ slug: string }>();
  const slug          = params?.slug ?? '';
  const { open: openAuth } = useAuthModal();
  const problem       = getProblemBySlug(slug);
  const problemIndex  = getProblemIndex(slug);
  const prevProblem   = PROBLEMS[problemIndex - 1];
  const nextProblem   = PROBLEMS[problemIndex + 1];

  const [leftTab,    setLeftTab]    = useState<LeftTab>('description');
  const [consoleTab, setConsoleTab] = useState<ConsoleTab>('testcase');
  const [mobileTab,  setMobileTab]  = useState<'problem' | 'code' | 'console'>('problem');
  const [code,       setCode]       = useState('');
  const [testInput,  setTestInput]  = useState('');
  const [runState,   setRunState]   = useState<RunState>('idle');
  const [lastAction, setLastAction] = useState<'run' | 'submit'>('run');
  const [stdout,     setStdout]     = useState('');
  const [notes,      setNotes]      = useState('');
  const [submissions, setSubmissions] = useState<{status:string; created_at:string}[]>([]);
  const [cases, setCases] = useState<CaseResult[]>([]);
  const [summary, setSummary] = useState<{ num_passed: number; total: number } | null>(null);

  type RelatedMeta = {
    arch_slug: string | null;
    arch_name: string | null;
    paper_id: number | null;
    paper_title: string | null;
    learn_path: string | null;
    learn_name: string | null;
  };
  const [related, setRelated] = useState<RelatedMeta | null>(null);

  /* load saved state on slug change */
  useEffect(() => {
    if (!problem) return;
    setCode(localStorage.getItem(`code_${slug}`) ?? problem.starter_code);
    setNotes(localStorage.getItem(`notes_${slug}`) ?? '');
    setTestInput(problem.test_input);
    setRunState('idle');
    setStdout('');
    
    apiGet<RelatedMeta>(`/api/dojo/problems/${slug}/related`)
      .then(setRelated).catch(() => {});

    // Fetch prior submissions
    if (isLoggedIn()) {
      apiGet<{ submissions: { problem_id: string; passed: boolean; created_at: string | null }[] }>('/api/dojo/submissions?limit=100')
        .then(data => {
          const rows = (data?.submissions ?? [])
            .filter(s => s.problem_id === slug)
            .map(s => ({
              status: s.passed ? 'accepted' : 'wrong_answer',
              created_at: s.created_at ? new Date(s.created_at).toLocaleString() : '',
            }));
          setSubmissions(rows);
        })
        .catch(() => {});
    }
  }, [slug, problem]);

  /* save code + notes */
  useEffect(() => {
    if (slug && code) localStorage.setItem(`code_${slug}`, code);
  }, [code, slug]);
  useEffect(() => {
    if (slug) localStorage.setItem(`notes_${slug}`, notes);
  }, [notes, slug]);

  /* ── Run / Submit ─────────────────────────────────────────
     Run  → POST /api/dojo/runs            (sync, ungraded - user's own stdin)
     Submit → POST /api/dojo/code-submissions (async - queued to Celery, the
       response is only {task_id, status, poll_url}; the real result has to
       be polled from GET /api/tasks/{id}). Both require `stdin`, not
       `test_input` - the backend's Pydantic models don't have a
       `test_input` field, so sending that name silently drops it. ────── */
  // Async fallback: only used if the backend runs graded submissions via Celery
  // (DOJO_SYNC_GRADING=false). The default path returns the full result inline.
  async function pollTask(taskId: string): Promise<GradeResult> {
    for (let i = 0; i < 40; i++) {
      const task = await apiGet<GradeResult>(`/api/tasks/${taskId}`);
      if (task.status === 'completed' || task.status === 'failed') return task;
      await new Promise(r => setTimeout(r, 1000));
    }
    throw new Error('Timed out waiting for the judge. Please try again.');
  }

  const pendingSubmission = useRef<PendingSubmission | null>(null);
  const busy = useRef(false);

  async function handleRun(submit: boolean) {
    if (!problem) return;
    // The problem page is public; running and grading need an account.
    if (!isLoggedIn()) { openAuth('signin'); return; }
    if (busy.current) return;
    busy.current = true;
    setRunState('running');
    setLastAction(submit ? 'submit' : 'run');
    setConsoleTab('result');
    setStdout('');
    setCases([]);
    setSummary(null);
    try {
      if (submit) {
        const payload = { problem_id: slug, code, stdin: problem.test_input };
        pendingSubmission.current = submissionIdentity(pendingSubmission.current, payload);
        let res = await apiPost<GradeResult>('/api/dojo/code-submissions', payload, SANDBOX_REQUEST_TIMEOUT_MS, pendingSubmission.current.key);
        if (res.task_id) {                       // async fallback → poll
          const task = await pollTask(res.task_id);
          if (task.status === 'failed') { pendingSubmission.current = null; setRunState('error'); setStdout(task.error ?? 'Execution failed'); return; }
          res = task.result ?? task;
        }
        pendingSubmission.current = null;
        if (res.compile_error) { setRunState('error'); setStdout(res.compile_error); return; }
        setCases(res.cases ?? []);
        setSummary({ num_passed: res.num_passed ?? 0, total: res.total ?? (res.cases?.length ?? 0) });
        setRunState(res.passed ? 'passed' : 'failed');
        if (res.passed) {
          setSubmissions(prev => [{ status: 'accepted', created_at: new Date().toLocaleString() }, ...prev]);
        }
      } else {
        const result = await apiPost<GradeResult>('/api/dojo/runs', {
          problem_id: slug, code, stdin: testInput,
        });
        setRunState(result?.passed ? 'passed' : 'failed');
        setStdout(result?.stdout || result?.stderr || '');
      }
    } catch (e: unknown) {
      setRunState('error');
      setStdout(e instanceof Error ? e.message : String(e));
    } finally {
      busy.current = false;
    }
  }

  const latestRun = useRef(handleRun);
  latestRun.current = handleRun;

  const handleEditorMount: OnMount = (editor, monaco) => {
    editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter, () => {
      // Small timeout to avoid state issues if editor is typing
      setTimeout(() => {
        latestRun.current(false);
      }, 0);
    });
    editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyMod.Shift | monaco.KeyCode.Enter, () => {
      setTimeout(() => {
        latestRun.current(true);
      }, 0);
    });
  }

  if (!problem) {
    return (
      <div className="min-h-screen bg-[#211F1C] text-white flex flex-col items-center justify-center gap-4">
        <p className="text-[#BDB7AE]">Problem not found.</p>
        <Link href="/dojo" className="text-[#DC9674] hover:underline text-sm">← Back to Dojo</Link>
      </div>
    );
  }

  /* ── Layout ───────────────────────────────────────────── */
  return (
    <div className="flex flex-col" style={{ height: 'calc(100dvh - 56px)', background: 'var(--bg)', color: '#F3F0EC' }}>
      <details className="shrink-0 px-4 py-2 text-xs text-subtle"><summary className="cursor-pointer">Drafts saved in this browser</summary><p className="mt-1">Code drafts and notes are not synced to your account; clearing browser data removes them, and others using this browser can see them.</p></details>
      {/* TOP BAR */}
      <div style={{
        minHeight: 44, display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', justifyContent: 'space-between',
        padding: '6px 16px', borderBottom: '1px solid #2D2B28', flexShrink: 0,
      }}>
        <div className="flex items-center gap-2">
          <Link href="/dojo" style={{ color: '#BDB7AE', display: 'flex', alignItems: 'center', gap: 4, fontSize: 12 }}>
            <Icon name="arrow-left" size={14} /> Problem List
          </Link>
          <span style={{ color: '#45413A', fontSize: 12 }}>|</span>
          <div className="flex items-center gap-1">
            {prevProblem ? (
              <Link href={`/dojo/${prevProblem.slug}`} aria-label="Previous problem" className="inline-flex min-h-10 min-w-10 items-center justify-center" style={{ color: '#BDB7AE', padding: '2px 6px' }}>
                <Icon name="chevron-left" size={14} />
              </Link>
            ) : (
              <span style={{ color: '#3B3833', padding: '2px 6px' }}><Icon name="chevron-left" size={14} /></span>
            )}
            {nextProblem ? (
              <Link href={`/dojo/${nextProblem.slug}`} aria-label="Next problem" className="inline-flex min-h-10 min-w-10 items-center justify-center" style={{ color: '#BDB7AE', padding: '2px 6px' }}>
                <Icon name="chevron-right" size={14} />
              </Link>
            ) : (
              <span style={{ color: '#3B3833', padding: '2px 6px' }}><Icon name="chevron-right" size={14} /></span>
            )}
          </div>
        </div>
        <div className="flex items-center gap-3">
          <Timer />
          <button
            onClick={() => handleRun(false)}
            disabled={runState === 'running'}
            style={{
              display: 'flex', alignItems: 'center', gap: 5,
              background: '#2D2B28', border: '1px solid #45413A',
              borderRadius: 7, padding: '8px 12px', fontSize: 14, minHeight: 40, color: '#E4DDD4', cursor: 'pointer',
            }}
          >
            {runState === 'running' && lastAction === 'run' ? <LoadingDots /> : <><Icon name="play" size={13} /> Run</>}
          </button>
          <button
            onClick={() => handleRun(true)}
            disabled={runState === 'running'}
            style={{
              display: 'flex', alignItems: 'center', gap: 5,
              background: '#DC9674', border: 'none',
              borderRadius: 7, padding: '8px 12px', fontSize: 14, minHeight: 40, fontWeight: 600, color: '#000000', cursor: 'pointer',
            }}
          >
            {runState === 'running' && lastAction === 'submit' ? <LoadingDots /> : <>Submit</>}
          </button>
        </div>
      </div>

      {/* MOBILE TAB SWITCHER (<768px) */}
      <div className="md:hidden flex border-b border-[#2D2B28] bg-[#211F1C] shrink-0" data-testid="mobile-tab-switcher">
        {(
          [
            { id: 'problem', label: 'Problem' },
            { id: 'code', label: 'Code' },
            { id: 'console', label: 'Console' },
          ] as const
        ).map(tab => (
          <button
            key={tab.id}
            onClick={() => setMobileTab(tab.id)} aria-pressed={mobileTab === tab.id}
            className="flex-1 min-h-11 py-2.5 text-sm font-semibold transition-colors cursor-pointer"
            style={{
              color: mobileTab === tab.id ? '#DC9674' : '#BDB7AE',
              borderBottom: mobileTab === tab.id ? '2px solid #DC9674' : '2px solid transparent',
              background: 'none',
            }}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* MAIN PANELS */}
      <div className="flex flex-col md:flex-row flex-1 overflow-hidden">
        {/* LEFT PANEL — problem description */}
        <div
          className={`w-full md:w-[38%] md:min-w-[300px] ${mobileTab === 'problem' ? 'flex' : 'hidden'} md:flex flex-col overflow-hidden`}
          style={{ borderRight: '1px solid #2D2B28' }}
        >
          {/* tabs */}
          <div style={{
            display: 'flex', borderBottom: '1px solid #2D2B28',
            padding: '0 16px', flexShrink: 0, gap: 2,
          }}>
            {(['description', 'submissions', 'notes'] as LeftTab[]).map(t => (
              <button
                key={t}
                onClick={() => setLeftTab(t)}
                className="capitalize transition-colors"
                style={{
                  padding: '0 12px 10px',
                  fontSize: 13,
                  color: leftTab === t ? '#DC9674' : '#BDB7AE',
                  borderBottom: leftTab === t ? '2px solid #DC9674' : '2px solid transparent',
                  background: 'none',
                  cursor: 'pointer',
                }}
                onMouseEnter={e => { if (leftTab !== t) e.currentTarget.style.color = '#BDB7AE'; }}
                onMouseLeave={e => { if (leftTab !== t) e.currentTarget.style.color = '#BDB7AE'; }}
              >
                {t}
              </button>
            ))}
            {/* locked solution tab */}
            <button
              style={{
                padding: '0 12px 10px',
                fontSize: 13,
                color: '#BDB7AE',
                borderBottom: '2px solid transparent',
                background: 'none',
                cursor: 'default',
                display: 'flex',
                alignItems: 'center',
                gap: 5,
                paddingBottom: 10,
              }}
            >
              Solution 
            </button>
          </div>

          {/* tab content */}
          <div className="flex-1 overflow-y-auto" style={{ scrollbarWidth: 'thin', scrollbarColor: '#45413A transparent' }}>

            {/* DESCRIPTION */}
            {leftTab === 'description' && (
              <div className="p-6">
                <h1 style={{ fontSize: 19, fontWeight: 700, color: 'var(--text)' }}>{problem.title}</h1>

                <div className="flex flex-wrap gap-2 mt-3">
                  {problem.topics.map(t => (
                    <span
                      key={t}
                      style={{
                        background: '#2D2B28', color: '#DC9674',
                        fontSize: 11, padding: '4px 8px', borderRadius: 3,
                      }}
                    >{t}</span>
                  ))}
                </div>

                <hr style={{ borderColor: '#2D2B28', margin: '16px 0' }} />

                {children ? (
                  <div className="mdx-content text-sm leading-[1.85] text-[#BDB7AE]">
                    {children}
                  </div>
                ) : (
                  <p style={{ fontSize: 15, color: '#BDB7AE', lineHeight: 1.75, whiteSpace: 'pre-line' }}>
                    {problem.description}
                  </p>
                )}

                {problem.examples.map((ex, i) => (
                  <div key={i} className="mt-5">
                    <p style={{ fontSize: 11, fontWeight: 600, color: '#BDB7AE', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 8 }}>
                      Example {i + 1}
                    </p>
                    <div
                      className="space-y-1"
                      style={{ background: '#211F1C', borderRadius: 4, padding: 16, fontFamily: 'JetBrains Mono, monospace', fontSize: 12 }}
                    >
                      <div>
                        <span style={{ color: '#7DB37D' }}>Input: </span>
                        <span style={{ color: '#F0EDE6' }}>{ex.input}</span>
                      </div>
                      <div>
                        <span style={{ color: '#DC9674' }}>Output: </span>
                        <span style={{ color: '#F0EDE6' }}>{ex.output}</span>
                      </div>
                      {ex.explanation && (
                        <div style={{ color: '#BDB7AE', marginTop: 4 }}># {ex.explanation}</div>
                      )}
                    </div>
                  </div>
                ))}

                {problem.constraints.length > 0 && (
                <div
                  style={{
                    marginTop: 20, background: '#211F1C',
                    border: '1px solid #45413A', borderRadius: 4, padding: 16,
                  }}
                >
                  <p style={{ fontSize: 9, fontWeight: 700, letterSpacing: '0.12em', color: '#DC9674', textTransform: 'uppercase', marginBottom: 12 }}>
                    Constraints
                  </p>
                  <ul className="space-y-2">
                    {problem.constraints.map((c, i) => (
                      <li key={i} className="flex items-start gap-2" style={{ fontSize: 12, color: '#BDB7AE' }}>
                        <span style={{ color: '#BDB7AE', marginTop: 2 }}>•</span>
                        {c}
                      </li>
                    ))}
                  </ul>
                </div>
                )}

                {problem.hints.length > 0 && (
                  <div
                    style={{
                      marginTop: 16, border: '1px solid #45413A',
                      borderRadius: 4, padding: 16,
                    }}
                  >
                    <p style={{ fontSize: 10, fontWeight: 600, color: '#BDB7AE', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 10 }}>
                      Hints
                    </p>
                    {problem.hints.map((h, i) => (
                      <p key={i} style={{ fontSize: 12, color: '#BDB7AE', marginTop: 6 }}>{h}</p>
                    ))}
                  </div>
                )}

                {/* RELATED */}
                {(() => {
                  const r = related;
                  const s = SLUG_META[slug] ?? {};
                  const archSlug = r?.arch_slug ?? s.archSlug;
                  const archName = r?.arch_name ?? s.archName;
                  // The seed names the paper a problem implements. The backend's semantic guess and the
                  // static map above only fill in for problems that cite no paper.
                  const cited = problem.paper_ref !== null;
                  const paperSlug = problem.paper_slug
                    ? `/papers/${problem.paper_slug}`
                    : cited ? null : (r?.paper_id ? `/papers/${r.paper_id}` : (s.paperSlug ? `/papers/${s.paperSlug}` : null));
                  const paperTitle = cited ? problem.paper_ref : (r?.paper_title ?? s.paperTitle);
                  const learnPath = r?.learn_path ?? s.learnPath;
                  const learnName = r?.learn_name ?? s.learnName;
                  return (archSlug || paperSlug || cited || learnPath) ? (
                    <div style={{ marginTop: 20, border: '1px solid #45413A', borderRadius: 4, padding: 16 }}>
                      <p style={{ fontSize: 10, fontWeight: 700, letterSpacing: '0.12em', color: '#DC9674', textTransform: 'uppercase', marginBottom: 12 }}>
                        Related
                      </p>
                      <div className="space-y-2">
                        {learnPath && (
                          <Link href={learnPath}
                            style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: '#BDB7AE', textDecoration: 'none' }}
                            onMouseEnter={e => (e.currentTarget.style.color = '#F3F0EC')}
                            onMouseLeave={e => (e.currentTarget.style.color = '#BDB7AE')}
                          >
                            <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#DC9674', flexShrink: 0 }} />
                            Learn: {learnName}
                          </Link>
                        )}
                        {archSlug && (
                          <Link href={`/architectures/${archSlug}`}
                            style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: '#BDB7AE', textDecoration: 'none' }}
                            onMouseEnter={e => (e.currentTarget.style.color = '#F3F0EC')}
                            onMouseLeave={e => (e.currentTarget.style.color = '#BDB7AE')}
                          >
                            <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#DC9674', flexShrink: 0 }} />
                            Architecture: {archName}
                          </Link>
                        )}
                        {paperSlug && (
                          <Link href={paperSlug}
                            style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: '#BDB7AE', textDecoration: 'none' }}
                            onMouseEnter={e => (e.currentTarget.style.color = '#F3F0EC')}
                            onMouseLeave={e => (e.currentTarget.style.color = '#BDB7AE')}
                          >
                            <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#C1844E', flexShrink: 0 }} />
                            Paper: {paperTitle}
                          </Link>
                        )}
                        {cited && !paperSlug && (
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: '#BDB7AE' }}>
                            <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#C1844E', flexShrink: 0 }} />
                            Source: {paperTitle}
                          </div>
                        )}
                      </div>
                    </div>
                  ) : null;
                })()}

                <div style={{ marginTop: 16 }}>
                  <DiffBadge d={problem.difficulty} />
                  {problem.acceptance !== 'n/a' && (
                    <span style={{ marginLeft: 8, fontSize: 11, color: '#BDB7AE' }}>
                      {problem.acceptance} acceptance
                    </span>
                  )}
                </div>
              </div>
            )}

            {/* SUBMISSIONS */}
            {leftTab === 'submissions' && (
              <div className="p-6">
                <p style={{ fontSize: 12, fontWeight: 600, color: '#BDB7AE', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 12 }}>
                  Your Submissions
                </p>
                {submissions.length === 0 ? (
                  <p style={{ fontSize: 13, color: '#BDB7AE' }}>No submissions yet.</p>
                ) : (
                  <div className="space-y-2">
                    {submissions.map((s, i) => (
                      <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 10, background: '#282622', borderRadius: 3, padding: '8px 12px' }}>
                        {s.status === 'accepted' ? (
                          <Icon name="check" size={14} style={{ color: '#7DB37D', flexShrink: 0 }} />
                        ) : (
                          <Icon name="x" size={14} style={{ color: '#CF6F66', flexShrink: 0 }} />
                        )}
                        <span style={{ fontSize: 12, color: s.status === 'accepted' ? '#7DB37D' : '#CF6F66', fontWeight: 600, textTransform: 'capitalize', flexShrink: 0 }}>
                          {s.status.replace('_', ' ')}
                        </span>
                        <span style={{ fontSize: 11, color: '#BDB7AE', marginLeft: 'auto' }}>{s.created_at}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* NOTES */}
            {leftTab === 'notes' && (
              <div className="p-6 h-full flex flex-col">
                <p style={{ fontSize: 12, fontWeight: 600, color: '#BDB7AE', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 12 }}>
                  Your Notes
                </p>
                <textarea
                  value={notes}
                  onChange={e => setNotes(e.target.value)}
                  placeholder="Jot down your approach, edge cases, or key insights…"
                  style={{
                    flex: 1,
                    background: '#282622', border: '1px solid #45413A', borderRadius: 4,
                    color: '#E4DDD4', fontSize: 13, lineHeight: 1.7,
                    padding: 12, resize: 'none', outline: 'none', fontFamily: 'inherit',
                    scrollbarWidth: 'thin', scrollbarColor: '#45413A transparent',
                  }}
                />
              </div>
            )}
          </div>
        </div>

        {/* RIGHT PANEL — editor + console */}
        <div className={`flex-1 ${mobileTab === 'problem' ? 'hidden' : 'flex'} md:flex flex-col overflow-hidden`}>
          {/* Editor sub-block (Toolbar + Monaco) */}
          <div className={`flex-1 ${mobileTab === 'code' ? 'flex' : 'hidden'} md:flex flex-col overflow-hidden`}>
            {/* Editor toolbar */}
            <div style={{
              display: 'flex', alignItems: 'center', justifyContent: 'space-between',
              padding: '0 12px', height: 36, borderBottom: '1px solid #2D2B28', flexShrink: 0,
            }}>
              <span style={{ fontSize: 11, color: '#BDB7AE', fontFamily: 'monospace' }}>Python 3</span>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => { if (problem) setCode(problem.starter_code); }}
                  style={{ background: 'none', border: 'none', color: '#BDB7AE', cursor: 'pointer', padding: '2px 6px', fontSize: 11, display: 'flex', alignItems: 'center', gap: 4 }}
                  title="Reset to starter"
                >
                  <Icon name="rotate" size={12} /> Reset
                </button>
                <button
                  onClick={() => navigator.clipboard.writeText(code)}
                  style={{ background: 'none', border: 'none', color: '#BDB7AE', cursor: 'pointer', padding: '2px 6px', fontSize: 11, display: 'flex', alignItems: 'center', gap: 4 }}
                  title="Copy code"
                >
                  <Icon name="copy" size={12} /> Copy
                </button>
              </div>
            </div>

            {/* Monaco editor */}
            <div style={{ flex: 1, overflow: 'hidden' }}>
              <MonacoEditor
                language="python"
                theme="vs-dark"
                value={code}
                onChange={v => setCode(v ?? '')}
                options={{
                  fontSize: 13,
                  fontFamily: 'JetBrains Mono, monospace',
                  minimap: { enabled: false },
                  scrollBeyondLastLine: false,
                  lineNumbers: 'on',
                  tabSize: 4,
                  wordWrap: 'on',
                  automaticLayout: true,
                }}
                onMount={handleEditorMount}
              />
            </div>
          </div>

          <WorkspaceTutor key={slug} slug={slug} code={code} error={runState === 'error' ? stdout : runState} />
          {/* Console panel */}
          <div
            className={`h-full md:h-[220px] ${mobileTab === 'console' ? 'flex' : 'hidden'} md:flex flex-col shrink-0`}
            style={{ borderTop: '1px solid #2D2B28' }}
          >
            {/* Console tabs */}
            <div style={{ display: 'flex', borderBottom: '1px solid #2D2B28', padding: '0 12px', flexShrink: 0 }}>
              {(['testcase', 'result'] as ConsoleTab[]).map(t => (
                <button key={t} onClick={() => setConsoleTab(t)}
                  style={{
                    padding: '6px 12px 8px', fontSize: 12, background: 'none',
                    color: consoleTab === t ? '#DC9674' : '#BDB7AE',
                    borderBottom: consoleTab === t ? '2px solid #DC9674' : '2px solid transparent',
                    cursor: 'pointer', textTransform: 'capitalize',
                  }}>
                  {t === 'testcase' ? 'Test Case' : 'Result'}
                </button>
              ))}
            </div>

            <div style={{ flex: 1, overflow: 'auto', padding: 12, scrollbarWidth: 'thin', scrollbarColor: '#45413A transparent' }}>
              <AnimatePresence mode="wait">
              {consoleTab === 'testcase' && (
                <motion.div
                  key="testcase"
                  initial={{ opacity: 0, y: 5 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -5 }}
                  transition={{ duration: 0.15 }}
                >
                  <p style={{ fontSize: 10, fontWeight: 600, color: '#BDB7AE', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 8 }}>stdin</p>
                  <textarea
                    value={testInput}
                    onChange={e => setTestInput(e.target.value)}
                    style={{
                      width: '100%', background: '#282622', border: '1px solid #45413A',
                      borderRadius: 3, color: '#E4DDD4', fontSize: 12,
                      fontFamily: 'JetBrains Mono, monospace', padding: 8, resize: 'none',
                      outline: 'none', height: 120, scrollbarWidth: 'thin',
                    }}
                  />
                </motion.div>
              )}

              {consoleTab === 'result' && (
                <motion.div
                  key="result"
                  initial={{ opacity: 0, y: 5 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -5 }}
                  transition={{ duration: 0.15 }}
                >
                  {runState === 'idle' && (
                    <p style={{ fontSize: 13, color: '#BDB7AE' }}>Run your code to see results here.</p>
                  )}
                  {runState === 'running' && (
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#DC9674' }}>
                      <Spinner size={14} />
                      <span style={{ fontSize: 13 }}>Running…</span>
                    </div>
                  )}
                  {(runState === 'passed' || runState === 'failed' || runState === 'error') && (
                    <div className="relative">
                      <AnimatePresence>
                        {runState === 'passed' && (
                          <motion.div
                            className="pointer-events-none absolute inset-0 border-2 border-[#7DB37D] rounded-lg"
                            initial={{ scale: 0.85, opacity: 0.8 }}
                            animate={{ scale: 1.35, opacity: 0 }}
                            exit={{ opacity: 0 }}
                            transition={{ duration: 0.55, ease: 'easeOut' }}
                          />
                        )}
                      </AnimatePresence>
                      <motion.div
                        animate={(runState === 'failed' || runState === 'error') ? { x: [-5, 5, -5, 5, -3, 3, 0] } : {}}
                        transition={{ duration: 0.35, ease: 'easeInOut' }}
                      >
                        <motion.div
                          initial={runState === 'passed' ? { scale: 0.98, opacity: 0 } : { opacity: 0 }}
                          animate={runState === 'passed' ? { scale: 1, opacity: 1 } : { opacity: 1 }}
                          transition={{ type: 'spring', stiffness: 200, damping: 20 }}
                        >
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 10 }}>
                        {runState === 'passed' && <><Icon name="check" size={16} style={{ color: '#7DB37D' }} /><span style={{ fontSize: 13, fontWeight: 600, color: '#7DB37D' }}>{lastAction === 'submit' ? 'Accepted' : 'Ran Successfully'}</span></>}
                        {runState === 'failed' && <><Icon name="x" size={16} style={{ color: '#CF6F66' }} /><span style={{ fontSize: 13, fontWeight: 600, color: '#CF6F66' }}>{lastAction === 'submit' ? 'Wrong Answer' : 'Ran with Errors'}</span></>}
                        {runState === 'error' && <><Icon name="x" size={16} style={{ color: '#D2A64A' }} /><span style={{ fontSize: 13, fontWeight: 600, color: '#D2A64A' }}>Runtime Error</span></>}
                      </div>
                      {lastAction === 'submit' && cases.length > 0 ? (
                        <CaseResults cases={cases} numPassed={summary?.num_passed ?? 0} total={summary?.total ?? cases.length} />
                      ) : stdout ? (
                        <div>
                          <p style={{ fontSize: 10, fontWeight: 600, color: '#BDB7AE', textTransform: 'uppercase', letterSpacing: '0.08em', marginBottom: 6 }}>Output</p>
                          <pre style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: 12, color: runState === 'passed' ? '#7DB37D' : '#CF6F66', whiteSpace: 'pre-wrap' }}>{stdout}</pre>
                        </div>
                      ) : null}
                        </motion.div>
                      </motion.div>
                    </div>
                  )}
                </motion.div>
              )}
              </AnimatePresence>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
