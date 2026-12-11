'use client';

import { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { apiGet, apiPost, SANDBOX_REQUEST_TIMEOUT_MS } from '@/lib/api';

type Part = {
  id: number; title: string; description_md: string; paper_section_md?: string;
  starter_code: string; user_passed: boolean; is_locked: boolean;
};
type PaperChallenge = { id: number; title: string; description?: string; parts: Part[] };
type Execution = { passed: boolean; stdout?: string; stderr?: string; xp_earned?: number };

function PartEditor({ paperId, challengeId, part, onPassed }: {
  paperId: string; challengeId: number; part: Part; onPassed: () => void;
}) {
  const draftKey = `paper-challenge:${paperId}:${challengeId}:${part.id}`;
  const [code, setCode] = useState(part.starter_code);
  const [ready, setReady] = useState(false);
  const [draftError, setDraftError] = useState('');
  const busy = useRef(false);
  useEffect(() => {
    // Browser-only draft hydration must happen after mount.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    try { setCode(localStorage.getItem(draftKey) ?? part.starter_code); } catch { setDraftError('Draft storage unavailable.'); }
    setReady(true);
  }, [draftKey, part.starter_code]);
  function updateCode(value: string) {
    setCode(value);
    try { localStorage.setItem(draftKey, value); } catch { setDraftError('Draft could not be saved.'); }
  }
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<Execution | null>(null);
  const [error, setError] = useState('');

  const run = async () => {
    if (busy.current || !ready || part.is_locked) return;
    busy.current = true;
    setRunning(true);
    setError('');
    setResult(null);
    try {
      const response = await apiPost<Execution>(
        `/api/papers/${paperId}/challenges/${challengeId}/parts/${part.id}/executions`,
        { code }, SANDBOX_REQUEST_TIMEOUT_MS,
      );
      if (typeof response?.passed !== 'boolean') throw new Error('The grader returned an invalid response. Please retry.');
      setResult(response);
      if (response.passed) onPassed();
    } catch (err) {
      setError((err as Error).message || 'Unable to run this exercise. Please retry.');
    } finally {
      busy.current = false;
      setRunning(false);
    }
  };

  return (
    <section aria-label={part.title} className="mt-5 rounded-xl border border-[#45413A] bg-[#282622] p-5">
      <h3 className="font-semibold text-white">{part.title}</h3>
      <div className="prose prose-invert mt-3 max-w-none text-sm text-[#BDB7AE]">
        <ReactMarkdown remarkPlugins={[remarkGfm]}>{part.description_md}</ReactMarkdown>
        {part.paper_section_md && <ReactMarkdown remarkPlugins={[remarkGfm]}>{part.paper_section_md}</ReactMarkdown>}
      </div>
      <label className="mt-4 block text-xs text-[#BDB7AE]" htmlFor={`part-code-${part.id}`}>Your solution</label>
      <textarea id={`part-code-${part.id}`} value={code} onChange={e => updateCode(e.target.value)} spellCheck={false}
        disabled={!ready || running || part.is_locked}
        className="mt-2 min-h-60 w-full rounded-lg border border-[#45413A] bg-[#211F1C] p-3 font-mono text-sm text-white focus:border-[#DC9674] focus:outline-none" />
      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[#BDB7AE]"><span>{new TextEncoder().encode(code).length} / 10000 bytes · Draft stored in this browser</span><button type="button" disabled={!ready || running} onClick={() => { if (window.confirm('Reset this draft?')) updateCode(part.starter_code); }} className="underline">Reset draft</button></div>
      {draftError && <p role="status" className="text-xs text-[#D2A64A]">{draftError}</p>}
      <button type="button" onClick={run} disabled={!ready || running || part.is_locked || !code.trim() || new TextEncoder().encode(code).length > 10000}
        className="mt-3 rounded-lg bg-[#DC9674] px-4 py-2 text-sm font-semibold text-black disabled:opacity-50">
        {running ? 'Checking solution…' : 'Run checks'}
      </button>
      {error && <p role="alert" className="mt-3 text-sm text-[#CF6F66]">{error}</p>}
      {result && <div role="status" className={'mt-4 text-sm ' + (result.passed ? 'text-[#7DB37D]' : 'text-[#D2A64A]')}>
        <p>{result.passed ? 'All checks passed.' : 'Some checks failed. Review the output and try again.'}
          {result.xp_earned ? ` +${result.xp_earned} XP` : ''}</p>
        {(result.stdout || result.stderr) && <pre className="mt-2 overflow-x-auto whitespace-pre-wrap text-xs">{[result.stdout, result.stderr].filter(Boolean).join('\n')}</pre>}
      </div>}
    </section>
  );
}

export function PaperChallenges({ paperId }: { paperId: string }) {
  const [challenges, setChallenges] = useState<PaperChallenge[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);
  const [selectedId, setSelectedId] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setLoading(true);
    setError('');
    apiGet<PaperChallenge[]>(`/api/papers/${paperId}/challenges`).then(data => {
      if (!Array.isArray(data) || !data.every(c => typeof c.id === 'number' && typeof c.title === 'string' &&
        Array.isArray(c.parts) && c.parts.every(p => typeof p.id === 'number' && typeof p.title === 'string' &&
          typeof p.starter_code === 'string' && typeof p.description_md === 'string'))) {
        throw new Error('The exercise list could not be read. Please retry.');
      }
      if (!cancelled) setChallenges(data);
    }).catch(err => { if (!cancelled) setError(err.message || 'Unable to load exercises.'); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [paperId, revision]);

  const totalParts = challenges.reduce((n, c) => n + c.parts.length, 0);
  const completedParts = challenges.reduce((n, c) => n + c.parts.filter(p => p.user_passed).length, 0);
  const selectedChallenge = challenges.find(c => c.parts.some(p => p.id === selectedId));
  const selectedPart = selectedChallenge?.parts.find(p => p.id === selectedId);

  return (
    <div className="max-w-3xl">
      <p className="mb-4 text-sm text-[#BDB7AE]">Published exercises for this paper. Passing a part unlocks its next step.</p>
      {totalParts > 0 && <div className="mb-4 text-sm"><label htmlFor="paper-challenge-progress">{completedParts} of {totalParts} parts completed</label><progress id="paper-challenge-progress" value={completedParts} max={totalParts} className="mt-2 block w-full accent-[#DC9674]" /></div>}
      {loading && <p role="status" className="text-sm text-[#8D877C]">Loading paper exercises…</p>}
      {error && <div role="alert" className="rounded-xl border border-[#CF6F66]/30 p-4 text-sm text-[#CF6F66]">
        {error}<button type="button" onClick={() => setRevision(n => n + 1)} className="ml-3 underline">Retry exercises</button>
      </div>}
      {!loading && !error && challenges.length === 0 && <div className="rounded-xl border border-[#45413A] bg-[#282622] p-5 text-sm text-[#BDB7AE]">
        <h3 className="font-semibold text-white">No exercises published for this paper yet</h3>
        <p className="mt-2">You can explore the extracted architecture and code, or practice separately in the Dojo.</p>
        <Link href="/dojo" className="mt-3 inline-block text-[#DC9674] underline">Browse general Dojo practice</Link>
      </div>}
      {!error && challenges.map(challenge => <section key={challenge.id} className="mt-4">
        <h2 className="font-semibold text-white">{challenge.title}</h2>
        {challenge.description && <p className="mt-1 text-sm text-[#BDB7AE]">{challenge.description}</p>}
        <div className="mt-3 flex flex-wrap gap-2">{challenge.parts.map(part => (
          <button type="button" key={part.id} disabled={part.is_locked || loading} onClick={() => setSelectedId(part.id)}
            aria-pressed={selectedId === part.id}
            className="rounded-lg border border-[#45413A] px-3 py-2 text-sm text-[#BDB7AE] hover:border-[#DC9674] disabled:opacity-50">
            {part.title} {part.is_locked ? '(locked)' : part.user_passed ? '(passed)' : ''}
          </button>
        ))}</div>
      </section>)}
      {selectedPart && selectedChallenge && !error && <PartEditor key={selectedPart.id} paperId={paperId}
        challengeId={selectedChallenge.id} part={selectedPart} onPassed={() => setRevision(n => n + 1)} />}
    </div>
  );
}
