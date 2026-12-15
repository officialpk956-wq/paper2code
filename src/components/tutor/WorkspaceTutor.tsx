'use client';

import { useState } from 'react';
import { apiPost } from '@/lib/api';

export default function WorkspaceTutor({ slug, code, error }: { slug: string; code: string; error: string }) {
  const [session, setSession] = useState<string | null>(null);
  const [level, setLevel] = useState(1);
  const [answer, setAnswer] = useState('');
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState('');
  async function ask(mode: 'debug' | 'math') {
    setBusy(true);
    setFailure('');
    try {
      const result = await apiPost<{ answer: string; session_id: string }>('/api/tutor/messages', {
        session_id: session, context_type: 'dojo',
        context_data: { problem_slug: slug, code: code.slice(0, 4000), error: error.slice(0, 1000), mode, hint_level: level },
        query: mode === 'debug' ? 'Help me debug my current attempt without giving the solution.' : 'Explain the mathematics behind this problem.',
      }, 60000);
      setAnswer(result.answer);
      setSession(result.session_id);
      if (mode === 'debug') setLevel(previous => Math.min(3, previous + 1));
    } catch (err) {
      setFailure(err instanceof Error ? err.message : 'Tutor unavailable');
    } finally {
      setBusy(false);
    }
  }
  return <details className="border-t border-neutral-700 p-3 text-sm">
    <summary className="cursor-pointer font-semibold">AI learning assistant</summary>
    <p className="my-2 text-neutral-400">Your current code and result will be shared with the AI tutor when you request help.</p>
    <div className="flex flex-wrap gap-2">
      <button type="button" disabled={busy} onClick={() => ask('debug')} className="rounded border px-3 py-1">Get hint {level}/3</button>
      <button type="button" disabled={busy} onClick={() => ask('math')} className="rounded border px-3 py-1">Explain mathematics</button>
    </div>
    <div role="status" aria-live="polite" className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap">{busy ? 'Thinking…' : failure || answer}</div>
  </details>;
}

