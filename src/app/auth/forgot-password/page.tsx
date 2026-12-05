'use client';

import { useState, type FormEvent } from 'react';
import Link from 'next/link';
import { apiPost } from '@/lib/api';

export default function ForgotPasswordPage() {
  const [email, setEmail] = useState('');
  const [sent, setSent] = useState(false);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      await apiPost('/api/auth/forgot-password', { email });
      setSent(true);
    } catch (err: unknown) {
      setError((err as Error).message || 'Something went wrong');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#24221F] px-4">
      <div className="w-full max-w-[420px] rounded-2xl border border-[#383530] bg-[#262421] p-8">
        <Link href="/" className="mb-6 flex items-center gap-2 text-sm text-[#787269] hover:text-white transition-colors">
          ← Back
        </Link>

        <h1 className="text-xl font-bold text-white">Reset your password</h1>
        <p className="mt-1 text-sm text-[#787269]">
          Enter your email and we&apos;ll send a reset link if your account exists.
        </p>

        {sent ? (
          <div className="mt-6 rounded-lg border border-[#7DB37D]/20 bg-[#7DB37D]/10 p-4 text-sm text-[#7DB37D]">
            Check your inbox. A reset link is on its way. It expires in 30 minutes.
          </div>
        ) : (
          <form onSubmit={submit} className="mt-6 flex flex-col gap-3">
            <input
              type="email"
              placeholder="you@example.com"
              value={email}
              onChange={e => setEmail(e.target.value)}
              required
              className="w-full rounded-lg border border-[#383530] bg-[#24221F] px-3 py-2.5 text-sm text-white placeholder:text-[#787269] outline-none focus:border-[#D4825E] transition-colors"
            />
            {error && (
              <div className="rounded border border-[#CF6F66]/20 bg-[#CF6F66]/10 p-2 text-xs text-[#CF6F66]">{error}</div>
            )}
            <button
              type="submit"
              disabled={loading}
              className="mt-2 w-full rounded-lg bg-[#D4825E] py-2.5 text-sm font-semibold text-black transition-colors hover:bg-[#E8A98C] disabled:opacity-50"
            >
              {loading ? 'Sending...' : 'Send reset link'}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}
