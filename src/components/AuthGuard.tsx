'use client';

import { useEffect, useState, FormEvent } from 'react';
import { useRouter, usePathname } from 'next/navigation';
import { useAuthModal } from './AuthModalContext';
import { useAuthActions } from './useAuthActions';
import { MfaChallenge } from './MfaChallenge';
import { Spinner } from '@/components/ui/Spinner';

// Only the interactive tools stay behind sign-in; catalog, lesson and problem
// pages are public (their Run/Submit/upload actions check login themselves).
// '/papers/' covers the per-user workspace and /implement, not the /papers list
// or MDX paper pages, which render without a guard.
const isGatedRoute = (p: string) => {
  return p.startsWith('/architectures/compare') ||
         p.startsWith('/extract-code') ||
         p.startsWith('/labs') ||
         p.startsWith('/papers/');
};

const inp ='w-full bg-[#262421] border border-[#383530] rounded-lg px-3 py-2.5 text-sm text-white placeholder:text-[#787269] outline-none focus:border-[#D4825E] transition-colors';

export function AuthGuard({ children }: { children: React.ReactNode }) {
  const { user, hydrated, signIn } = useAuthModal();
  const { loginWithPassword, signupWithPassword, loginWithGoogle, mfaChallenge, verifyMfa, cancelMfa } = useAuthActions();
  const router = useRouter();
  const pathname = usePathname();
  const loggedIn = !!user;

  const [tab, setTab] = useState<'signin'|'signup'>('signin');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [username, setUsername] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const gated = isGatedRoute(pathname || '');

  useEffect(() => {
    if (hydrated && !loggedIn && gated) {
      sessionStorage.setItem('auth_intended_path', pathname);
    }
  }, [hydrated, loggedIn, gated, pathname]);

  const redirectAfterAuth = () => {
    const intended = sessionStorage.getItem('auth_intended_path');
    sessionStorage.removeItem('auth_intended_path');
    if (intended && intended !== pathname) {
      router.push(intended);
    }
  };

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      if (tab === 'signup') {
        const u = await signupWithPassword(username, email, password);
        if (u) { signIn(u); redirectAfterAuth(); }
      } else {
        const u = await loginWithPassword(email, password);
        if (u) { signIn(u); redirectAfterAuth(); }
      }
    } catch (err: unknown) {
      setError((err as Error).message || 'Authentication failed');
    } finally {
      setLoading(false);
    }
  };

  const handleGoogleSignIn = async () => {
    try {
      setLoading(true);
      setError('');
      const u = await loginWithGoogle();
      signIn(u);
      redirectAfterAuth();
    } catch (err: unknown) {
      const msg = (err as { message?: string; code?: string }).message || 'Google sign-in failed';
      if ((err as { code?: string }).code !== 'auth/popup-closed-by-user') setError(msg);
    } finally {
      setLoading(false);
    }
  };

  if (!hydrated) {
    return (
      <div className="flex min-h-[50vh] items-center justify-center">
        <Spinner className="h-6 w-6 text-[#D4825E]" />
      </div>
    );
  }

  if (gated && !loggedIn) {
    return (
      <div className="mx-auto mt-24 w-full max-w-[420px] rounded-2xl border border-[#383530] bg-[#262421] p-8 relative">
        <div className="text-center mb-6">
          <h2 className="text-xl font-bold text-white mb-2">Sign in to continue</h2>
          <p className="text-sm text-[#B3AEA8]">You need an account to access this section.</p>
        </div>
        {mfaChallenge ? <MfaChallenge verify={async code => { signIn(await verifyMfa(code)); redirectAfterAuth(); }} cancel={cancelMfa} /> : <>
        <div className="mb-6 flex items-center gap-2">
          {(['signin', 'signup'] as const).map(t => (
            <button key={t} type="button" onClick={() => setTab(t)}
              className={'rounded px-4 py-1.5 text-sm transition-colors ' +
                (tab === t ? 'bg-[#D4825E] font-semibold text-black' : 'text-[#B3AEA8] hover:text-white')}>
              {t === 'signin' ? 'Sign In' : 'Sign Up'}
            </button>
          ))}
        </div>
        <form onSubmit={submit} className="flex flex-col gap-3">
          {tab === 'signup' && (
            <input className={inp} placeholder="Username" value={username}
              onChange={e => setUsername(e.target.value)} autoComplete="username" />
          )}
          <input className={inp} placeholder="Email" type="email" value={email}
            onChange={e => setEmail(e.target.value)} autoComplete="email" />
          <input className={inp} placeholder="Password" type="password" value={password}
            onChange={e => setPassword(e.target.value)}
            minLength={tab === 'signup' ? 10 : undefined}
            autoComplete={tab === 'signup' ? 'new-password' : 'current-password'} />
          {tab === 'signup' && (
            <div className="text-[11px] text-[#787269] -mt-1.5">At least 10 characters</div>
          )}
          {tab === 'signin' && (
            <div className="flex justify-end">
              <a href="/auth/forgot-password" className="text-xs text-[#B3AEA8] transition-colors hover:text-[#D4825E]">
                Forgot password?
              </a>
            </div>
          )}
          {error && <div className="text-xs text-[#CF6F66] bg-[#CF6F66]/10 border border-[#CF6F66]/20 p-2 rounded">{error}</div>}
          <button type="submit" disabled={loading}
            className="mt-4 w-full rounded-lg bg-[#D4825E] py-2.5 font-semibold text-black transition-colors hover:bg-[#E8A98C] disabled:opacity-50">
            {loading ? 'Processing...' : (tab === 'signin' ? 'Sign In' : 'Create Account')}
          </button>
        </form>
        <div className="mt-6 mb-6 flex items-center gap-4">
          <div className="h-px flex-1 bg-[#383530]"></div>
          <span className="text-xs text-[#787269]">OR</span>
          <div className="h-px flex-1 bg-[#383530]"></div>
        </div>
        <div className="flex flex-col gap-3">
          <button
            onClick={handleGoogleSignIn}
            disabled={loading}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-[#383530] bg-[#262421] py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#2D2B28] hover:border-[#524E48] disabled:opacity-50"
          >
            <svg viewBox="0 0 24 24" className="h-5 w-5" aria-hidden="true">
              <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z" />
              <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" />
              <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z" />
              <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" />
            </svg>
            Continue with Google
          </button>
        </div>
        </>}
      </div>
    );
  }

  return <>{children}</>;
}
