'use client';

import { useEffect, useState, useRef, type FormEvent } from 'react';
import { motion, AnimatePresence, useReducedMotion } from 'framer-motion';
import { useAuthModal } from './AuthModalContext';
import { useAuthActions } from './useAuthActions';
import { MfaChallenge } from './MfaChallenge';
import { SlidingPill } from './anim/SlidingPill';
import { warmUpBackend } from '@/lib/api';
import { Icon } from '@/components/ui/Icon';

const inp ='w-full bg-[#282622] border border-[#45413A] rounded-lg px-3 py-2.5 text-sm text-white placeholder:text-[#BDB7AE] outline-none focus:border-[#DC9674] transition-colors';
const COLD_BACKEND_MESSAGE = 'Waking up the server (it sleeps when idle). This can take up to a minute…';

export function AuthModal() {
  const { isOpen, tab, setTab, close, signIn } = useAuthModal();
  const { loginWithPassword, signupWithPassword, loginWithGoogle, mfaChallenge, verifyMfa, cancelMfa } = useAuthActions();
  const shouldReduceMotion = useReducedMotion();
  const dialogRef = useRef<HTMLDivElement>(null);
  const [showPassword, setShowPassword] = useState(false);
  const [email,    setEmail]    = useState('');
  const [password, setPassword] = useState('');
  const [username, setUsername] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [showWakeStatus, setShowWakeStatus] = useState(false);

  useEffect(() => {
    if (!isOpen) { cancelMfa(); return; }
    warmUpBackend();
    const previous = document.activeElement as HTMLElement | null;
    const timer = window.setTimeout(() => dialogRef.current?.querySelector<HTMLElement>('input, button')?.focus(), 30);
    const fn = (e: KeyboardEvent) => { if (e.key === 'Escape') close(); if (e.key === 'Tab') { const controls = Array.from(dialogRef.current?.querySelectorAll<HTMLElement>('button:not([disabled]), input:not([disabled]), a[href]') ?? []); if (e.shiftKey && document.activeElement === controls[0]) { e.preventDefault(); controls[controls.length - 1]?.focus(); } else if (!e.shiftKey && document.activeElement === controls[controls.length - 1]) { e.preventDefault(); controls[0]?.focus(); } } };
    window.addEventListener('keydown', fn);
    return () => { window.clearTimeout(timer); window.removeEventListener('keydown', fn); previous?.focus(); };
  }, [isOpen, close, cancelMfa]);

  useEffect(() => {
    if (!loading) {
      setShowWakeStatus(false);
      return;
    }

    const timer = window.setTimeout(() => setShowWakeStatus(true), 4000);
    return () => window.clearTimeout(timer);
  }, [loading]);

  const cardVariants = {
    hidden:  { opacity: 0, scale: shouldReduceMotion ? 1 : 0.95, y: shouldReduceMotion ? 0 : 8 },
    visible: { opacity: 1, scale: 1, y: 0 },
    exit:    { opacity: 0, scale: shouldReduceMotion ? 1 : 0.97, y: shouldReduceMotion ? 0 : 4 },
  };

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError('');
    setLoading(true);

    try {
      if (tab === 'signup') {
        const user = await signupWithPassword(username, email, password);
        if (user) signIn(user);
      } else {
        const user = await loginWithPassword(email, password);
        if (user) signIn(user);
      }
    } catch (err: unknown) {
      const authError = err as Error;
      setError(authError.name === 'TimeoutError'
        ? COLD_BACKEND_MESSAGE
        : authError.message || 'Authentication failed');
    } finally {
      setLoading(false);
    }
  };

  const handleGoogleSignIn = async () => {
    try {
      setLoading(true);
      setError('');
      const user = await loginWithGoogle();
      if (user) signIn(user);
    } catch (err: unknown) {
      const msg = (err as { message?: string; code?: string }).message || 'Google sign-in failed';
      if ((err as { code?: string }).code !== 'auth/popup-closed-by-user') {
        setError(err instanceof Error && err.name === 'TimeoutError' ? COLD_BACKEND_MESSAGE : msg);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          key="auth-backdrop"
          className="fixed inset-0 z-[70] overflow-y-auto bg-black/70 p-4"
          onClick={close}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.18, ease: 'easeOut' }}
        >
          <motion.div
            key="auth-card" ref={dialogRef} role="dialog" aria-modal="true" aria-label={tab === 'signin' ? 'Sign in' : 'Create account'}
            className="relative mx-auto my-8 sm:mt-[10vh] w-full max-w-[420px] rounded-2xl border border-[#45413A] bg-[#282622] p-5 sm:p-8"
            onClick={e => e.stopPropagation()}
            variants={cardVariants}
            initial="hidden"
            animate="visible"
            exit="exit"
            transition={{
              type: 'spring',
              stiffness: 420,
              damping: 28,
              mass: 0.8,
            }}
          >
            <button type="button" onClick={close} aria-label="Close"
              className="absolute right-4 top-4 text-[#BDB7AE] transition-colors hover:text-white">
              <Icon name="x" size={18} />
            </button>

            {mfaChallenge ? <MfaChallenge verify={async code => { signIn(await verifyMfa(code)); }} cancel={cancelMfa} /> : <>
            <div className="relative mb-6 grid w-fit grid-cols-2 items-center">
              <SlidingPill index={tab === 'signin' ? 0 : 1} count={2} className="rounded bg-[#DC9674]" />
              {(['signin', 'signup'] as const).map(t => (
                <button key={t} type="button" onClick={() => setTab(t)}
                  className={'relative z-10 rounded px-4 py-1.5 text-sm transition-colors ' +
                    (tab === t ? 'font-semibold text-black' : 'text-[#BDB7AE] hover:text-white')}>
                  {t === 'signin' ? 'Sign In' : 'Sign Up'}
                </button>
              ))}
            </div>

            <form onSubmit={submit} className="flex flex-col gap-3">
              {tab === 'signup' && (
                <input className={inp} aria-label="Username" placeholder="Username" value={username}
                  onChange={e => setUsername(e.target.value)} autoComplete="username" />
              )}
              <input className={inp} aria-label="Email" placeholder="Email" type="email" value={email}
                onChange={e => setEmail(e.target.value)} autoComplete="email" />
              <div className="flex gap-2"><input className={inp} aria-label="Password" placeholder="Password" type={showPassword ? 'text' : 'password'} value={password}
                onChange={e => setPassword(e.target.value)}
                minLength={tab === 'signup' ? 10 : undefined}
                autoComplete={tab === 'signup' ? 'new-password' : 'current-password'} /><button type="button" className="p2c-button p2c-button-secondary" onClick={() => setShowPassword(v => !v)}>{showPassword ? 'Hide' : 'Show'}</button></div>
              {tab === 'signup' && (
                <div className="text-xs text-[#BDB7AE] -mt-1.5">At least 10 characters</div>
              )}
              {tab === 'signin' && (
                <div className="flex justify-end">
                  <a href="/auth/forgot-password" className="text-xs text-[#BDB7AE] transition-colors hover:text-[#DC9674]">
                    Forgot password?
                  </a>
                </div>
              )}
              {error && <div role="alert" className="text-xs text-[#CF6F66] bg-[#CF6F66]/10 border border-[#CF6F66]/20 p-2 rounded">{error}</div>}
              {showWakeStatus && !error && (
                <div role="status" aria-live="polite" className="text-xs text-[#BDB7AE]">
                  {COLD_BACKEND_MESSAGE}
                </div>
              )}
              <button type="submit" disabled={loading}
                className="mt-4 w-full rounded-lg bg-[#DC9674] py-2.5 font-semibold text-black transition-colors hover:bg-[#E8A98C] disabled:opacity-50">
                {loading ? 'Processing...' : (tab === 'signin' ? 'Sign In' : 'Create Account')}
              </button>
            </form>

            <div className="mt-6 mb-6 flex items-center gap-4">
              <div className="h-px flex-1 bg-[#45413A]"></div>
              <span className="text-xs text-[#BDB7AE]">OR</span>
              <div className="h-px flex-1 bg-[#45413A]"></div>
            </div>

            <div className="flex flex-col gap-3">
              <button
                onClick={handleGoogleSignIn}
                disabled={loading}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-[#45413A] bg-[#282622] py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#2D2B28] hover:border-[#524E48] disabled:opacity-50"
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
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export default AuthModal;
