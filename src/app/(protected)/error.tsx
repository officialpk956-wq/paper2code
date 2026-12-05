'use client';

import * as Sentry from '@sentry/nextjs';
import { useEffect } from 'react';
import Link from 'next/link';

export default function ProtectedError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error('Protected route error caught by error boundary:', error);
    Sentry.captureException(error);
  }, [error]);

  return (
    <div className="min-h-[calc(100dvh-56px)] bg-[#211F1C] text-[#EDE9E4] flex flex-col items-center justify-center p-6 text-center">
      <h1 className="text-2xl font-bold tracking-tight mb-2">Workspace Error</h1>
      <p className="text-[#B5B1AA] max-w-md mb-8 text-sm leading-relaxed">
        An error occurred within your active session or workspace. Your in-progress work in local storage may still be preserved.
      </p>

      <div className="flex flex-wrap items-center justify-center gap-3">
        <button
          onClick={() => reset()}
          className="px-5 py-2.5 rounded bg-[#D4825E] text-black font-semibold text-sm hover:bg-[#E8A98C] cursor-pointer"
        >
          Try again
        </button>

        <Link
          href="/dojo"
          className="px-5 py-2.5 rounded border border-[#4E4A43] text-[#EDE9E4] font-medium text-sm hover:bg-[#2D2B28]"
        >
          Back to Dojo
        </Link>

        <Link
          href="/"
          className="px-5 py-2.5 rounded border border-[#4E4A43] text-[#B5B1AA] font-medium text-sm hover:bg-[#2D2B28] hover:text-[#EDE9E4]"
        >
          Home
        </Link>
      </div>

      {error.digest && (
        <p className="mt-8 text-xs text-[#8F897F] font-mono">
          Error ID: {error.digest}
        </p>
      )}
    </div>
  );
}
