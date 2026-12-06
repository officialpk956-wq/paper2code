import Link from 'next/link';

export default function NotFound() {
  return (
    <div className="min-h-[calc(100dvh-56px)] bg-[#211F1C] text-[#EDE9E4] flex flex-col items-center justify-center p-6 text-center">
      <h1 className="text-3xl font-bold tracking-tight mb-2">404 - Page Not Found</h1>
      <p className="text-[#B5B1AA] max-w-md mb-8 text-sm leading-relaxed">
        The page or resource you are looking for does not exist, has been removed, or the link may be broken.
      </p>

      <div className="flex flex-wrap items-center justify-center gap-3">
        <Link
          href="/"
          className="px-5 py-2.5 rounded bg-[#DC9674] text-black font-semibold text-sm hover:bg-[#E8A98C]"
        >
          Back to Home
        </Link>

        <Link
          href="/dojo"
          className="px-5 py-2.5 rounded border border-[#4E4A43] text-[#EDE9E4] font-medium text-sm hover:bg-[#2D2B28]"
        >
          Go to Dojo
        </Link>
      </div>
    </div>
  );
}
