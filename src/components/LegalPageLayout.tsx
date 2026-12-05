import Link from 'next/link';
import { LEGAL } from '@/lib/legal';
import { Icon } from '@/components/ui/Icon';

// Shared shell for /privacy, /terms, /security, /cookies. Inherits the global
// TopNavbar + animated background from the root layout; provides consistent
// prose styling, a title, the effective date, and a back link.
export function LegalPageLayout({
  title,
  intro,
  children,
}: {
  title: string;
  intro: string;
  children: React.ReactNode;
}) {
  return (
    <div className="min-h-screen text-white">
      <div className="mx-auto max-w-3xl px-6 py-16">
        <Link
          href="/"
          className="mb-8 inline-flex items-center gap-1.5 text-[13px] text-[#B3AEA8] transition-colors hover:text-white"
        >
          <Icon name="arrow-left" size={15} /> Back to home
        </Link>

        <h1 className="text-[32px] font-bold leading-tight text-white">{title}</h1>
        <p className="mt-2 text-[13px] text-[#787269]">Effective {LEGAL.effectiveDate}</p>
        <p className="mt-6 text-[15px] leading-relaxed text-[#B3AEA8]">{intro}</p>

        <div className="legal-prose mt-10 space-y-10">{children}</div>

        <div className="mt-16 border-t border-[#383530] pt-6 text-[13px] text-[#787269]">
          Questions about this document? Contact us at{' '}
          <a href={`mailto:${LEGAL.contactEmail}`} className="text-[#D4825E] hover:underline">
            {LEGAL.contactEmail}
          </a>
          .
        </div>
      </div>
    </div>
  );
}

// One titled section of a legal page.
export function LegalSection({ heading, children }: { heading: string; children: React.ReactNode }) {
  return (
    <section>
      <h2 className="mb-3 text-[18px] font-semibold text-white">{heading}</h2>
      <div className="space-y-3 text-[14px] leading-relaxed text-[#B3AEA8]">{children}</div>
    </section>
  );
}

export default LegalPageLayout;
