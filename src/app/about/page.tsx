import type { Metadata } from 'next';
import Link from 'next/link';
import { LEGAL } from '@/lib/legal';

export const metadata: Metadata = {
  title: 'About: paper2code',
  description: 'Who built paper2code, why it exists, and how to get in touch.',
};

const PILLARS = [
  {
    title: 'Research is hard to operationalise',
    body: 'ML papers are dense, notation-heavy, and rarely include runnable code. Most developers give up before they get a working implementation.',
  },
  {
    title: 'The best way to learn is to build',
    body: 'Reading is passive. Writing code that produces the right tensor shapes, loss curves, and outputs cements the intuition nothing else can.',
  },
  {
    title: 'Context beats isolation',
    body: 'An architecture means more when you can trace its lineage, find the paper it came from, and immediately practise its core operations side-by-side.',
  },
  {
    title: 'Progress needs structure',
    body: 'The Dojo, Learn tracks, and Labs are designed as a deliberate curriculum, not a dump of resources. Each part scaffolds the next.',
  },
];

const TIMELINE = [
  { year: '2024', label: 'First prototype', detail: 'A single-page tool that extracted figures and pseudocode from arXiv PDFs.' },
  { year: 'Early 2025', label: 'Architecture library', detail: 'Added the library of 200+ model blueprints with interactive diagrams for flagship architectures.' },
  { year: 'Mid 2025', label: 'Dojo & Learn', detail: 'Launched coding challenges and structured learning tracks rooted in the CURRICULUM data.' },
  { year: '2026', label: 'paper2code v2', detail: 'Full platform: Papers workspace, Labs mutation engine, AI Tutor, and user accounts.' },
];

const EXPLORE = [
  { label: 'Dojo', href: '/dojo' },
  { label: 'Architecture Library', href: '/architectures' },
  { label: 'Learn Tracks', href: '/learn' },
  { label: 'Papers Workspace', href: '/papers?tab=workspace' },
  { label: 'Labs', href: '/labs' },
];

const EYEBROW = 'mb-4 text-[11px] font-bold uppercase tracking-widest text-[#9F9A91]';

export default function AboutPage() {
  return (
    <div className="bg-transparent text-white">

      {/* HERO */}
      <section className="border-b border-[#2D2B28]">
        <div className="mx-auto max-w-4xl px-6 py-24">
          <div className={EYEBROW}>About the creator</div>
          <h1 className="mb-6 text-[46px] font-semibold leading-[1.08] tracking-tight text-white">
            Built for developers who<br />
            <span className="italic text-[#D4825E]">learn by doing.</span>
          </h1>
          <p className="max-w-[600px] text-[16px] leading-[1.85] text-[#B3AEA8]">
            paper2code was created to close the gap between a landmark ML paper and the running,
            debuggable code that proves you actually understand it.
          </p>
        </div>
      </section>

      {/* WHY */}
      <section className="mx-auto max-w-5xl px-6 py-20">
        <div className={EYEBROW}>The problem</div>
        <h2 className="mb-8 text-[28px] font-semibold leading-tight text-white">Why paper2code exists</h2>
        <dl className="divide-y divide-[#34322D] border-y border-[#34322D]">
          {PILLARS.map(({ title, body }) => (
            <div key={title} className="grid gap-2 py-6 md:grid-cols-[320px_1fr] md:gap-8">
              <dt className="text-[16px] font-semibold text-white">{title}</dt>
              <dd className="text-[14px] leading-relaxed text-[#9F9A91]">{body}</dd>
            </div>
          ))}
        </dl>
      </section>

      {/* STORY */}
      <section className="border-t border-[#2D2B28] bg-[#211F1C]">
        <div className="mx-auto max-w-5xl px-6 py-20">
          <div className="grid grid-cols-1 items-start gap-16 md:grid-cols-2">
            <div>
              <div className={EYEBROW}>The story</div>
              <h2 className="mb-6 text-[28px] font-semibold leading-tight text-white">How it started</h2>
              <div className="space-y-4 text-[14px] leading-[1.85] text-[#B3AEA8]">
                <p>
                  I spent months reading the Attention Is All You Need paper, staring at the
                  multi-head attention diagram, and still not having a single passing unit test for
                  my implementation. The gap between the math and the code felt unreasonably wide.
                </p>
                <p>
                  paper2code started as a personal tool: a script that ingested arXiv PDFs and
                  extracted figures, pseudocode, and architecture details into a structured format
                  I could code against. It turned out other developers had the same problem.
                </p>
                <p>
                  Today the platform has grown into a full curriculum: upload any paper, explore
                  its architecture, practice its core operations in the Dojo, trace its lineage
                  through 200+ blueprints, and understand the math through structured Learn tracks.
                </p>
              </div>
            </div>

            <div>
              <div className={EYEBROW}>Timeline</div>
              <ol className="divide-y divide-[#34322D] border-y border-[#34322D]">
                {TIMELINE.map(({ year, label, detail }) => (
                  <li key={year} className="py-5">
                    <div className="mb-0.5 text-[11px] font-semibold text-[#D4825E]">{year}</div>
                    <div className="mb-1 text-[14px] font-semibold text-white">{label}</div>
                    <div className="text-[13px] leading-relaxed text-[#9F9A91]">{detail}</div>
                  </li>
                ))}
              </ol>
            </div>
          </div>
        </div>
      </section>

      {/* EXPLORE */}
      <section className="border-t border-[#2D2B28]">
        <div className="mx-auto max-w-5xl px-6 py-20">
          <div className={EYEBROW}>Explore the platform</div>
          <h2 className="mb-8 text-[28px] font-semibold leading-tight text-white">Start somewhere</h2>
          <ul className="flex flex-wrap gap-x-8 gap-y-3">
            {EXPLORE.map(({ label, href }) => (
              <li key={label}>
                <Link href={href} className="border-b border-[#8E877D] pb-0.5 text-[15px] text-[#E4DDD4] hover:border-[#D4825E] hover:text-white">
                  {label}
                </Link>
              </li>
            ))}
          </ul>
        </div>
      </section>

      {/* CONTACT */}
      <section className="border-t border-[#2D2B28] bg-[#211F1C]">
        <div className="mx-auto max-w-5xl px-6 py-20">
          <div className="flex flex-col items-start justify-between gap-8 border border-[#34322D] p-10 md:flex-row md:items-center">
            <div>
              <h2 className="mb-2 text-[22px] font-semibold text-white">Get in touch</h2>
              <p className="max-w-md text-[14px] leading-relaxed text-[#9F9A91]">
                Questions, bug reports, feature ideas, or just want to say you finally got your
                attention implementation to pass? Email is the best way to reach me.
              </p>
            </div>
            <a
              href={`mailto:${LEGAL.contactEmail}`}
              className="flex-shrink-0 rounded bg-[#D4825E] px-7 py-3 text-[14px] font-semibold text-black hover:bg-[#E8A98C]"
            >
              {LEGAL.contactEmail}
            </a>
          </div>
        </div>
      </section>

    </div>
  );
}
