import Link from "next/link";
import Brand from "@/components/Brand";
import HeroFlow from "@/components/hero/HeroFlow";
import Image from "next/image";
import { ARCHITECTURES } from "@/data/content/architectures";
import { PAPERS } from "@/data/content/papers";
import { CURRICULUM } from "@/data/content/curriculum";
import { SD_SYSTEMS } from "@/data/content/systemDesign";
import { PROBLEMS, getProblemBySlug } from "@/data/problems";
import { LEGAL } from "@/lib/legal";
import { FadeIn } from "@/components/FadeIn";
import { ScrollProgressBar, FormulaCodeMorph, Reveal } from "@/components/anim";

const DISPLAY = "[font-family:var(--font-display)]";
const MONO = "[font-family:var(--font-mono)]";
const ACCENT = "#E5A17F";

const STATS = [
  {
    value: `${ARCHITECTURES.length}`,
    label: "Architectures",
    href: "/architectures",
  },
  { value: `${PAPERS.length}`, label: "Papers", href: "/papers" },
  { value: `${CURRICULUM.length}`, label: "Learning domains", href: "/learn" },
  {
    value: `${SD_SYSTEMS.length}`,
    label: "System designs",
    href: "/system-design",
  },
  { value: `${PROBLEMS.length}`, label: "Dojo problems", href: "/dojo" },
];

const PAPER_PARTS = [
  {
    title: "PDF upload",
    desc: "Drop any arXiv paper and extract its structure: sections, equations and hyperparameters.",
  },
  {
    title: "Knowledge graph",
    desc: "See how the concepts, methods and citations in a paper connect.",
  },
  {
    title: "Architecture blueprint",
    desc: "An interactive diagram of the model the paper describes.",
  },
  {
    title: "Executable code",
    desc: "A reference implementation you can run next to the text.",
  },
];

const SHOWCASE_SLUGS = ["ml-sigmoid", "ml-gradient-descent", "ml-attention"];
const SHOWCASE = SHOWCASE_SLUGS.map((slug) => getProblemBySlug(slug)).filter(
  (p): p is NonNullable<typeof p> => !!p
);

const DIFF_TEXT: Record<string, string> = {
  Easy: "text-[#7DB37D]",
  Medium: "text-[#D2A64A]",
  Hard: "text-[#CF6F66]",
};

const MARQUEE_TOP = [
  "Transformer",
  "ResNet",
  "BERT",
  "GPT-4",
  "Diffusion",
  "CLIP",
  "LoRA",
  "Attention",
  "VAE",
  "GAN",
  "MoE",
  "Mamba",
  "Whisper",
  "AlphaFold",
];
const MARQUEE_BOT = [
  "Adam",
  "LayerNorm",
  "RoPE",
  "Flash Attn",
  "Softmax",
  "ReLU",
  "GeLU",
  "Dropout",
  "BatchNorm",
  "Cross-Entropy",
  "Contrastive",
  "RLHF",
  "Chain-of-Thought",
  "Tokenizer",
];

const FOOTER_COLS = [
  {
    title: "Product",
    links: [
      { label: "Dojo", href: "/dojo" },
      { label: "Papers", href: "/papers" },
      { label: "Learn", href: "/learn" },
      { label: "Labs", href: "/labs" },
    ],
  },
  {
    title: "Company",
    links: [
      { label: "System Design", href: "/system-design" },
      { label: "Architectures", href: "/architectures" },
      { label: "Contact", href: `mailto:${LEGAL.contactEmail}` },
    ],
  },
  {
    title: "Legal",
    links: [
      { label: "Privacy", href: "/privacy" },
      { label: "Terms", href: "/terms" },
      { label: "Security", href: "/security" },
      { label: "Cookies", href: "/cookies" },
    ],
  },
];

function SectionHead({
  title,
  children,
}: {
  title: string;
  children?: React.ReactNode;
}) {
  return (
    <Reveal>
      <h2
        className={`text-[34px] font-semibold leading-tight tracking-tight text-white md:text-[28px] md:text-[36px] ${DISPLAY}`}
      >
        {title}
      </h2>
      {children && (
        <p className="mt-3 max-w-xl text-[16px] leading-relaxed text-[#B6C6D0]">
          {children}
        </p>
      )}
    </Reveal>
  );
}

export default function HomePage() {
  const topDomains = CURRICULUM.slice(0, 3);

  return (
    <div className={`relative text-white`}>
      <ScrollProgressBar />

      {/* HERO */}
      <section className="mx-auto max-w-6xl px-4 pb-12 pt-12 md:px-6 md:pt-16">
        {/* CSS entrance (not framer) so the server-rendered hero is visible without waiting for hydration. */}
        <div className="grid items-center gap-8 lg:grid-cols-[1.15fr_0.85fr]">
          <div>
            <div className="p2c-rise">
              <p
                className={`mb-6 text-[12px] uppercase tracking-[0.16em] text-[#8E877D] ${MONO}`}
              >
                Research papers, implemented
              </p>
              <h1
                className={`max-w-4xl text-[38px] font-semibold leading-[1.08] tracking-tight text-white sm:text-[52px] md:text-[64px] ${DISPLAY}`}
              >
                Understand the paper.
                <br />
                <span className="text-brand italic">Build the model.</span>
              </h1>
              <p className="mt-8 max-w-xl text-[17px] leading-relaxed text-[#B6C6D0]">
                Upload an ML paper and get coding challenges, architecture
                diagrams and a guided implementation. Or start with one of the{" "}
                {PROBLEMS.length} Dojo problems, where your code runs against
                tests.
              </p>
            </div>

            <div
              className="p2c-rise mt-6 flex flex-wrap items-center gap-x-8 gap-y-4"
              style={{ animationDelay: "150ms" }}
            >
              <Link
                href="/papers"
                className="rounded bg-[#E5A17F] px-7 py-3.5 text-[15px] font-semibold text-black hover:bg-[#F0B99B]"
              >
                Start with a paper
              </Link>
              <Link
                href="/dojo"
                className="border-b border-[#8E877D] pb-0.5 text-[15px] text-[#EAE6DF] hover:border-[#E5A17F] hover:text-white"
              >
                Browse the problems
              </Link>
            </div>
          </div>
          <HeroFlow />
        </div>
        <dl className="mt-12 grid grid-cols-2 gap-y-8 border-y border-[#324451] py-8 sm:grid-cols-3 md:grid-cols-5">
          {STATS.map((s, idx) => (
            <FadeIn key={s.label} delay={idx * 0.05}>
              <Link href={s.href} className="group block">
                <dt
                  className={`text-xs uppercase tracking-[0.14em] text-[#8E877D] group-hover:text-[#B6C6D0] ${MONO}`}
                >
                  {s.label}
                </dt>
                <dd
                  className={`mt-1 text-[34px] font-semibold leading-none ${DISPLAY}`}
                  style={{ color: ACCENT }}
                >
                  {s.value}
                </dd>
              </Link>
            </FadeIn>
          ))}
        </dl>
      </section>

      {/* PRODUCT: real screenshots of the running app */}
      <section className="border-t border-[#324451]">
        <div className="mx-auto max-w-6xl px-6 py-12 md:py-16">
          <SectionHead title="The product, as it runs">
            Screenshots of the live app. Every problem page is public; running
            code asks you to sign in.
          </SectionHead>
          <Reveal className="mt-12">
            <figure>
              <Link
                href="/dojo/ml-attention"
                className="block border border-[#324451] hover:border-[#8E877D]"
              >
                <Image
                  src="/product/dojo-editor.jpg"
                  alt="The Dojo editor on the scaled dot-product attention problem: problem statement beside a Python editor"
                  width={1440}
                  height={900}
                  sizes="(min-width: 1152px) 1104px, 100vw"
                  className="h-auto w-full"
                />
              </Link>
              <figcaption className="mt-3 text-[14px] text-[#B6C6D0]">
                A Dojo problem: the statement, constraints and examples next to
                a Python editor with starter code.
              </figcaption>
            </figure>
          </Reveal>
          <div className="mt-10 grid gap-10 md:grid-cols-2">
            <Reveal>
              <figure>
                <Link
                  href="/dojo"
                  className="block border border-[#324451] hover:border-[#8E877D]"
                >
                  <Image
                    src="/product/dojo-list.jpg"
                    alt="The Dojo problem list with topic and difficulty filters"
                    width={1440}
                    height={900}
                    sizes="(min-width: 768px) 540px, 100vw"
                    className="h-auto w-full"
                  />
                </Link>
                <figcaption className="mt-3 text-[14px] text-[#B6C6D0]">
                  All {PROBLEMS.length} problems, filterable by topic,
                  difficulty and status.
                </figcaption>
              </figure>
            </Reveal>
            <Reveal delay={0.1}>
              <figure>
                <Link
                  href="/papers/attention-is-all-you-need"
                  className="block border border-[#324451] hover:border-[#8E877D]"
                >
                  <Image
                    src="/product/paper-page.jpg"
                    alt="The paper page for Attention Is All You Need"
                    width={1440}
                    height={900}
                    sizes="(min-width: 768px) 540px, 100vw"
                    className="h-auto w-full"
                  />
                </Link>
                <figcaption className="mt-3 text-[14px] text-[#B6C6D0]">
                  A paper page: the summary and an architecture diagram,
                  followed by the full write-up.
                </figcaption>
              </figure>
            </Reveal>
          </div>
        </div>
      </section>

      {/* PAPERS */}
      <section className="border-t border-[#324451]">
        <div className="mx-auto grid max-w-6xl gap-12 px-6 py-12 md:py-16 md:grid-cols-[320px_1fr]">
          <SectionHead title="Upload. Extract. Understand.">
            Turn dense PDFs into graphs, diagrams and code that runs.
          </SectionHead>
          <Reveal>
            <dl className="divide-y divide-[#324451] border-y border-[#324451]">
              {PAPER_PARTS.map((p) => (
                <div
                  key={p.title}
                  className="grid gap-1 py-5 sm:grid-cols-[220px_1fr] sm:gap-6"
                >
                  <dt
                    className={`text-[17px] font-semibold text-white ${DISPLAY}`}
                  >
                    {p.title}
                  </dt>
                  <dd className="text-[15px] leading-relaxed text-[#B6C6D0]">
                    {p.desc}
                  </dd>
                </div>
              ))}
            </dl>
          </Reveal>
        </div>
      </section>

      {/* PAPER TO CODE */}
      <section className="mx-auto max-w-5xl px-6 pb-24">
        <Reveal>
          <FormulaCodeMorph />
        </Reveal>
      </section>

      {/* DOJO */}
      <section className="border-t border-[#324451] bg-[#15212C]">
        <div className="mx-auto max-w-6xl px-6 py-12 md:py-16">
          <SectionHead title="Code ML from scratch.">
            Problems that build intuition, from a sigmoid to a full transformer.
          </SectionHead>
          <Reveal className="mt-10">
            <ul className="divide-y divide-[#324451] border-y border-[#324451]">
              {SHOWCASE.map((p) => (
                <li key={p.slug}>
                  <Link
                    href={`/dojo/${p.slug}`}
                    className="grid items-baseline gap-x-6 gap-y-1 py-5 hover:bg-[#223340] sm:grid-cols-[64px_1fr_220px_90px]"
                  >
                    <span className={`text-[12px] text-[#8E877D] ${MONO}`}>
                      #{String(p.index).padStart(3, "0")}
                    </span>
                    <span
                      className={`text-[18px] font-semibold text-white ${DISPLAY}`}
                    >
                      {p.title}
                    </span>
                    <span className={`text-[12px] text-[#8E877D] ${MONO}`}>
                      {p.topics.slice(0, 2).join(", ")}
                    </span>
                    <span
                      className={`text-sm font-medium sm:text-right ${DIFF_TEXT[p.difficulty]}`}
                    >
                      {p.difficulty}
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
            <Link
              href="/dojo"
              className="mt-6 inline-block border-b border-[#8E877D] pb-0.5 text-[15px] text-[#EAE6DF] hover:border-[#E5A17F] hover:text-white"
            >
              All {PROBLEMS.length} problems
            </Link>
          </Reveal>
        </div>
      </section>

      {/* LEARN */}
      <section className="mx-auto max-w-6xl px-6 py-12 md:py-16">
        <SectionHead title="Master ML from first principles.">
          Structured tracks that take you from the math to the model.
        </SectionHead>
        <Reveal className="mt-10">
          <ul className="divide-y divide-[#324451] border-y border-[#324451]">
            {topDomains.map((d) => (
              <li key={d.slug}>
                <Link
                  href={`/learn/${d.slug}`}
                  className="flex items-baseline justify-between gap-6 py-5 hover:bg-[#223340]"
                >
                  <span
                    className={`text-[18px] font-semibold text-white ${DISPLAY}`}
                  >
                    {d.name}
                  </span>
                  <span className={`text-[12px] text-[#8E877D] ${MONO}`}>
                    {d.topics.length} topics
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        </Reveal>
      </section>

      {/* VOCABULARY */}
      <section className="border-y border-[#324451] py-16">
        <Reveal className="mx-auto mb-8 max-w-6xl px-6">
          <div
            className={`text-xs uppercase tracking-[0.2em] text-[#8E877D] ${MONO}`}
          >
            Covering the vocabulary of modern ML
          </div>
        </Reveal>
        <div className="space-y-3">
          <div className="mx-auto flex max-w-6xl flex-wrap gap-2 px-4">
            {MARQUEE_TOP.map((t) => (
              <span
                key={t}
                className={`inline-flex items-center rounded border border-[#324451] px-4 py-2 text-sm text-[#EAE6DF] ${MONO}`}
              >
                {t}
              </span>
            ))}
          </div>
          <div className="mx-auto flex max-w-6xl flex-wrap gap-2 px-4">
            {MARQUEE_BOT.map((t) => (
              <span
                key={t}
                className={`inline-flex items-center rounded border border-[#324451] px-4 py-2 text-sm text-[#B6C6D0] ${MONO}`}
              >
                {t}
              </span>
            ))}
          </div>
        </div>
      </section>

      {/* FOOTER */}
      <footer className="px-6 py-16 md:px-12">
        <div className="mx-auto flex max-w-6xl flex-col justify-between gap-10 md:flex-row">
          <div className="max-w-sm">
            <Brand />
            <p className="mt-2 text-sm text-[#B6C6D0]">
              Bridge research and practice.
            </p>
          </div>
          <div className="flex flex-wrap gap-12">
            {FOOTER_COLS.map((col) => (
              <div key={col.title} className="flex flex-col gap-2">
                <div
                  className={`text-xs font-semibold uppercase tracking-[0.14em] text-white ${MONO}`}
                >
                  {col.title}
                </div>
                {col.links.map((l) => (
                  <Link
                    key={l.label}
                    href={l.href}
                    className="text-sm text-[#8E877D] hover:text-white"
                  >
                    {l.label}
                  </Link>
                ))}
              </div>
            ))}
          </div>
        </div>
        <div className="mx-auto mt-12 flex max-w-6xl items-center justify-between border-t border-[#324451] pt-6">
          <div className={`text-xs text-[#8E877D] ${MONO}`}>
            © 2026 paper2code
          </div>
          <div className={`text-xs text-[#8E877D] ${MONO}`}>
            <Link href="/privacy" className="hover:text-white">
              Privacy
            </Link>{" "}
            ·{" "}
            <Link href="/terms" className="hover:text-white">
              Terms
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
