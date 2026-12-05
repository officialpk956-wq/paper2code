import type { Metadata } from 'next';
import Link from 'next/link';
import { FadeIn } from '@/components/FadeIn';
import { AuthGuard } from '@/components/AuthGuard';
import { PageSummary } from '@/components/PageSummary';

export const metadata: Metadata = {
  title: 'Extract Code from Papers | paper2code',
  description: 'Upload any ML paper and get a runnable PyTorch implementation: architectures, hyperparameters, and pseudocode extracted automatically.',
};

const STEPS = [
  {
    title: 'Upload the PDF',
    desc: 'Drop your arXiv PDF into the workspace. Complex math and multi-column layouts are supported.',
  },
  {
    title: 'Extraction',
    desc: 'Vision models pull the neural architecture, hyperparameters, and pseudocode out of the paper text.',
  },
  {
    title: 'Runnable code',
    desc: 'You get a PyTorch implementation with a clean class structure, a forward pass, and training loop boilerplate.',
  },
];

const FEATURES = [
  'Extracts explicit PyTorch network graphs',
  'Detects hyperparameter tables automatically',
  'Links code directly to equations in the paper',
];

export default function ExtractCodePage() {
  return (
    <>
    <PageSummary
      eyebrow="Extract Code"
      title="Turn Research Papers Into Ready-To-Use Code"
      description="Upload any ML or AI paper in PDF format. We parse the architecture, math, and concepts to generate complete, runnable PyTorch implementations."
    />
    <AuthGuard>
    <div className="min-h-screen bg-[#211F1C] text-white">
      <div className="mx-auto max-w-5xl px-8 pb-20 pt-28">
        <h1 className="max-w-3xl text-5xl font-semibold leading-[1.05] tracking-tight md:text-6xl">
          Turn research papers into ready-to-use code
        </h1>
        <p className="mt-8 max-w-2xl text-lg leading-relaxed text-[#B3AEA8]">
          Upload any ML or AI paper in PDF format. We parse the architecture, math, and concepts to generate complete, runnable PyTorch implementations.
        </p>
        <div className="mt-10 flex flex-wrap items-center gap-x-8 gap-y-4">
          <Link href="/papers?tab=workspace" className="rounded bg-[#D4825E] px-7 py-3.5 text-[15px] font-semibold text-black hover:bg-[#E8A98C]">
            Upload your first paper
          </Link>
          <Link href="/papers" className="border-b border-[#8E877D] pb-0.5 text-[15px] text-[#EAE6DF] hover:border-[#D4825E] hover:text-white">
            Browse the library
          </Link>
        </div>
      </div>

      <div className="border-y border-[#2D2B28] bg-[#23211E]">
        <div className="mx-auto max-w-5xl px-8 py-20">
          <h2 className="mb-2 text-3xl font-semibold">How it works</h2>
          <p className="mb-10 text-[#B3AEA8]">From PDF to code in three steps.</p>
          <ol className="divide-y divide-[#383530] border-y border-[#383530]">
            {STEPS.map((step, idx) => (
              <FadeIn key={step.title} delay={idx * 0.1}>
                <li className="grid gap-2 py-6 sm:grid-cols-[56px_240px_1fr] sm:gap-6">
                  <span className="font-mono text-[13px] text-[#787269]">{String(idx + 1).padStart(2, '0')}</span>
                  <h3 className="text-lg font-semibold">{step.title}</h3>
                  <p className="text-[15px] leading-relaxed text-[#B3AEA8]">{step.desc}</p>
                </li>
              </FadeIn>
            ))}
          </ol>
        </div>
      </div>

      <div className="mx-auto max-w-5xl px-8 py-20">
        <h2 className="mb-4 max-w-2xl text-2xl font-semibold">Stop manually parsing complex equations.</h2>
        <p className="mb-8 max-w-2xl text-[15px] leading-relaxed text-[#B3AEA8]">
          Reading ML papers is hard. Re-implementing them is harder. Paper2Code extracts tensor shapes, normalization layers, and dropout probabilities, and gives you a working template to start from.
        </p>
        <ul className="max-w-2xl divide-y divide-[#383530] border-y border-[#383530]">
          {FEATURES.map((f, idx) => (
            <FadeIn key={f} delay={idx * 0.08}>
              <li className="py-3 text-[15px] text-[#E4DDD4]">{f}</li>
            </FadeIn>
          ))}
        </ul>
        <Link href="/papers?tab=workspace" className="mt-8 inline-block border-b border-[#8E877D] pb-0.5 text-[15px] text-[#EAE6DF] hover:border-[#D4825E] hover:text-white">
          Try it in your workspace
        </Link>
      </div>
    </div>
    </AuthGuard>
    </>
  );
}
