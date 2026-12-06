'use client';

import { useEffect, useState } from 'react';
import { GENERIC_FLOWS, toDiagramSlug } from './archFlows';

type Stage = { title: string; detail: string; branches?: string[]; merge?: string };
const exact: Record<string, Stage[]> = {
  resnext: [
    { title: 'Input image', detail: '224 × 224 × 3' },
    { title: 'Stem', detail: '7×7 convolution, 64 channels, stride 2 · 3×3 max pool → 56×56×64' },
    { title: 'Stage 1 · 3 bottlenecks', detail: '1×1 projection → 128 channels · 32 groups × 4 channels', branches: ['Group 1 · 3×3 conv', 'Group 2 · 3×3 conv', '… groups 3–31 …', 'Group 32 · 3×3 conv', 'Shortcut · 1×1 projection'], merge: 'Concatenate 128 channels → 1×1 expand to 256 → add shortcut → ReLU' },
    { title: 'Stage 2 · 4 bottlenecks', detail: '32 groups × 8 channels · first block stride 2 → 28×28×512' },
    { title: 'Stage 3 · 6 bottlenecks', detail: '32 groups × 16 channels · first block stride 2 → 14×14×1024' },
    { title: 'Stage 4 · 3 bottlenecks', detail: '32 groups × 32 channels · first block stride 2 → 7×7×2048' },
    { title: 'Classifier', detail: 'Global average pooling → 2048 features → 1000 classes' },
  ],
  transformer: [
    { title: 'Source and shifted target tokens', detail: 'Separate source and target embeddings + positional encoding' },
    { title: 'Encoder and decoder self-attention', detail: 'Encoder: bidirectional attention; decoder: masked attention', branches: ['Encoder: multi-head self-attention → Add & Norm → FFN → Add & Norm (×6)', 'Decoder: masked multi-head self-attention → Add & Norm'], merge: 'Encoder memory supplies keys and values to decoder cross-attention' },
    { title: 'Decoder cross-attention', detail: 'Decoder queries attend to encoder memory → Add & Norm' },
    { title: 'Decoder feed-forward', detail: 'Position-wise FFN → Add & Norm · Decoder layer repeated ×6' },
    { title: 'Output probabilities', detail: 'Linear projection → softmax over vocabulary' },
  ],
};

export default function ArchDiagramView({ slug, source, familyFallback = false }: { slug: string; source?: string; familyFallback?: boolean }) {
  const key = slug.toLowerCase();
  const stages = exact[key] ?? (key.includes('aggregated-residual-transformations') ? exact.resnext : key.includes('attention-is-all') ? exact.transformer : undefined);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const lines = source?.split(/\r?\n/) ?? [];
  const checkpoints = lines.flatMap((line, index) => /\[[^\]]+\]/.test(line) && index > 0 ? [index] : []);
  const count = stages?.length ?? checkpoints.length;
  useEffect(() => {
    if (!playing || count < 2) return;
    const timer = window.setTimeout(() => {
      if (step >= count - 1) setPlaying(false);
      else setStep(step + 1);
    }, 1300);
    return () => window.clearTimeout(timer);
  }, [playing, step, count]);
  const family = toDiagramSlug(key) ?? key;
  const overview = GENERIC_FLOWS[family];
  if (!stages && !source && !(familyFallback && overview)) return <p className="rounded-xl border border-[#45413A] p-4 text-sm text-[#BDB7AE]">A verified interactive diagram is not available for this paper. See the architecture explanation below.</p>;
  return <section className="min-w-0 rounded-xl border border-[#45413A] bg-[#282622] p-4 sm:p-6" aria-label="Architecture blueprint">
    {stages ? <>
      <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
        <div><h3 className="font-semibold text-white">{stages === exact.resnext ? 'ResNeXt-50 · 32×4d' : 'Original Transformer · encoder–decoder'}</h3><p className="text-sm text-[#BDB7AE]">Step through the actual model structure.</p></div>
        <div className="flex flex-wrap gap-2"><button type="button" className="p2c-button p2c-button-secondary" onClick={() => {setPlaying(false);setStep(0);}}>Reset</button><button type="button" className="p2c-button p2c-button-primary" onClick={() => {if (!playing && step === stages.length-1) setStep(0);setPlaying(!playing);}}>{playing ? 'Pause' : 'Play flow'}</button></div>
      </div>
      <ol className="max-w-xl mx-auto space-y-1">{stages.map((stage,i) => <li key={stage.title}>
        {i > 0 && <div aria-hidden="true" className={'mx-auto h-5 w-0.5 transition-colors '+(i <= step ? 'bg-[#DC9674]' : 'bg-[#645C50]')}/ >}
        <button type="button" aria-current={i===step?'step':undefined} onClick={() => {setPlaying(false);setStep(i);}} className={'w-full text-left rounded-lg border p-3 transition-colors '+(i===step?'border-[#DC9674] bg-[#3A2E27]':'border-[#45413A] bg-[#211F1C]')}><span className="block font-semibold text-[15px] text-white">{stage.title}</span><span className="block text-sm leading-relaxed text-[#BDB7AE] mt-1">{stage.detail}</span></button>
        {stage.branches && <div className="mt-2 rounded-lg border border-dashed border-[#645C50] p-3"><div className="text-xs text-[#BDB7AE] mb-2">Parallel paths</div><div className="grid grid-cols-1 sm:grid-cols-2 gap-2">{stage.branches.map(b=><div key={b} className={'rounded-md border p-2 text-sm '+(step===i?'border-[#DC9674] text-[#F0EDE6]':'border-[#45413A] text-[#BDB7AE]')}>{b}</div>)}</div><div className="text-center text-[#DC9674] my-2" aria-hidden="true">↓</div><p className="border-t border-[#45413A] pt-2 text-sm text-[#F0EDE6]">{stage.merge}</p></div>}
      </li>)}</ol>
      <div className="flex items-center justify-between gap-3 mt-5"><button type="button" className="p2c-button p2c-button-secondary" disabled={step===0} onClick={()=>{setPlaying(false);setStep(step-1);}}>Previous</button><span className="text-sm text-[#BDB7AE]" aria-live="polite">{step+1} / {stages.length}</span><button type="button" className="p2c-button p2c-button-secondary" disabled={step===stages.length-1} onClick={()=>{setPlaying(false);setStep(step+1);}}>Next</button></div>
    </> : source ? <><h3 className="font-semibold text-white mb-2">Architecture from the model documentation</h3><p className="text-sm text-[#BDB7AE] mb-4">Original layer structure, preserved with its branches and tensor dimensions.</p>{checkpoints.length > 1 && <div className="mb-3 flex flex-wrap items-center gap-2"><button type="button" className="p2c-button p2c-button-secondary" disabled={step===0} onClick={()=>{setPlaying(false);setStep(step-1);}}>Previous</button><button type="button" className="p2c-button p2c-button-primary" onClick={()=>{if (!playing && step===count-1) setStep(0);setPlaying(!playing);}}>{playing?'Pause':'Read diagram'}</button><button type="button" className="p2c-button p2c-button-secondary" disabled={step===count-1} onClick={()=>{setPlaying(false);setStep(step+1);}}>Next</button><span className="text-xs text-[#BDB7AE]">Reading order · {step+1}/{count}</span></div>}<pre tabIndex={0} className="architecture-source">{lines.map((line,i)=><span key={i} className={i===checkpoints[step]?'architecture-source-active':undefined}>{line}{i<lines.length-1?'\n':''}</span>)}</pre></> : <><p className="text-sm text-[#BDB7AE] mb-4">System overview · conceptual stages, not an exact implementation.</p><ol className="space-y-2">{overview?.map((b,i)=><li key={i} className="rounded-lg border border-[#45413A] p-3"><span className="font-semibold text-white">{b.label}</span>{b.sub&&<span className="block text-sm text-[#BDB7AE]">{b.sub}</span>}</li>)}</ol></>}
  </section>;
}
