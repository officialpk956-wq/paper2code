'use client';

import { useState } from 'react';
import traces from '@/data/content/executedArchitectureTraces.json';

type Trace = { variant: string; input: number[]; output: number[]; parameters: number; stages: {name:string; input:number[]; output:number[]; parameters:number}[] };
const catalog: Record<string, Trace> = traces;

export default function ExecutedTensorTrace({slug}: {slug:string}) {
  const [step,setStep] = useState(0);
  const trace = catalog[slug];
  if (!trace) return <p className="text-sm text-[#BDB7AE]">An executed reference trace is not yet available for this model. Use the documented blueprint and example tensor lab below.</p>;
  const stage = trace.stages[step];
  return <section aria-label="Executed tensor trace" className="rounded-xl border border-[#45413A] bg-[#282622] p-4 sm:p-6 space-y-4">
    <header><h2 className="text-xl font-semibold text-white">Executed tensor trace</h2><p className="text-sm text-[#BDB7AE]">{trace.variant}. Recorded from an actual PyTorch forward pass on synthetic input with untrained weights; not live inference or a pretrained benchmark.</p></header>
    <p className="text-sm text-[#BDB7AE]">Total parameters: {trace.parameters.toLocaleString('en-US')} · Final output: {trace.output.join(' × ')}</p>
    <div className="flex flex-wrap items-center gap-2"><button type="button" className="p2c-button p2c-button-secondary" onClick={()=>setStep(step-1)} disabled={step===0}>Previous executed layer</button><button type="button" className="p2c-button p2c-button-secondary" onClick={()=>setStep(step+1)} disabled={step===trace.stages.length-1}>Next executed layer</button><span className="text-xs text-[#BDB7AE]">{step+1}/{trace.stages.length}</span></div>
    <label className="block text-sm text-[#BDB7AE]">Select executed layer<select className="block w-full mt-1 bg-[#211F1C] border border-[#645C50] rounded p-2 text-white" value={step} onChange={e=>setStep(Number(e.target.value))}>{trace.stages.map((s,i)=><option key={i} value={i}>{s.name}</option>)}</select></label>
    <div aria-live="polite" className="rounded-lg border border-[#45413A] bg-[#211F1C] p-4"><h3 className="font-semibold text-white">{stage.name}</h3><dl className="grid gap-3 sm:grid-cols-2 mt-3 text-sm"><div><dt className="text-[#BDB7AE]">Input shape</dt><dd className="font-mono">{stage.input.join(' × ')}</dd></div><div><dt className="text-[#BDB7AE]">Output shape</dt><dd className="font-mono text-[#DC9674]">{stage.output.join(' × ')}</dd></div><div><dt className="text-[#BDB7AE]">Parameters</dt><dd>{stage.parameters.toLocaleString('en-US')}</dd></div></dl></div>
  </section>;
}
