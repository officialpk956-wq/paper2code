'use client';

import { useEffect, useRef, useState } from 'react';
import { diagramCheckpoints, descriptionSteps, type ArchitectureBlueprint } from './architectureSource';

export default function DocumentedArchitecture({ blueprint }: { blueprint: ArchitectureBlueprint }) {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const activeRef = useRef<HTMLElement | null>(null);
  const rows = blueprint.text.replace(/\t/g, '    ').split(/\r?\n/);
  const checkpoints = blueprint.kind === 'diagram' ? diagramCheckpoints(blueprint.text) : [];
  const stages = blueprint.kind === 'description' ? descriptionSteps(blueprint.text) : [];
  const count = blueprint.kind === 'diagram' ? checkpoints.length : stages.length;
  useEffect(() => {
    if (!playing || count < 2) return;
    const timer = window.setTimeout(() => {
      if (step >= count - 1) setPlaying(false);
      else setStep(step + 1);
    }, 1100);
    return () => window.clearTimeout(timer);
  }, [playing, step, count]);
  useEffect(() => {
    if (!playing || !activeRef.current) return;
    const active = activeRef.current;
    const panel = active.closest<HTMLElement>('[data-architecture-panel]');
    if (panel) {
      const bounds = panel.getBoundingClientRect();
      const item = active.getBoundingClientRect();
      if (item.top < bounds.top) panel.scrollTop += item.top - bounds.top;
      else if (item.bottom > bounds.bottom) panel.scrollTop += item.bottom - bounds.bottom;
    }
  }, [step, playing]);
  const move = (next: number) => { setPlaying(false); setStep(next); };
  return <section aria-label="Documented architecture" className="min-w-0 rounded-xl border border-[#45413A] bg-[#282622] p-4 sm:p-5">
    <header className="mb-4 flex flex-wrap items-start justify-between gap-3">
      <div><h3 className="text-base font-semibold text-white">Model architecture</h3><p className="mt-1 text-sm text-[#BDB7AE]">{blueprint.kind === 'diagram' ? 'Original topology and tensor labels. Highlights follow the documented reading order.' : 'Layer walkthrough from this model’s documentation.'}</p></div>
      <span className="rounded border border-[#45413A] px-2 py-1 text-xs text-[#BDB7AE]">{blueprint.kind === 'diagram' ? 'Topology' : 'Layer details'}</span>
    </header>
    {count > 0 && <div className="mb-4 flex flex-wrap items-center gap-2" aria-label="Architecture playback">
      <button type="button" className="p2c-button p2c-button-secondary" onClick={() => move(0)}>Reset</button>
      <button type="button" className="p2c-button p2c-button-secondary" disabled={step===0} onClick={() => move(step-1)}>Previous</button>
      <button type="button" className="p2c-button p2c-button-primary" disabled={count<2} onClick={() => {if (!playing && step===count-1) setStep(0);setPlaying(!playing);}}>{playing?'Pause':'Play walkthrough'}</button>
      <button type="button" className="p2c-button p2c-button-secondary" disabled={step>=count-1} onClick={() => move(step+1)}>Next</button>
      <span className="text-sm text-[#BDB7AE]" aria-live="polite">{step+1} / {count}</span>
    </div>}
    {blueprint.kind === 'diagram' ? <div data-architecture-panel className="architecture-source max-h-[560px] overflow-y-auto" tabIndex={0} aria-label="Scrollable architecture diagram"><div className="w-max min-w-full" style={{fontFamily:'var(--font-mono)'}}>{rows.map((row,i) => {
      const checkpoint = checkpoints.indexOf(i);
      const current = checkpoint === step;
      return <div key={i} ref={current ? el => {activeRef.current=el;} : undefined} className={current?'architecture-source-active rounded-sm':'text-[#F0EDE6]'} style={{minHeight:'1.65em'}}>{checkpoint>=0?<button type="button" className="text-left whitespace-pre text-inherit transition-colors hover:text-[#DC9674]" aria-current={current?'step':undefined} onClick={()=>move(checkpoint)}>{row.split(/(\[[^\]]+\])/g).map((part,j)=>part.startsWith('[')&&part.endsWith(']')?<span key={j} className="architecture-node-label">{part}</span>:part)}</button>:row||' '}</div>;
    })}</div></div> : <ol data-architecture-panel className="grid gap-2 max-h-[560px] overflow-y-auto">{stages.map((stage,i)=><li key={i} ref={i===step?el=>{activeRef.current=el;}:undefined}><button type="button" aria-current={i===step?'step':undefined} onClick={()=>move(i)} className={'w-full rounded-lg border p-3 text-left text-sm leading-relaxed whitespace-normal break-words transition-colors '+(i===step?'border-[#DC9674] bg-[#3A2E27] text-white':'border-[#45413A] bg-[#211F1C] text-[#BDB7AE]')}><span className="mr-2 text-xs tabular-nums text-[#DC9674]">{String(i+1).padStart(2,'0')}</span>{stage}</button></li>)}</ol>}
    <p className="mt-3 text-xs text-[#BDB7AE]">Educational walkthrough, not a live inference simulation.</p>
  </section>;
}
