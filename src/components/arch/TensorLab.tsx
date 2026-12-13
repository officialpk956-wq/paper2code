'use client';

import { useEffect, useState } from 'react';
import { defaults, tensorStages, type LabConfig, type LabMode } from './tensorMath';

const modes: { value: LabMode; label: string }[] = [{value:'convolution',label:'Convolution'}, {value:'attention',label:'Self-attention'}, {value:'linear',label:'Dense layer'}];
const labels: Record<keyof LabConfig,string> = {batch:'Batch size',size:'Spatial size / tokens',channels:'Input channels / model width',width:'Output channels / features',kernel:'Kernel size',stride:'Stride',padding:'Padding',heads:'Attention heads'};

export default function TensorLab({ initialMode = 'linear' }: { initialMode?: LabMode }) {
  const [mode,setMode] = useState(initialMode);
  const [config,setConfig] = useState(defaults);
  const [step,setStep] = useState(0);
  const [playing,setPlaying] = useState(false);
  let stages: ReturnType<typeof tensorStages> = [];
  let error = '';
  try { stages = tensorStages(mode,config); } catch (e) { error = e instanceof Error ? e.message : 'Invalid configuration'; }
  const count = stages.length;
  const selected = stages[Math.min(step,Math.max(0,count-1))];
  useEffect(() => {
    if (!playing || !count) return;
    const timer = window.setTimeout(() => { if (step >= count-1) setPlaying(false); else setStep(step+1); },1200);
    return () => window.clearTimeout(timer);
  },[playing,step,count]);
  const move = (next:number) => {setPlaying(false);setStep(next);};
  const fields: (keyof LabConfig)[] = mode==='convolution'?['batch','size','channels','width','kernel','stride','padding']:mode==='attention'?['batch','size','channels','heads']:['batch','channels','width'];
  return <section aria-label="Tensor shape lab" className="rounded-xl border border-[#45413A] bg-[#282622] p-4 sm:p-6 space-y-5">
    <header><p className="text-xs uppercase tracking-wider text-[#DC9674]">Interactive experiment</p><h2 className="text-xl font-semibold text-white mt-1">Tensor shape lab</h2><p className="text-sm text-[#BDB7AE] mt-2">Explore a configurable example operation alongside the documented model. Shapes and parameter counts are calculated, not inferred from model weights.</p></header>
    <div className="flex flex-wrap gap-2" aria-label="Operation">{modes.map(m=><button key={m.value} type="button" aria-pressed={mode===m.value} className={`p2c-button ${mode===m.value?'p2c-button-primary':'p2c-button-secondary'}`} onClick={()=>{setMode(m.value);setConfig(defaults);move(0);}}>{m.label}</button>)}</div>
    <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">{fields.map(field=><label key={field} className="text-xs text-[#BDB7AE] flex flex-col gap-1">{labels[field]}<input type="number" min={field==='padding'?0:1} max={256} step={1} value={Number.isNaN(config[field])?'':config[field]} onChange={e=>{setConfig(old=>({...old,[field]:e.target.valueAsNumber}));move(0);}} className="min-w-0 w-full rounded border border-[#645C50] bg-[#211F1C] p-2 text-white"/></label>)}</div>
    <button type="button" className="p2c-button p2c-button-secondary" onClick={()=>{setConfig(defaults);move(0);}}>Reset dimensions</button>
    {error ? <p role="alert" className="text-[#F1A494]">{error}</p> : selected && <>
      <div className="flex flex-wrap gap-2 items-center"><button type="button" className="p2c-button p2c-button-secondary" disabled={step===0} onClick={()=>move(step-1)}>Previous layer</button><button type="button" className="p2c-button p2c-button-primary" onClick={()=>{if (!playing && step===count-1) setStep(0);setPlaying(!playing);}}>{playing?'Pause flow':'Play tensor flow'}</button><button type="button" className="p2c-button p2c-button-secondary" disabled={step===count-1} onClick={()=>move(step+1)}>Next layer</button><span className="text-xs text-[#BDB7AE]">{step+1}/{count}</span></div>
      <ol className="flex flex-wrap gap-2">{stages.map((stage,i)=><li key={stage.name}><button type="button" aria-current={i===step?'step':undefined} onClick={()=>move(i)} className={`rounded border px-3 py-2 text-left text-sm motion-safe:transition-colors ${i===step?'border-[#DC9674] bg-[#3A2E27] text-white':'border-[#45413A] text-[#BDB7AE]'}`}>{i+1}. {stage.name}</button></li>)}</ol>
      <div className="rounded-lg bg-[#211F1C] border border-[#45413A] p-4" aria-live="polite"><h3 className="font-semibold text-white">{selected.name}</h3><p className="text-[#DC9674] font-mono mt-2 break-words">{selected.shape.join(' × ')}</p><div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mt-4">{selected.shape.map((dim,i)=><div key={i} className="border border-[#645C50] rounded p-2"><div className="text-xs text-[#BDB7AE]">{selected.axes[i]}</div><div className="text-lg font-mono text-white">{dim}</div><div aria-hidden="true" className="h-1 mt-2 rounded bg-[#45413A]"><div className="h-full rounded bg-[#DC9674] motion-safe:transition-all" style={{width:`${Math.max(5,dim/Math.max(...selected.shape)*100)}%`}}/></div></div>)}</div><p className="mt-4 text-sm text-[#BDB7AE]">{selected.explanation}</p><p className="mt-2 font-mono text-sm text-white">{selected.formula}</p><dl className="grid grid-cols-2 gap-3 mt-4 text-sm"><div><dt className="text-[#BDB7AE]">Tensor elements</dt><dd>{selected.shape.reduce((a,b)=>a*b,1).toLocaleString('en-US')}</dd></div><div><dt className="text-[#BDB7AE]">Layer parameters</dt><dd>{selected.parameters.toLocaleString('en-US')}</dd></div><div><dt className="text-[#BDB7AE]">Example parameters</dt><dd>{stages.reduce((a,b)=>a+b.parameters,0).toLocaleString('en-US')}</dd></div><div><dt className="text-[#BDB7AE]">Output shape</dt><dd>{stages[count-1].shape.join(' × ')}</dd></div></dl></div>
    </>}
  </section>;
}


