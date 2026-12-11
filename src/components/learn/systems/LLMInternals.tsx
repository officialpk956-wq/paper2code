'use client';
import {useState} from 'react';
import {attention,kvCacheBytes,weightedValue} from './labMath';
const tokens=['The','model','learns','patterns'];
const values=[1,3,-2,4];
export default function LLMInternals(){
  const [position,setPosition]=useState(2);
  const [temperature,setTemperature]=useState(1);
  const [scores,setScores]=useState([1,2,0,3]);
  const [context,setContext]=useState(2048);
  const [heads,setHeads]=useState(8);
  const [precision,setPrecision]=useState(2);
  const weights=attention(scores,temperature,position);
  return <section aria-label="LLM internals lab" className="studio-lab rounded-2xl border border-[#344957] bg-[#192733] p-5 mb-8 space-y-4">
    <h2 className="text-xl font-bold">LLM internals lab</h2>
    <p className="text-sm text-[#B6C6D0]">Explore a single causal attention head with synthetic logits and scalar values, then estimate KV-cache memory. These are educational calculations, not live model inference.</p>
    <h3 className="font-semibold">Causal attention</h3>
    <label>Query position<select className="ml-2 bg-[#101922] border rounded p-2" value={position} onChange={e=>setPosition(Number(e.target.value))}>{tokens.map((t,i)=><option value={i} key={t}>{t}</option>)}</select></label>
    <label className="block">Attention temperature: {temperature.toFixed(1)}<input type="range" className="block w-full" min={0.2} max={3} step={0.1} value={temperature} onChange={e=>setTemperature(Number(e.target.value))}/></label>
    {tokens.map((t,i)=><div key={t} className="grid sm:grid-cols-3 gap-2 items-center"><label>{t} logit: {scores[i]}<input type="range" className="block w-full" min={-5} max={5} step={1} value={scores[i]} onChange={e=>setScores(old=>old.map((v,j)=>i===j?Number(e.target.value):v))}/></label><div className="h-3 bg-[#344957] rounded overflow-hidden"><div className="h-full bg-[#E5A17F] motion-safe:transition-all" style={{width:weights[i]*100+'%'}}/></div><span>{i>position?'Masked':(weights[i]*100).toFixed(1)+'%'} · value {values[i]}</span></div>)}
    <p aria-live="polite">Weighted output: {weightedValue(weights,values).toFixed(3)} · Total probability: {weights.reduce((a,b)=>a+b,0).toFixed(3)}</p>
    <h3 className="font-semibold border-t border-[#344957] pt-4">KV-cache memory</h3>
    <p className="text-sm text-[#B6C6D0]">One sequence, 32 layers, head dimension 128. Formula: 2 × tokens × layers × KV heads × head dimension × bytes.</p>
    <label className="block">Context tokens: {context}<input type="range" className="block w-full" min={512} max={32768} step={512} value={context} onChange={e=>setContext(Number(e.target.value))}/></label>
    <label>KV heads<select className="ml-2 bg-[#101922] border rounded p-2" value={heads} onChange={e=>setHeads(Number(e.target.value))}>{[1,2,4,8,16,32].map(n=><option key={n}>{n}</option>)}</select></label>
    <label className="block">Bytes per element<select className="ml-2 bg-[#101922] border rounded p-2" value={precision} onChange={e=>setPrecision(Number(e.target.value))}><option value={1}>1 (8-bit)</option><option value={2}>2 (16-bit)</option><option value={4}>4 (32-bit)</option></select></label>
    <p aria-live="polite" className="text-[#E5A17F] font-bold">Estimated cache: {(kvCacheBytes(context,32,heads,128,precision)/1048576).toFixed(1)} MiB</p>
  </section>;
}
