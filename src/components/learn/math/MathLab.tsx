'use client';

import { useState } from 'react';
import Link from 'next/link';
import { apiPost } from '@/lib/api';
import { LABS, dot, derivative, bernoulli, gradientTrace, tensorMultiply, softmax } from './mathCalculations';

const fmt = (n: number) => Number(n.toFixed(4)).toString();
type Lab = typeof LABS[number];

function Experiment({ lab }: { lab: Lab }) {
  const [values, setValues] = useState<number[]>([...lab.defaults]);
  const [framework, setFramework] = useState<'numpy' | 'torch'>('numpy');
  const [answer, setAnswer] = useState('');
  const [busy, setBusy] = useState(false);
  const [session, setSession] = useState<string | null>(null);
  const [a, b = 0] = values;
  const points = lab.id === 'optimization' ? gradientTrace(a, b).map(x => x*x) :
    lab.id === 'probability' ? [1-a, a] : lab.id === 'softmax' ? softmax([a,b,0]) :
    lab.id === 'tensor' ? tensorMultiply(a,b) : lab.id === 'linear' ? [a*2,b*3] : Array.from({length: 21}, (_, i) => ((i-10)/2)**2);
  const results = lab.id === 'linear' ? [['Dot product', dot(a,b)]] :
    lab.id === 'calculus' ? [['Function value', a*a], ['Gradient', derivative(a)]] :
    lab.id === 'probability' ? [['Mean', bernoulli(a).mean], ['Variance', bernoulli(a).variance]] :
    lab.id === 'optimization' ? [['Initial loss', a*a], ['Final loss', points[points.length-1]]] :
    lab.id === 'tensor' ? tensorMultiply(a,b).map((x,i) => ['Output '+(i+1), x]) :
    [['Target probability', points[0]], ['Cross-entropy', -Math.log(points[0])]];
  const max = Math.max(1, ...points.map(Math.abs));
  async function explain() {
    setBusy(true);
    setAnswer('');
    try {
      const result = await apiPost<{answer:string;session_id:string}>('/api/tutor/messages', {
        session_id: session, context_type: 'mathematics',
        context_data: { mode: 'math', topic: lab.title, concept: lab.formula },
        query: 'Explain the derivation and numerical example for '+lab.title+' with inputs '+values.join(', ')+'.',
      }, 60000);
      setAnswer(result.answer); setSession(result.session_id);
    } catch { setAnswer('Tutor unavailable. Sign in or try again later.'); }
    finally { setBusy(false); }
  }
  return <div className="space-y-5">
    <p className="text-sm text-[#BDB7AE]">{lab.description}</p>
    <div className="grid gap-5 md:grid-cols-2">
      <div className="space-y-4">
        {lab.labels.map((label,i) => <label key={label} className="block text-sm">
          <span className="flex justify-between">{label}<output>{fmt(values[i])}</output></span>
          <input className="w-full accent-[#DC9674]" type="range" min={lab.ranges[i][0]} max={lab.ranges[i][1]} step={lab.ranges[i][2]} value={values[i]} onChange={e => {setValues(old => old.map((v,j) => j === i ? Number(e.target.value) : v));setAnswer('');}} />
        </label>)}
        <button type="button" className="rounded border border-[#45413A] px-3 py-2 text-sm" onClick={() => {setValues([...lab.defaults]);setAnswer('');}}>Reset parameters</button>
        <p className="rounded bg-[#211F1C] p-3 font-mono text-sm break-words">{lab.formula}</p>
      </div>
      <div className="rounded bg-[#211F1C] p-4">
        <div className="flex flex-wrap gap-4" aria-live="polite">{results.map(([label,value]) => <div key={label}><p className="text-xs text-[#BDB7AE]">{label}</p><p className="text-xl font-semibold tabular-nums">{fmt(Number(value))}</p></div>)}</div>
        <svg role="img" aria-label={lab.id === 'calculus' ? 'Quadratic function and tangent' : 'Numerical values chart'} viewBox="0 0 300 150" className="mt-4 w-full">
          <path d="M 0 75 H 300" stroke="#777" />
          {lab.id === 'calculus' ? <>
            <polyline points={points.map((p,i) => (i*15)+','+(135-p*4)).join(' ')} fill="none" stroke="#DC9674" strokeWidth="2" />
            <line x1={150+a*30-25} y1={135-a*a*4+derivative(a)*25*4/30} x2={150+a*30+25} y2={135-a*a*4-derivative(a)*25*4/30} stroke="#7DB37D" strokeWidth="2" />
            <circle cx={150+a*30} cy={135-a*a*4} r="4" fill="#fff" />
          </> : points.map((p,i) => <rect key={i} x={i*300/points.length+3} y={p>=0?75-65*p/max:75} width={300/points.length-6} height={65*Math.abs(p)/max} fill={p>=0?'#DC9674':'#7DB37D'} />)}
        </svg>
        <p className="text-xs text-[#BDB7AE] break-words">Values: {points.map(fmt).join(' · ')}</p>
        {lab.id === 'optimization' && b >= 1 && <p className="text-sm text-amber-300">This step size may oscillate or diverge.</p>}
      </div>
    </div>
    <div className="flex flex-wrap gap-2">
      {(['numpy','torch'] as const).map(f => <button type="button" key={f} aria-pressed={framework===f} className="rounded border border-[#45413A] px-3 py-2 text-sm aria-pressed:border-[#DC9674]" onClick={() => setFramework(f)}>{f === 'numpy' ? 'NumPy' : 'PyTorch'}</button>)}
    </div>
    <pre className="overflow-x-auto rounded bg-[#211F1C] p-4 text-sm"><code>{framework === 'numpy' ? 'import numpy as np' : 'import torch'}{'\n'}a, b = {fmt(a)}, {fmt(b)}{'\n'}{lab[framework]}</code></pre>
    <div className="flex flex-wrap gap-3 items-center">
      {lab.problem && <Link className="rounded border border-[#DC9674] px-3 py-2 text-sm" href={'/dojo/'+lab.problem}>Practice in Dojo</Link>}
      <button type="button" disabled={busy} className="rounded border border-[#45413A] px-3 py-2 text-sm" onClick={explain}>{busy?'Thinking…':'Explain with AI tutor'}</button>
    </div>
    <p role="status" className="whitespace-pre-wrap text-sm break-words">{answer}</p>
  </div>;
}

export default function MathLab() {
  const [selected, setSelected] = useState<Lab['id']>('linear');
  const lab = LABS.find(l => l.id === selected)!;
  return <section aria-labelledby="math-lab-title" className="rounded-xl border border-[#45413A] bg-[#282622] p-4 sm:p-6 space-y-5">
    <h2 id="math-lab-title" className="text-2xl font-bold">Interactive mathematics lab</h2>
    <p className="text-sm text-[#BDB7AE]">Experiment with the numbers, compare the equation with code, then practice.</p>
    <div className="flex flex-wrap gap-2">{LABS.map(l => <button type="button" key={l.id} aria-pressed={selected===l.id} onClick={()=>setSelected(l.id)} className="rounded border border-[#45413A] px-3 py-2 text-sm aria-pressed:border-[#DC9674] aria-pressed:text-[#DC9674]">{l.title}</button>)}</div>
    <Experiment key={lab.id} lab={lab}/>
  </section>;
}
