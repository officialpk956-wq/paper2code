'use client';
import Link from 'next/link';
import { useEffect, useState } from 'react';
import { apiGet, apiPost, isLoggedIn } from '@/lib/api';
import { PATHS, completedSteps, nextStep, stepKey, type ProgressRow } from './learningPaths';

export default function StructuredPaths() {
  const [selected,setSelected]=useState(PATHS[0].id);
  const [completed,setCompleted]=useState(new Set<string>());
  const [signedIn,setSignedIn]=useState(false);
  const [loading,setLoading]=useState(true);
  const [saving,setSaving]=useState(false);
  const [error,setError]=useState('');
  const [retry,setRetry]=useState(0);
  const path=PATHS.find(p=>p.id===selected)!;
  useEffect(()=>{
    let active=true;
    setLoading(true);setError('');setCompleted(new Set());
    const auth=isLoggedIn();setSignedIn(auth);
    if(!auth){setLoading(false);return;}
    apiGet<ProgressRow[]>('/api/progress/learning_path').then(rows=>{
      if(active){setCompleted(completedSteps(rows));setLoading(false);}
    }).catch(()=>{if(active){setError('Could not load saved progress. Retry to avoid overwriting it.');setLoading(false);}});
    return ()=>{active=false;};
  },[retry]);
  async function toggle(id:string) {
    if(saving||loading||!signedIn||error)return;
    setSaving(true);
    const done=completed.has(id);
    try{
      await apiPost('/api/progress/learning_path/'+encodeURIComponent(id),{status:done?'in_progress':'completed'});
      setCompleted(old=>{const next=new Set(old);if(done)next.delete(id);else next.add(id);return next;});
    }catch{setError('Could not save progress. Retry before making changes.');}
    finally{setSaving(false);}
  }
  const count=path.steps.filter(s=>completed.has(stepKey(path,s))).length;
  const next=nextStep(path,completed);
  return <section aria-labelledby="paths-heading" className="mb-8 rounded-xl border border-[#45413A] bg-[#282622] p-4 sm:p-6 space-y-5">
    <h2 id="paths-heading" className="text-2xl font-bold">Structured learning paths</h2>
    <p className="text-sm text-[#BDB7AE]">Choose a goal and work through a curated sequence. Completion is self-reported; coding grades remain in Dojo.</p>
    <div className="flex flex-wrap gap-2">{PATHS.map(p=><button type="button" key={p.id} aria-pressed={selected===p.id} onClick={()=>setSelected(p.id)} className="rounded border border-[#45413A] px-3 py-2 text-sm aria-pressed:border-[#DC9674]">{p.title}</button>)}</div>
    <h3 className="text-xl font-semibold">{path.title}</h3>
    <p className="text-sm text-[#BDB7AE]">{path.level} · {Math.round(path.steps.reduce((n,s)=>n+s.minutes,0)/60*10)/10} hours estimated · {path.description}</p>
    <progress aria-label="Learning path progress" className="w-full accent-[#DC9674]" value={count} max={path.steps.length}/>
    <p role="status" className="text-sm">{loading?'Loading progress…':count+'/'+path.steps.length+' steps completed'}</p>
    {!signedIn&&!loading&&<p className="text-sm text-[#BDB7AE]">Sign in to save progress across devices. You can preview all steps now.</p>}
    {error&&<div role="alert" className="text-sm text-amber-300">{error} <button type="button" onClick={()=>setRetry(n=>n+1)} className="underline">Retry</button></div>}
    {next&&<Link href={next.href} className="inline-block rounded bg-[#DC9674] px-4 py-2 font-semibold text-[#211F1C]">Continue: {next.title}</Link>}
    <ol className="space-y-3">{path.steps.map((s,i)=><li key={s.id} className="rounded border border-[#45413A] bg-[#211F1C] p-4 flex flex-wrap justify-between gap-3">
      <div className="min-w-0"><Link href={s.href} className="font-semibold text-[#DC9674]">{i+1}. {s.title}</Link><p className="text-sm text-[#BDB7AE]">{s.objective} · {s.minutes} min</p></div>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={completed.has(stepKey(path,s))} disabled={loading||saving||!signedIn||!!error} onChange={()=>toggle(stepKey(path,s))}/> Mark complete</label>
    </li>)}</ol>
  </section>;
}
