'use client';
import {useState} from 'react';
import {STAGES,PRESETS,evaluatePipeline,type Stage} from './labMath';
export default function SystemCanvas(){
  const [nodes,setNodes]=useState<Stage[]>([...PRESETS.RAG]);
  const [replicas,setReplicas]=useState(2);
  const [requests,setRequests]=useState(20);
  const result=evaluatePipeline(nodes,replicas,requests);
  function move(i:number,dir:number){setNodes(old=>{const next=[...old];const j=i+dir;if(j<0||j>=next.length)return old;[next[i],next[j]]=[next[j],next[i]];return next;});}
  return <section aria-label="ML system design canvas" className="studio-lab mb-8 rounded-2xl border border-[#344957] bg-[#192733] p-5 space-y-4">
    <h2 className="text-xl font-bold">ML system design canvas</h2>
    <p className="text-sm text-[#B6C6D0]">Build an ordered pipeline, check dependencies, and explore illustrative capacity. Estimates assume independent serial stages, equal replicas at each stage and no queueing or network overhead.</p>
    <div className="flex flex-wrap gap-2">{Object.entries(PRESETS).map(([name,steps])=><button key={name} className="rounded border border-[#E5A17F] px-3 py-2" onClick={()=>setNodes([...steps])}>{name} preset</button>)}</div>
    <div className="flex flex-wrap gap-2">{STAGES.map(s=><button key={s.id} disabled={nodes.includes(s.id)} className="rounded border border-[#344957] px-3 py-2 disabled:opacity-40" onClick={()=>setNodes(old=>[...old,s.id])}>Add {s.label}</button>)}</div>
    <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_240px]"><div className="rounded-xl border border-[#344957] p-4 bg-[#101922]"><h3 className="mb-3 font-semibold">Pipeline flow</h3><ol className="grid gap-3">{nodes.map((id,i)=>{const s=STAGES.find(x=>x.id===id)!;return <li key={id} className="flex flex-wrap items-center gap-2 rounded-lg border border-[#344957] p-3"><span className="text-[#E5A17F]">{i+1}</span><span className="flex-1">{s.label} · {s.ms} ms</span><button aria-label={'Move '+s.label+' earlier'} disabled={!i} onClick={()=>move(i,-1)} className="px-2 disabled:opacity-30">↑</button><button aria-label={'Move '+s.label+' later'} disabled={i===nodes.length-1} onClick={()=>move(i,1)} className="px-2 disabled:opacity-30">↓</button><button aria-label={'Remove '+s.label} onClick={()=>setNodes(old=>old.filter(n=>n!==id))} className="px-2">Remove</button></li>;})}</ol></div><aside className="space-y-4 rounded-xl border border-[#344957] p-4"><h3 className="font-semibold">Capacity inspector</h3>
    <div className="grid gap-4"><label>Replicas per stage: {replicas}<input className="block w-full" type="range" min={1} max={16} value={replicas} onChange={e=>setReplicas(Number(e.target.value))}/></label><label>Requests/sec: {requests}<input className="block w-full" type="range" min={1} max={200} value={requests} onChange={e=>setRequests(Number(e.target.value))}/></label></div>
    <div aria-live="polite" className="grid gap-3 text-sm"><p>Service latency: {result.latency} ms</p><p>Capacity: {result.capacity.toFixed(1)} req/s</p><p>Utilization: {(result.utilization*100).toFixed(0)}%</p></div>
    {result.utilization>=1&&<p className="text-[#E5A17F]">Demand meets or exceeds modeled capacity. Add replicas or reduce demand.</p>}
    <div aria-live="polite">{result.errors.length?<ul className="list-disc pl-5 text-[#E5A17F]">{result.errors.map(e=><li key={e}>{e}</li>)}</ul>:<p className="text-[#7DB37D]">Pipeline dependency checks passed.</p>}</div></aside></div>
  </section>;
}
