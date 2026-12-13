'use client';

import Link from 'next/link';
import { useEffect, useState } from 'react';
import { CAPSTONES, completion, readEvidence, report, type Capstone, type Evidence } from './capstones';

function Project({ project }: { project: Capstone }) {
  const [evidence,setEvidence] = useState<Evidence>({});
  const [loaded,setLoaded] = useState(false);
  const [notice,setNotice] = useState('');
  const key = 'p2c-capstone-v1:'+project.id;
  useEffect(() => {
    try { setEvidence(readEvidence(localStorage.getItem(key),project)); }
    catch { setNotice('Browser storage is unavailable; notes are temporary.'); }
    setLoaded(true);
  },[key,project]);
  function save(id:string,value:string) {
    const next={...evidence,[id]:value.slice(0,4000)};
    setEvidence(next);
    try { localStorage.setItem(key,JSON.stringify(next)); setNotice('Saved on this device.'); }
    catch {setNotice('Could not save locally; notes are temporary.');}
  }
  const count=completion(project,evidence);
  function download() {
    const url=URL.createObjectURL(new Blob([report(project,evidence)],{type:'text/markdown;charset=utf-8'}));
    const a=document.createElement('a'); a.href=url; a.download=project.id+'-research-report.md'; a.click();
    setTimeout(()=>URL.revokeObjectURL(url),0);
  }
  return <div className="space-y-5">
    <h3 className="text-xl font-semibold">{project.title}</h3>
    <p className="text-[#BDB7AE]">{project.question}</p>
    <div className="flex flex-wrap justify-between gap-2 text-sm"><span>{project.hours}</span><span>{count}/5 evidence notes recorded</span></div>
    <progress aria-label="Evidence recorded" className="w-full accent-[#DC9674]" value={count} max={project.milestones.length}/>
    <p className="text-sm text-[#BDB7AE]">Self-reported milestones, not verified grades. Dojo evaluates code separately. Notes are stored only in this browser; avoid entering credentials or private data.</p>
    <ol className="space-y-4">{project.milestones.map((m,i)=><li key={m.id} className="rounded-lg border border-[#45413A] bg-[#211F1C] p-4 space-y-3">
      <h4 className="font-semibold">{i+1}. {m.title}</h4>
      <p className="text-sm">{m.task}</p>
      <Link href={m.href} className="inline-block rounded border border-[#DC9674] px-3 py-2 text-sm text-[#DC9674]">{m.link}</Link>
      <label className="block text-sm text-[#BDB7AE]">{m.evidence}
        <textarea disabled={!loaded} maxLength={4000} value={evidence[m.id]||''} onChange={e=>save(m.id,e.target.value)} rows={3} className="mt-2 w-full rounded border border-[#45413A] bg-[#282622] p-2 text-white" placeholder="Record evidence here"/>
      </label>
    </li>)}</ol>
    <button type="button" className="rounded border border-[#DC9674] px-3 py-2 text-sm" onClick={download} disabled={!loaded}>Download research report</button>
    <p role="status" className="text-sm text-[#BDB7AE]">{notice}</p>
  </div>;
}

export default function ResearchCapstones() {
  const [selected,setSelected]=useState(CAPSTONES[0].id);
  const project=CAPSTONES.find(c=>c.id===selected)!;
  return <section aria-labelledby="capstones-heading" className="mb-8 rounded-xl border border-[#45413A] bg-[#282622] p-4 sm:p-6 space-y-5">
    <h2 id="capstones-heading" className="text-2xl font-bold">Research capstones</h2>
    <p className="text-sm text-[#BDB7AE]">Reproduce small research primitives through reading, mathematics, implementation, controlled evaluation and reporting.</p>
    <div className="flex flex-wrap gap-2">{CAPSTONES.map(c=><button key={c.id} type="button" aria-pressed={selected===c.id} onClick={()=>setSelected(c.id)} className="rounded border border-[#45413A] px-3 py-2 text-sm aria-pressed:border-[#DC9674] aria-pressed:text-[#DC9674]">{c.title}</button>)}</div>
    <Project key={project.id} project={project}/>
  </section>;
}
