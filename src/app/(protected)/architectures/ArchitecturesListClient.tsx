'use client';

import { useState } from 'react';
import Link from 'next/link';
import { ARCHITECTURES } from '@/data/content/architectures';


import StaggerList from '@/components/StaggerList';
import { Reveal } from '@/components/anim';

export default function ArchitecturesListClient() {
  const [active, setActive] = useState('All');
  const [search, setSearch] = useState('');
  
  const categories = ['All', ...Array.from(new Set(ARCHITECTURES.map(a => a.category)))];
  
  const filtered = ARCHITECTURES.filter(a => {
    if (active !== 'All' && a.category !== active) return false;
    if (search && !a.name.toLowerCase().includes(search.toLowerCase())) return false;
    return true;
  });

  const getDifficultyColor = (diff: string) => {
    switch(diff) {
      case 'Beginner': return '#7DB37D';
      case 'Intermediate': return '#D2A64A';
      case 'Advanced': return '#CF6F66';
      case 'Expert': return '#D4825E';
      default: return '#787269';
    }
  };

  return (
    <div className="min-h-screen bg-transparent text-white">
      {/* HEADER */}
      <div className="border-b border-[#383530] bg-[#262421] px-8 py-6">
        <div className="flex flex-wrap justify-between items-center gap-4 mb-4">
          <Reveal>
            <p className="mt-1 text-[13px] text-[#B3AEA8]">
              {filtered.length} of {ARCHITECTURES.length} architectures
            </p>
          </Reveal>
          <input
            type="text"
            placeholder="Search architectures..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-[240px] bg-[#262421] border border-[#383530] rounded-lg px-3 py-2 text-[13px] text-white placeholder:text-[#787269] focus:outline-none focus:border-[#D4825E]/40"
          />
        </div>
        <div className="mb-4 flex flex-wrap gap-4 text-sm text-[#D4825E]">
          <Link href="/architectures/compare" className="hover:underline">Compare architectures</Link>
          <Link href="/model-viz" className="hover:underline">Visualize your own model</Link>
        </div>
        <div className="flex flex-wrap gap-2">
          {categories.map(c => (
            <button key={c} type="button" onClick={() => setActive(c)}
              className={'rounded px-3 py-1 text-[11px] font-medium border transition-colors ' +
                (c === active
                  ? 'bg-[#D4825E] border-[#D4825E] text-black'
                  : 'border-[#383530] text-[#B3AEA8] hover:text-white hover:border-[#38523E]')}>
              {c}
            </button>
          ))}
        </div>
      </div>

      {/* GRID */}
      <StaggerList className="mx-auto max-w-7xl px-8 py-8 grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
        {filtered.map(a => (
          <div key={a.slug} className="relative h-full">
            <Link href={`/architectures/${a.slug}`} className="block h-full">
              <div
                className="flex flex-col rounded-xl border border-[#383530] bg-[#262421] p-4 hover:border-[#D4825E]/40 transition-colors h-full"
              >
                <div className="flex items-center justify-between mb-3">
                  <span className="text-[10px] text-[#787269]">{a.year}</span>
                  <span className="text-[10px] px-2 py-0.5 rounded-md font-medium" style={{ backgroundColor: `${getDifficultyColor(a.difficulty)}20`, color: getDifficultyColor(a.difficulty) }}>
                    {a.difficulty}
                  </span>
                </div>
                <div className="text-[14px] font-bold text-white">{a.name}</div>
                <div className="mt-1 text-[11px] leading-relaxed text-[#B3AEA8] line-clamp-2 flex-1">{a.keyInnovation}</div>
                <div className="mt-3">
                  <span className="rounded-md bg-[#262421] border border-[#383530] px-2 py-0.5 text-[10px] text-[#B3AEA8]">
                    {a.category}
                  </span>
                </div>
              </div>
            </Link>
          </div>
        ))}
        {filtered.length === 0 && (
          <div className="col-span-full py-20 text-center text-[#787269] border border-[#383530] border-dashed rounded-xl">
            No results found.
          </div>
        )}
      </StaggerList>
    </div>
  );
}
