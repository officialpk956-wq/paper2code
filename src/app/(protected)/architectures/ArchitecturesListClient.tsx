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
      case 'Expert': return '#DC9674';
      default: return '#BDB7AE';
    }
  };

  return (
    <div className="min-h-screen bg-transparent text-white">
      {/* HEADER */}
      <div className="border-b border-[#45413A] bg-[#282622] px-4 sm:px-8 py-6">
        <div className="flex flex-wrap justify-between items-center gap-4 mb-4">
          <Reveal>
            <p className="mt-1 text-sm text-[#BDB7AE]">
              {filtered.length} of {ARCHITECTURES.length} architectures
            </p>
          </Reveal>
          <input
            type="text"
            aria-label="Search architectures"
            placeholder="Search architectures..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-[240px] bg-[#282622] border border-[#45413A] rounded-lg px-3 py-2 text-sm text-white placeholder:text-[#BDB7AE] focus:outline-none focus:border-[#DC9674]/40"
          />
        </div>
        <div className="mb-4 flex flex-wrap gap-4 text-sm text-[#DC9674]">
          <Link href="/architectures/compare" className="hover:underline">Compare architectures</Link>
          <Link href="/model-viz" className="hover:underline">Visualize your own model</Link>
        </div>
        <div className="flex flex-wrap gap-2">
          {categories.map(c => (
            <button key={c} type="button" aria-pressed={c === active} onClick={() => setActive(c)}
              className={'rounded px-3 py-1 text-xs font-medium border transition-colors ' +
                (c === active
                  ? 'bg-[#DC9674] border-[#DC9674] text-black'
                  : 'border-[#45413A] text-[#BDB7AE] hover:text-white hover:border-[#38523E]')}>
              {c}
            </button>
          ))}
        </div>
      </div>

      {/* GRID */}
      <StaggerList className="mx-auto max-w-7xl px-4 sm:px-8 py-8 grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 xl:grid-cols-4 gap-4">
        {filtered.map(a => (
          <div key={a.slug} className="relative h-full">
            <Link href={`/architectures/${a.slug}`} className="block h-full">
              <div
                className="flex flex-col rounded-xl border border-[#45413A] bg-[#282622] p-4 hover:border-[#DC9674]/40 transition-colors h-full"
              >
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs text-[#BDB7AE]">{a.year}</span>
                  <span className="text-xs px-2 py-0.5 rounded-md font-medium" style={{ backgroundColor: `${getDifficultyColor(a.difficulty)}20`, color: getDifficultyColor(a.difficulty) }}>
                    {a.difficulty}
                  </span>
                </div>
                <div className="text-[14px] font-bold text-white">{a.name}</div>
                <div className="mt-1 text-xs leading-relaxed text-[#BDB7AE] line-clamp-2 flex-1">{a.keyInnovation}</div>
                <div className="mt-3">
                  <span className="rounded-md bg-[#282622] border border-[#45413A] px-2 py-0.5 text-xs text-[#BDB7AE]">
                    {a.category}
                  </span>
                </div>
              </div>
            </Link>
          </div>
        ))}
        {filtered.length === 0 && (
          <div className="col-span-full py-20 text-center text-[#BDB7AE] border border-[#45413A] border-dashed rounded-xl">
            No results found.
          </div>
        )}
      </StaggerList>
    </div>
  );
}
