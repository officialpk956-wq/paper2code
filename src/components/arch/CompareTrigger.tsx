'use client';

import React, { useState } from 'react';
import { ARCHITECTURES } from '@/data/content/architectures';
import Link from 'next/link';
import { Icon } from '@/components/ui/Icon';

export default function CompareTrigger({ currentSlug }: { currentSlug: string }) {
  const [isOpen, setIsOpen] = useState(false);
  const [selected, setSelected] = useState('');

  if (!isOpen) {
    return (
      <button 
        onClick={() => setIsOpen(true)}
        className="mt-6 flex items-center gap-2 text-[12px] text-[#B3AEA8] hover:text-white transition-colors p-2 rounded-md hover:bg-[#262421] w-full"
      >
        Compare Architecture
      </button>
    );
  }

  return (
    <div className="mt-6 bg-[#262421] border border-[#383530] rounded-md p-3">
      <div className="text-[11px] font-bold text-[#B3AEA8] uppercase tracking-wider mb-2 flex items-center gap-2">
        Compare With
      </div>
      <select 
        className="w-full bg-[#211F1C] border border-[#383530] text-white text-[12px] p-2 rounded-md mb-3 focus:outline-none focus:border-[#D4825E]"
        value={selected}
        onChange={(e) => setSelected(e.target.value)}
      >
        <option value="" disabled>Select architecture...</option>
        {ARCHITECTURES.map(a => {
          if (a.slug === currentSlug) return null;
          return (
            <option key={a.slug} value={a.slug}>
              {a.name} ({a.year})
            </option>
          );
        })}
      </select>
      
      <div className="flex justify-end gap-2">
        <button 
          onClick={() => setIsOpen(false)}
          className="text-[11px] text-[#B3AEA8] hover:text-white px-2 py-1"
        >
          Cancel
        </button>
        {selected ? (
          <Link 
            href={`/architectures/compare?aName=${currentSlug}&bName=${selected}`}
            className="text-[11px] bg-[#D4825E] text-black px-3 py-1 rounded-md font-medium hover:bg-[#E8A98C] flex items-center gap-1"
          >
            Compare <Icon name="arrow-right" size={12} />
          </Link>
        ) : (
          <button disabled className="text-[11px] bg-[#383530] text-[#787269] px-3 py-1 rounded-md font-medium flex items-center gap-1 cursor-not-allowed">
            Compare <Icon name="arrow-right" size={12} />
          </button>
        )}
      </div>
    </div>
  );
}
