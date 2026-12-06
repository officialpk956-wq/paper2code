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
        className="mt-6 flex items-center gap-2 text-[12px] text-[#BDB7AE] hover:text-white transition-colors p-2 rounded-md hover:bg-[#282622] w-full"
      >
        Compare Architecture
      </button>
    );
  }

  return (
    <div className="mt-6 bg-[#282622] border border-[#45413A] rounded-md p-3">
      <div className="text-[11px] font-bold text-[#BDB7AE] uppercase tracking-wider mb-2 flex items-center gap-2">
        Compare With
      </div>
      <select 
        className="w-full bg-[#211F1C] border border-[#45413A] text-white text-[12px] p-2 rounded-md mb-3 focus:outline-none focus:border-[#DC9674]"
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
          className="text-[11px] text-[#BDB7AE] hover:text-white px-2 py-1"
        >
          Cancel
        </button>
        {selected ? (
          <Link 
            href={`/architectures/compare?aName=${currentSlug}&bName=${selected}`}
            className="text-[11px] bg-[#DC9674] text-black px-3 py-1 rounded-md font-medium hover:bg-[#E8A98C] flex items-center gap-1"
          >
            Compare <Icon name="arrow-right" size={12} />
          </Link>
        ) : (
          <button disabled className="text-[11px] bg-[#45413A] text-[#BDB7AE] px-3 py-1 rounded-md font-medium flex items-center gap-1 cursor-not-allowed">
            Compare <Icon name="arrow-right" size={12} />
          </button>
        )}
      </div>
    </div>
  );
}
