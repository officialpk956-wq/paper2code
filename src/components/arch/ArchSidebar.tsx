'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import KAGRelations from './KAGRelations';
import CompareTrigger from './CompareTrigger';
import { Icon } from '@/components/ui/Icon';

function slugify(text: string): string {
  return text
    .toLowerCase()
    .trim()
    .replace(/\s+/g, '-')
    .replace(/[^\w\-]+/g, '')
    .replace(/\-\-+/g, '-');
}

interface ArchSidebarProps {
  sections: string[];
  slug?: string;
}

export default function ArchSidebar({ sections, slug }: ArchSidebarProps) {
  const [activeId, setActiveId] = useState<string>('');

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        const visibleEntries = entries.filter((entry) => entry.isIntersecting);
        if (visibleEntries.length > 0) {
          setActiveId(visibleEntries[0].target.id);
        }
      },
      {
        rootMargin: '-80px 0px -60% 0px',
        threshold: 0.1,
      }
    );

    const headingElements = document.querySelectorAll('h2[id]');
    headingElements.forEach((el) => observer.observe(el));

    return () => {
      headingElements.forEach((el) => observer.unobserve(el));
    };
  }, [sections]);

  return (
    <div className="w-full xl:w-[200px] border-b xl:border-b-0 xl:border-r border-[#45413A] bg-[#211F1C] flex-shrink-0 flex flex-col xl:h-full">
      <div className="p-4 border-b border-[#45413A]">
        <Link href="/architectures" className="text-[12px] text-[#BDB7AE] hover:text-white flex items-center gap-1.5 transition-colors">
          <Icon name="arrow-left" size={14} /> Back to Library
        </Link>
      </div>
      <div className="flex-1 max-h-48 xl:max-h-none overflow-y-auto p-4 space-y-1">
        {sections.map((section, idx) => {
          const id = slugify(section);
          const isActive = activeId === id;
          return (
            <a
              key={section}
              href={`#${id}`}
              className={`block text-[12px] px-3 py-2 rounded-md transition-colors truncate ${
                isActive
                  ? 'text-[#DC9674] bg-[#DC9674]/10 font-medium'
                  : 'text-[#BDB7AE] hover:text-white hover:bg-[#282622]'
              }`}
            >
              {idx + 1}. {section}
            </a>
          );
        })}
        {slug && (
          <div className="mt-8">
            <CompareTrigger currentSlug={slug} />
            <KAGRelations slug={slug} />
          </div>
        )}
      </div>
    </div>
  );
}
