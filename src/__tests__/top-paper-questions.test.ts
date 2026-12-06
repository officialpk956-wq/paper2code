import { describe, expect, it } from 'vitest';
import { PAPERS } from '@/data/content/papers';
import { METHODOLOGY_TRACK_SLUGS } from '@/data/content/methodologyTracks';
import { PAPER_ROUTE_ALIASES } from '@/data/content/routeAliases';
import { getMethodology } from '@/lib/mdx';
import { getProblemBySlug } from '@/data/problems';

describe('top 20 paper question tracks', () => {
  it('all top-ranked papers have five questions and valid graded links', () => {
    const papers = [...PAPERS].sort((a,b)=>a.rank-b.rank).slice(0,20);
    for (const paper of papers) {
      expect(METHODOLOGY_TRACK_SLUGS.has(paper.slug),paper.slug).toBe(true);
      const alias = Object.keys(PAPER_ROUTE_ALIASES).find(key=>PAPER_ROUTE_ALIASES[key]===paper.slug);
      const track = getMethodology(paper.slug) ?? (alias ? getMethodology(alias) : null);
      expect(track,paper.slug).not.toBeNull();
      expect(track?.parts.length,paper.slug).toBe(5);
      for (const part of track!.parts) {
        expect(part.kind,paper.slug).toBe('code');
        if (part.kind==='code') expect(getProblemBySlug(part.dojoSlug)?.paper_slug,part.dojoSlug).toBe(paper.slug);
      }
    }
  });
});
