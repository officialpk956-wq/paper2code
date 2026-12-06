import type { Methodology } from '@/lib/mdx';
import { PAPERS } from './papers';
import { PROBLEMS } from '@/data/problems';

/** Paper practice tracks are derived from the same graded problems that appear in Dojo. */
export function getPaperCodingTrack(slug: string): Methodology | null {
  const paper = PAPERS.find(p => p.slug === slug && p.rank <= 20);
  if (!paper) return null;
  const problems = PROBLEMS.filter(p => p.paper_slug === slug).slice(0,5);
  if (!problems.length) return null;
  return {
    paper: slug,
    title: `Implement ${paper.title}`,
    summary: 'Five hands-on Python coding challenges. Solve each in Dojo using the starter code, sample inputs and graded hidden tests.',
    parts: problems.map((p,i) => ({n:i+1,kind:'code',title:p.title,prompt:p.description,dojoSlug:p.slug})),
  };
}
