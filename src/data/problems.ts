import problems from '@/generated/dojo-problems.json';

export interface Problem {
  slug: string;
  index: number;
  title: string;
  difficulty: 'Easy' | 'Medium' | 'Hard';
  topics: string[];
  description: string;
  constraints: string[];
  examples: { input: string; output: string; explanation?: string }[];
  starter_code: string;
  test_input: string;
  acceptance: string;
  hints: string[];
  /** Citation this problem implements, e.g. "Attention Is All You Need, Sec 3.2.1". */
  paper_ref: string | null;
  /** Library paper page (/papers/<slug>) the citation links to; null when the paper isn't in the library. */
  paper_slug: string | null;
}

// Problems are authored in ONE place: backend/scripts/json_dump/dojo_problems_seed.json (the same
// file the backend grades from). scripts/generate-dojo-problems.mjs projects it into the public,
// answer-free list below; edit the seed and run `npm run generate:dojo`, never this list.
export const PROBLEMS = problems as Problem[];

export function getProblemBySlug(slug: string): Problem | undefined {
  return PROBLEMS.find(p => p.slug === slug);
}

export function getProblemIndex(slug: string): number {
  return PROBLEMS.findIndex(p => p.slug === slug);
}
