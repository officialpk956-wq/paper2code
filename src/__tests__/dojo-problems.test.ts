import { describe, expect, test } from 'vitest';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { PROBLEMS, getProblemBySlug } from '@/data/problems';
import { PAPERS } from '@/data/content/papers';
import { getMdxContent } from '@/lib/mdx';

type SeedCase = { name?: string; kind: 'sample' | 'hidden'; expected?: unknown; feedback?: string };
type SeedStatement = { paper_ref?: string; paper_slug?: string };
type SeedEntry = {
  id: string;
  slug: string;
  title: string;
  order: number;
  python_template: string;
  reference_solution?: string;
  display?: Record<string, unknown>;
  test_cases: { version?: number; entry?: string; statement?: SeedStatement; cases?: SeedCase[] } | unknown[];
};

const ROOT = process.cwd();
const SCRIPT = path.join(ROOT, 'scripts', 'generate-dojo-problems.mjs');
const SEED_PATH = path.join(ROOT, 'backend', 'scripts', 'json_dump', 'dojo_problems_seed.json');
const GENERATED_PATH = path.join(ROOT, 'src', 'generated', 'dojo-problems.json');
const seed = JSON.parse(fs.readFileSync(SEED_PATH, 'utf8')) as SeedEntry[];

function runGenerator(...args: string[]): { code: number; output: string } {
  try {
    return { code: 0, output: execFileSync(process.execPath, [SCRIPT, ...args], { encoding: 'utf8', stdio: 'pipe' }) };
  } catch (error) {
    const failure = error as { status: number; stderr: string };
    return { code: failure.status, output: failure.stderr };
  }
}

/** Run the generator against a mutated copy of the seed and return its result. */
function generateFrom(mutate: (entries: SeedEntry[]) => void) {
  const entries = structuredClone(seed);
  mutate(entries);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'dojo-seed-'));
  const file = path.join(dir, 'seed.json');
  fs.writeFileSync(file, JSON.stringify(entries));
  try {
    return runGenerator(`--seed=${file}`, '--check');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const squash = (value: unknown) => JSON.stringify(value).replace(/\s/g, '');

describe('single source of truth', () => {
  test('the generated list is in sync with the seed', () => {
    const { code, output } = runGenerator('--check');
    expect({ code, output }).toMatchObject({ code: 0 });
  });

  test('every seed problem is on the frontend, in seed order', () => {
    const expected = [...seed].sort((a, b) => a.order - b.order).map(entry => entry.slug);
    expect(PROBLEMS.map(problem => problem.slug)).toEqual(expected);
    expect(PROBLEMS.map(problem => problem.index)).toEqual(expected.map((_, i) => i + 1));
  });

  test('problems without hand-written display prose still get a readable page', () => {
    const derived = seed.filter(entry => !entry.display);
    expect(derived.length).toBeGreaterThan(0);
    for (const entry of derived) {
      const problem = getProblemBySlug(entry.slug)!;
      const spec = entry.test_cases as { entry: string };
      expect(problem.description, entry.slug).not.toBe('');
      expect(problem.starter_code, entry.slug).toBe(entry.python_template);
      for (const example of problem.examples) expect(example.input.startsWith(`${spec.entry}(`), entry.slug).toBe(true);
    }
  });
});

describe('paper links', () => {
  const statementOf = (entry: SeedEntry): SeedStatement => (Array.isArray(entry.test_cases) ? {} : entry.test_cases.statement ?? {});

  test("each problem projects its seed citation and paper link unchanged", () => {
    for (const entry of seed) {
      const problem = getProblemBySlug(entry.slug)!;
      expect(problem.paper_ref, entry.slug).toBe(statementOf(entry).paper_ref ?? null);
      expect(problem.paper_slug, entry.slug).toBe(statementOf(entry).paper_slug ?? null);
    }
    expect(PROBLEMS.filter(problem => problem.paper_slug).length).toBeGreaterThan(30);
  });

  test('every paper link opens a readable library paper page', () => {
    const library = new Set(PAPERS.map(paper => paper.slug));
    for (const problem of PROBLEMS.filter(p => p.paper_slug)) {
      expect(library.has(problem.paper_slug!), `${problem.slug} -> ${problem.paper_slug}`).toBe(true);
      expect(getMdxContent('papers', problem.paper_slug!), `${problem.slug} -> ${problem.paper_slug} has no page`).not.toBeNull();
    }
  });

  test('titles are unique across the catalog', () => {
    const titles = PROBLEMS.map(problem => problem.title);
    expect(new Set(titles).size).toBe(titles.length);
  });
});

describe('the public list never carries answers', () => {
  const generated = fs.readFileSync(GENERATED_PATH, 'utf8');

  test('no reference solution appears', () => {
    expect(generated).not.toContain('reference_solution');
    for (const entry of seed) {
      if (entry.reference_solution) expect(generated, entry.id).not.toContain(JSON.stringify(entry.reference_solution).slice(1, -1));
    }
  });

  test("no hidden case feedback or expected value appears on that problem's own page", () => {
    // Per problem: unrelated problems can share a number by coincidence, a leak cannot.
    for (const entry of seed) {
      const page = JSON.stringify(getProblemBySlug(entry.slug));
      const pageSquashed = page.replace(/\s/g, '');
      const cases = Array.isArray(entry.test_cases) ? [] : entry.test_cases.cases ?? [];
      const sampleValues = new Set(cases.filter(c => c.kind === 'sample').map(c => squash(c.expected)));
      for (const hidden of cases.filter(c => c.kind === 'hidden')) {
        if (hidden.feedback && hidden.feedback.length >= 12) expect(page, `${entry.id} feedback`).not.toContain(hidden.feedback);
        const expected = squash(hidden.expected);
        if (expected.length >= 20 && !sampleValues.has(expected)) expect(pageSquashed, `${entry.id} expected`).not.toContain(expected);
      }
    }
  });
});

describe('seed validation fails closed', () => {
  test('a starter template that does not define the graded function is rejected', () => {
    const { code, output } = generateFrom(entries => {
      const target = entries.find(e => !Array.isArray(e.test_cases) && e.test_cases.entry)!;
      target.python_template = 'import numpy as np\n\ndef some_other_name(x):\n    pass\n';
    });
    expect(code).toBe(1);
    expect(output).toContain('does not define the graded function');
  });

  test('duplicate order values and id/slug mismatches are rejected', () => {
    const duplicate = generateFrom(entries => { entries[1].order = entries[0].order; });
    expect(duplicate.code).toBe(1);
    expect(duplicate.output).toContain('order values must be unique');

    const mismatch = generateFrom(entries => { entries[0].slug = 'something-else'; });
    expect(mismatch.code).toBe(1);
    expect(mismatch.output).toContain('id must equal slug');
  });

  test('duplicate titles and malformed paper links are rejected', () => {
    const duplicate = generateFrom(entries => { entries[1].title = entries[0].title; });
    expect(duplicate.code).toBe(1);
    expect(duplicate.output).toContain('is already used by');

    const withStatement = (mutate: (statement: SeedStatement) => void) => generateFrom(entries => {
      const target = entries.find(e => !Array.isArray(e.test_cases) && e.test_cases.statement)!;
      mutate((target.test_cases as { statement: SeedStatement }).statement);
    });
    const noCitation = withStatement(statement => { delete statement.paper_ref; statement.paper_slug = 'some-paper'; });
    expect(noCitation.code).toBe(1);
    expect(noCitation.output).toContain('needs a statement.paper_ref');
    const badSlug = withStatement(statement => { statement.paper_ref = 'Some Paper'; statement.paper_slug = 'Not A Slug'; });
    expect(badSlug.code).toBe(1);
    expect(badSlug.output).toContain('kebab-case paper slug');
  });

  test('a typo in a display key is rejected instead of silently ignored', () => {
    const { code, output } = generateFrom(entries => {
      const target = entries.find(e => e.display)!;
      target.display = { ...target.display, hint: ['misspelled'] };
    });
    expect(code).toBe(1);
    expect(output).toContain('unknown display key');
  });
});

describe('cross-links', () => {
  function sourceFiles(dir: string): string[] {
    return fs.readdirSync(dir, { withFileTypes: true }).flatMap(item => {
      const full = path.join(dir, item.name);
      if (item.isDirectory()) return ['generated', 'content', '__tests__'].includes(item.name) ? [] : sourceFiles(full);
      return /\.(ts|tsx)$/.test(item.name) && !/\.test\./.test(item.name) && item.name !== 'problems.ts' ? [full] : [];
    });
  }

  test('every /dojo/<slug> link and crosslink slug points at a real problem', () => {
    const known = new Set(PROBLEMS.map(problem => problem.slug));
    const missing: string[] = [];
    for (const file of sourceFiles(path.join(ROOT, 'src'))) {
      const text = fs.readFileSync(file, 'utf8');
      for (const match of text.matchAll(/(?<!api)\/dojo\/([a-z0-9]+(?:-[a-z0-9]+)+)/g)) {
        if (!known.has(match[1])) missing.push(`${path.relative(ROOT, file)}: /dojo/${match[1]}`);
      }
    }
    const crosslinks = fs.readFileSync(path.join(ROOT, 'src', 'lib', 'crosslinks.ts'), 'utf8');
    for (const match of crosslinks.matchAll(/['"]((?:ml|numpy|dl)-[a-z0-9-]+)['"]/g)) {
      if (!known.has(match[1])) missing.push(`src/lib/crosslinks.ts: ${match[1]}`);
    }
    expect(missing).toEqual([]);
  });
});
