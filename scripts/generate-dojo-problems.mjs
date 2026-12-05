#!/usr/bin/env node
/**
 * Generates src/generated/dojo-problems.json, the public Dojo problem list the frontend renders.
 *
 * The backend seed (backend/scripts/json_dump/dojo_problems_seed.json) is the ONLY place problems
 * are authored: identity, grading, and the prose in each entry's optional `display` block. This
 * script projects it down to what a visitor may see. It never copies `reference_solution`, hidden
 * cases, or any case's expected value except the `sample` cases a problem page shows anyway.
 *
 * Entries without a `display` field derive their page from the structured `statement`,
 * `think_prompts` and sample cases; any `display` key overrides the derived value.
 *
 * Usage:
 *   node scripts/generate-dojo-problems.mjs          write src/generated/dojo-problems.json
 *   node scripts/generate-dojo-problems.mjs --check  exit 1 if the committed file is out of date
 * Runs automatically via the `prebuild` script. Output is deterministic (no timestamps).
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
// --seed=PATH lets tests feed a deliberately broken seed to the validator.
const seedArg = process.argv.find((a) => a.startsWith("--seed="));
const SEED_FILE = seedArg
  ? path.resolve(seedArg.slice("--seed=".length))
  : path.join(ROOT, "backend", "scripts", "json_dump", "dojo_problems_seed.json");
const OUT_FILE = path.join(ROOT, "src", "generated", "dojo-problems.json");

const DIFFICULTIES = ["Easy", "Medium", "Hard"];
const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const DISPLAY_KEYS = ["description", "constraints", "examples", "hints", "test_input", "acceptance"];
// Derived examples come from sample cases only, and only while they stay readable.
const MAX_EXAMPLES = 3;
const MAX_EXAMPLE_CHARS = 600;

const isString = (v) => typeof v === "string" && v.trim() !== "";
const isStringArray = (v) => Array.isArray(v) && v.every((s) => typeof s === "string");

/** Render a JSON value as a Python literal, so derived examples read like code. */
function py(v) {
  if (v === null) return "None";
  if (v === true) return "True";
  if (v === false) return "False";
  if (Array.isArray(v)) return `[${v.map(py).join(", ")}]`;
  if (typeof v === "object") return `{${Object.entries(v).map(([k, x]) => `${JSON.stringify(k)}: ${py(x)}`).join(", ")}}`;
  return JSON.stringify(v);
}

function deriveExamples(tc) {
  if (tc.entry_kind !== "function") return [];
  const examples = [];
  for (const c of tc.cases ?? []) {
    if (c.kind !== "sample" || !("expected" in c)) continue;
    const input = `${tc.entry}(${(c.args ?? []).map(py).join(", ")})`;
    const output = py(c.expected);
    if (input.length + output.length > MAX_EXAMPLE_CHARS) continue;
    examples.push({ input, output, ...(isString(c.explain) ? { explanation: c.explain } : {}) });
    if (examples.length === MAX_EXAMPLES) break;
  }
  return examples;
}

function deriveDescription(statement) {
  return [statement.motivation, statement.task, isString(statement.math) ? `Math: ${statement.math}` : null]
    .filter(isString)
    .join("\n\n");
}

function definedNames(template) {
  return new Set([...template.matchAll(/^\s*(?:def|class)\s+(\w+)/gm)].map((m) => m[1]));
}

function project(entry, errors) {
  const where = entry.id ?? "<entry without id>";
  const fail = (msg) => errors.push(`${where}: ${msg}`);
  const tc = entry.test_cases;
  const v2 = tc && !Array.isArray(tc) && typeof tc === "object" && tc.version === 2;
  const display = entry.display ?? {};

  if (!isString(entry.id) || entry.id !== entry.slug) fail(`id must equal slug (id=${JSON.stringify(entry.id)}, slug=${JSON.stringify(entry.slug)})`);
  else if (!SLUG_RE.test(entry.slug)) fail(`slug ${JSON.stringify(entry.slug)} is not kebab-case`);
  if (!isString(entry.title)) fail("missing title");
  if (!DIFFICULTIES.includes(entry.difficulty)) fail(`difficulty must be one of ${DIFFICULTIES.join("/")}`);
  if (!Number.isInteger(entry.order) || entry.order < 1) fail("order must be a positive integer");
  if (!isStringArray(entry.tags) || entry.tags.length === 0) fail("tags must be a non-empty string array");
  if (!isString(entry.python_template)) fail("missing python_template");
  for (const key of Object.keys(display)) if (!DISPLAY_KEYS.includes(key)) fail(`unknown display key ${JSON.stringify(key)}`);

  // The learner edits python_template, so it must define the function the grader calls.
  if (v2 && isString(entry.python_template) && ["function", "class"].includes(tc.entry_kind)) {
    if (!definedNames(entry.python_template).has(tc.entry)) {
      fail(`python_template does not define the graded function or class "${tc.entry}"`);
    }
  }
  if (!v2 && !isString(display.description)) fail("a non-v2 (legacy harness) problem needs display.description");
  if (v2 && !isString(display.description) && !(tc.statement && isString(tc.statement.task))) fail("needs display.description or test_cases.statement.task");

  const derived = v2
    ? {
        description: tc.statement ? deriveDescription(tc.statement) : "",
        constraints: [],
        examples: deriveExamples(tc),
        hints: isStringArray(tc.think_prompts) ? tc.think_prompts : [],
        test_input: "",
        acceptance: "n/a",
      }
    : { description: "", constraints: [], examples: [], hints: [], test_input: "", acceptance: "n/a" };
  const pick = (key) => (display[key] !== undefined ? display[key] : derived[key]);

  // statement.paper_ref is the human citation; statement.paper_slug is the library paper page it links to.
  const statement = v2 && tc.statement ? tc.statement : {};
  const paperRef = isString(statement.paper_ref) ? statement.paper_ref : null;
  const paperSlug = isString(statement.paper_slug) ? statement.paper_slug : null;
  if (statement.paper_slug !== undefined && !(paperSlug && SLUG_RE.test(paperSlug))) fail("statement.paper_slug must be a kebab-case paper slug");
  if (paperSlug && !paperRef) fail("statement.paper_slug needs a statement.paper_ref citation to show");

  const out = {
    slug: entry.slug,
    index: 0, // assigned after ordering
    title: entry.title,
    difficulty: entry.difficulty,
    topics: entry.tags,
    description: pick("description"),
    constraints: pick("constraints"),
    examples: pick("examples"),
    starter_code: entry.python_template,
    test_input: pick("test_input"),
    acceptance: pick("acceptance"),
    hints: pick("hints"),
    paper_ref: paperRef,
    paper_slug: paperSlug,
  };
  if (!isStringArray(out.constraints) || !isStringArray(out.hints)) fail("constraints and hints must be string arrays");
  if (!Array.isArray(out.examples) || !out.examples.every((e) => isString(e?.input) && isString(e?.output))) fail("examples must be {input, output, explanation?} objects");
  if (!isString(out.description)) fail("empty description");
  return { order: entry.order, out };
}

function build(seed) {
  if (!Array.isArray(seed)) throw new Error("dojo problem seed must be a JSON array");
  const errors = [];
  const projected = seed.map((entry) => project(entry, errors));
  const slugs = new Set();
  const titles = new Map();
  for (const { out } of projected) {
    if (slugs.has(out.slug)) errors.push(`${out.slug}: duplicate slug`);
    slugs.add(out.slug);
    // Two problems with one title read as the same problem in the list, search results and page titles.
    if (titles.has(out.title)) errors.push(`${out.slug}: title ${JSON.stringify(out.title)} is already used by ${titles.get(out.title)}`);
    else titles.set(out.title, out.slug);
  }
  const orders = projected.map((p) => p.order);
  if (new Set(orders).size !== orders.length) errors.push("order values must be unique");
  if (errors.length > 0) throw new Error(`Invalid Dojo problem seed:\n  - ${errors.join("\n  - ")}`);
  projected.sort((a, b) => a.order - b.order);
  return projected.map(({ out }, i) => ({ ...out, index: i + 1 }));
}

const seed = JSON.parse(fs.readFileSync(SEED_FILE, "utf8"));
const problems = build(seed);
const text = `${JSON.stringify(problems, null, 2)}\n`;

if (process.argv.includes("--check")) {
  const current = fs.existsSync(OUT_FILE) ? fs.readFileSync(OUT_FILE, "utf8").replace(/\r\n/g, "\n") : null;
  if (current !== text) {
    console.error("src/generated/dojo-problems.json is out of date with the Dojo seed. Run: npm run generate:dojo");
    process.exit(1);
  }
  console.log(`✓ dojo-problems.json is up to date (${problems.length} problems)`);
} else {
  fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });
  fs.writeFileSync(OUT_FILE, text);
  console.log(`✓ dojo-problems.json generated: ${problems.length} problems`);
}
