import { describe, expect, test } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';

// Style contract for the UI source: patterns the site deliberately avoids. Comments are ignored;
// article content (src/content) is checked separately once its files are writable.
const SRC = path.join(process.cwd(), 'src');

function walk(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (!['__tests__', 'generated', 'content'].includes(entry.name)) walk(full, out);
    } else if (/\.(ts|tsx|css)$/.test(entry.name) && !/\.test\./.test(entry.name)) out.push(full);
  }
  return out;
}

const files = walk(SRC);
const isComment = (line: string) => /^\s*(\/\/|\*|\/\*|\{\/\*)/.test(line);

function offenders(pattern: RegExp): string[] {
  const hits: string[] = [];
  for (const file of files) {
    fs.readFileSync(file, 'utf8').split(/\r?\n/).forEach((line, i) => {
      if (!isComment(line) && pattern.test(line)) hits.push(`${path.relative(SRC, file)}:${i + 1}: ${line.trim().slice(0, 90)}`);
    });
  }
  return hits;
}

describe('design guardrails', () => {
  test('no icon library: functional glyphs come from components/ui/Icon', () => {
    expect(offenders(/from ['"]lucide-react['"]/)).toEqual([]);
  });

  test('no emoji in the UI', () => {
    expect(offenders(/(?![©®™])\p{Extended_Pictographic}/u)).toEqual([]);
  });

  test('no em dashes in UI strings', () => {
    expect(offenders(/—/)).toEqual([]);
  });

  test('hover and press feedback never moves or scales anything', () => {
    expect(offenders(/whileHover|whileTap|hover:scale|active:scale|hover:-?translate|group-hover:(translate|scale|rotate)|TiltCard/)).toEqual([]);
  });

  test('no glow, glass blur or blurred orbs', () => {
    expect(offenders(/glow-|p2c-glass|backdrop-blur|backdrop-filter|filter:\s*blur|\bblur-(xl|2xl|3xl|\[)/)).toEqual([]);
  });

  test('no colored left stripes', () => {
    expect(offenders(/border-l-(2|4|8)\b|border-l-\[#|borderLeft:\s*['"]?[2-9]px/)).toEqual([]);
  });

  test('no neon, purple or pure white palette', () => {
    expect(offenders(/#(00E5FF|A3E635|A78BFA|7C5CFF|8B5CF6|C4B5FD)\b|\bbg-white(?![/\w])|#FFFFFF\b/i)).toEqual([]);
  });

  test('no Inter, Geist or Space Grotesk', () => {
    expect(offenders(/\b(Inter|Geist|Space_Grotesk)\b\(|from 'next\/font\/google'.*\b(Inter|Geist|Space_Grotesk)\b|\bSpace Grotesk\b/)).toEqual([]);
  });
});
