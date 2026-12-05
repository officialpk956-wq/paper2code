// Rewrite em dashes in article content, data files and the Dojo seed. Skips fenced code, inline code,
// inline math and link destinations. Idempotent: running it again only touches what still has a dash.
//   node scripts/rewrite-em-dashes.cjs --dry      stats + before/after samples + anything left
//   node scripts/rewrite-em-dashes.cjs --apply    rewrite files in place (reports files it cannot write)
const fs = require("fs");
const path = require("path");
const ROOT = path.resolve(__dirname, "..");
const APPLY = process.argv.includes("--apply");

const CONNECTORS = /^(which|and|but|so|where|while|because|since|though|although|from|with|using|instead|rather|only|or|then|that|who|whose|when|if|as|not|plus|yet|before|after|by|in|on|to|for)\b/i;
const wordCount = (s) => (s.trim().match(/\S+/g) || []).length;

function fixSegment(s) {
  if (!s.includes("—")) return s;
  // placeholder-only cell
  if (/^\s*—\s*$/.test(s)) return s.replace("—", "n/a");
  // split into sentences so that a pair of dashes means an aside within ONE sentence
  const parts = s.split(/(?<=[.!?])(\s+)(?=[A-Z*\[(])/);
  let out = "";
  for (let i = 0; i < parts.length; i++) out += i % 2 ? parts[i] : fixSentence(parts[i]);
  return out;
}

function fixSentence(t) {
  const re = /\s*—\s*/g;
  const idx = [...t.matchAll(re)];
  if (idx.length === 0) return t;
  // pair -> parenthetical
  if (idx.length === 2) {
    const a = idx[0], b = idx[1];
    const inner = t.slice(a.index + a[0].length, b.index);
    if (inner.length > 0 && inner.length <= 140 && !/[.!?]\s/.test(inner)) {
      const before = t.slice(0, a.index).trimEnd();
      const after = t.slice(b.index + b[0].length);
      const trimmed = inner.trim();
      // a short aside without commas or parentheses reads best between commas; a longer or internally
      // punctuated one goes in parentheses
      if (trimmed.includes("(") || (!/[,()]/.test(trimmed) && trimmed.length <= 80)) {
        const tail = /^[,.;:)!?]/.test(after) || after === "" ? "" : " ";
        return `${before}, ${trimmed},${tail}${after.replace(/^[,]\s*/, "")}`;
      }
      const sep = /^[,.;:)!?]/.test(after) || after === "" ? "" : " ";
      return `${before} (${trimmed})${sep}${after}`;
    }
  }
  // singles, left to right
  let result = ""; let last = 0;
  for (const m of idx) {
    const before = t.slice(last, m.index);
    const after = t.slice(m.index + m[0].length);
    const head = (result + before);
    let sep;
    if (head.trim() === "") sep = ""; // leading dash
    else if (/:\s*$/.test(head) || /:/.test(head.slice(head.lastIndexOf("\n") + 1)) || CONNECTORS.test(after) || /[,;]\s*$/.test(head)) sep = ", ";
    else if (wordCount(head.slice(head.lastIndexOf("\n") + 1)) <= 9 && !/[.!?]\s*$/.test(head)) sep = ": ";
    else sep = ", ";
    if (/[,;:]\s*$/.test(head) && sep !== "") sep = " ";
    result = head.replace(/\s+$/, "") + sep;
    last = m.index + m[0].length;
  }
  return result + t.slice(last);
}

// protect inline code / math / link destinations / html tags
function fixLine(line) {
  if (!line.includes("—")) return line;
  // markdown table row: an empty-value cell becomes n/a, other cells are rewritten on their own
  if (/^\s*\|/.test(line)) {
    return line.split("|").map((cell) => (/^\s*—\s*$/.test(cell) ? cell.replace("—", "n/a") : fixLine(cell))).join("|");
  }
  const saved = [];
  const hold = (m) => { saved.push(m); return `\u0000${saved.length - 1}\u0000`; };
  let p = line.replace(/`[^`]*`/g, hold).replace(/\$[^$\n]+\$/g, hold).replace(/\]\([^)]*\)/g, hold).replace(/<[^>\n]+>/g, hold);
  // list item lead-in:  - [Title](/x) — desc   |   - **Term** — def   ->  colon
  p = p.replace(/^(\s*(?:[-*]|\d+\.)\s+(?:\*\*[^*]+\*\*|\u0000\d+\u0000[^—\u0000]*|\[[^\]]*\]\u0000\d+\u0000|[^—]{1,70}?))\s+—\s+/, "$1: ");
  p = fixSegment(p);
  return p.replace(/\u0000(\d+)\u0000/g, (_, n) => saved[+n]);
}

function fixMdx(text) {
  let fence = false;
  return text.split(/\r?\n/).map((l) => {
    if (/^\s*(```|~~~)/.test(l)) { fence = !fence; return l; }
    return fence ? l.replace(/—/g, "-") : fixLine(l);
  }).join(text.includes("\r\n") ? "\r\n" : "\n");
}

// JS/TS/JSON data files: only touch string literals, never comments or code
function fixStrings(text) {
  return text.split(/\r?\n/).map((l) => {
    if (/^\s*(\/\/|\*|\/\*)/.test(l) || !l.includes("—")) return l;
    return l.replace(/"((?:[^"\\\n]|\\.)*)"|'((?:[^'\\\n]|\\.)*)'/g, (all, d, s) => {
      const q = d !== undefined ? '"' : "'"; const body = d !== undefined ? d : s;
      if (!body.includes("—")) return all;
      return q + fixLine(body) + q;
    });
  }).join(text.includes("\r\n") ? "\r\n" : "\n");
}

const walk = (d, o = []) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, e.name); e.isDirectory() ? walk(p, o) : o.push(p); } return o; };
const jobs = [
  ...walk(path.join(ROOT, "src/content")).filter((f) => /\.mdx?$/.test(f)).map((f) => [f, fixMdx]),
  ...walk(path.join(ROOT, "src/content")).filter((f) => /\.json$/.test(f)).map((f) => [f, fixStrings]),
  ...walk(path.join(ROOT, "src/data")).filter((f) => /\.ts$/.test(f)).map((f) => [f, fixStrings]),
  [path.join(ROOT, "backend/scripts/json_dump/dojo_problems_seed.json"), fixStrings],
];
let changed = 0, before = 0, after = 0; const samples = []; const left = [];
const win = (x, at) => x.slice(Math.max(0, at - 70), at + 90).replace(/\s+/g, " ");
for (const [f, fn] of jobs) {
  const t = fs.readFileSync(f, "utf8"); const u = fn(t);
  before += (t.match(/—/g) || []).length; after += (u.match(/—/g) || []).length;
  if (u !== t) {
    changed++;
    if (samples.length < 45 && Math.random() < 0.1) {
      const a = t.split(/\r?\n/), b = u.split(/\r?\n/);
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) {
        const k = a[i].indexOf("—");
        // find the same place in the new line by the 30 chars before the dash
        const anchor = a[i].slice(Math.max(0, k - 30), k).trimEnd();
        const k2 = Math.max(0, b[i].indexOf(anchor) + anchor.length);
        samples.push(path.basename(path.dirname(f)) + "/" + path.basename(f) + "\n  - " + win(a[i], k) + "\n  + " + win(b[i], k2));
        break;
      }
    }
    if (APPLY) {
      for (let attempt = 0; ; attempt++) {
        try { fs.writeFileSync(f, u); break; }
        catch (e) {
          if (attempt >= 3) { globalThis.__failed = (globalThis.__failed || []); globalThis.__failed.push(path.relative(ROOT, f).replace(/\\/g, "/")); break; }
          Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 150 * (attempt + 1)); // transient lock: back off and retry
        }
      }
    }
  }
  u.split(/\r?\n/).forEach((l, i) => { if (l.includes("—") && left.length < 30) left.push(path.relative(ROOT, f) + ":" + (i + 1) + "  " + l.trim().slice(0, 150)); });
}
console.log(`${APPLY ? "APPLIED" : "DRY"}: files changed=${changed}, dashes ${before} -> ${after}`);
if (!APPLY) console.log(samples.join("\n"));
console.log("\nLEFTOVER:\n" + left.join("\n"));
console.log("UNWRITABLE:", (globalThis.__failed || []).length); (globalThis.__failed || []).slice(0, 40).forEach((x) => console.log("  " + x));
