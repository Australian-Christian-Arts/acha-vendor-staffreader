#!/usr/bin/env node
// AChA Phraseology lint (decision 4171), ratchet mode. CANONICAL COPY: acha-semantics lexicon/consumer/lint.mjs; the acha-temporal-workers lexicon-distribute workflow copies it into every repo's .lexicon/ (never hand-edit a repo copy). One word, one meaning: https://github.com/Australian-Christian-Arts/acha-semantics lexicon/.
// A file may never gain findings against .lexicon/baseline.json; fixing lowers the bar (run with --update and commit).
// Usage: node .lexicon/lint.mjs [--list] [--update] [--json]
// Config .lexicon/config.json: { ext: [...], exclude: [regex strings], protected_local: [exact phrases], note }. Names live traffic depends on: .lexicon/aliases-derived.json (DERIVED, never renamed; masked by exact spelling).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(HERE, '..');
const argv = process.argv.slice(2);
const has = (k) => argv.includes(k);
const bj = JSON.parse(fs.readFileSync(path.join(HERE, 'banned.json'), 'utf8')); const banned = bj.banned;
const cfg = fs.existsSync(path.join(HERE, 'config.json')) ? JSON.parse(fs.readFileSync(path.join(HERE, 'config.json'), 'utf8')) : {};
const baselineFile = path.join(HERE, 'baseline.json');
const baseline = fs.existsSync(baselineFile) ? JSON.parse(fs.readFileSync(baselineFile, 'utf8')).files || {} : {};
const EXT = new RegExp(`\\.(${(cfg.ext || ['md', 'mdx', 'txt', 'html', 'htm', 'json', 'yml', 'yaml', 'js', 'mjs', 'cjs', 'ts', 'tsx', 'jsx', 'py', 'sh', 'xml', 'csv', 'toml']).join('|')})$`, 'i');
const SKIP = new RegExp('(^|/)(node_modules|\\.git|generated|distribution|lexicon|\\.lexicon|dist|build|coverage|vendor|worktrees|\\.github/workflows|ci/gitlab|fixtures|__fixtures__)(/|$)|(^|/)(package-lock\\.json|[^/]*\\.lock|[^/]*\\.min\\.[a-z]+|[^/]*\\.fixture\\.json)$' + (cfg.exclude?.length ? '|' + cfg.exclude.join('|') : ''));
const esc = (s) => s.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');
const rules = banned.filter((b) => !/\(/.test(b.word)).map((b) => ({ ...b, rx: new RegExp(`(?<![\\w\`/.-])${esc(b.word)}(?![\\w\`-])`, b.context === 'status' ? 'g' : 'gi') }));
const QUALIFIED = { members: /(participating|legal|team|board|pending|tentative|guest|paused|former|new|one concert)\s+members/i, youth: /youth[\s-](orchestra|choir)/i, list: /(mailing|list view|to-?do|check)\s*list|list\s+view/i, prospect: /(partner|sponsor|donor|funder)[\s-]+prospect/i, session: /rehearsal[\s-]sessions?/i, flow: /Salesforce\s+Flows?|SF[\s-]Flow/i, workflow: /Temporal\s+workflows?/i };
// config.protected_local: exact legal/external phrases (statutes, standards, outside bodies, live document titles) proposed to acha-semantics lexicon/rules.json; masked here until the snapshot carries them.
const protectedAll = [...(bj.protected || []), ...(cfg.protected_local || [])].sort((a, b) => b.length - a.length);
const approvedRx = protectedAll.length ? new RegExp(`(?<![\\w])(${protectedAll.map(esc).join('|')})(?![\\w])`, 'gi') : null;
const aliasFile = path.join(HERE, 'aliases-derived.json');
const derived = fs.existsSync(aliasFile) ? (JSON.parse(fs.readFileSync(aliasFile, 'utf8')).aliases || []).filter((a) => a.status === 'DERIVED' && a.name) : [];
// DERIVED live names (routes, env vars, keys, paths, upstream identifiers) keep their spelling and are masked, exact case only.
const bound = (n) => (/^\w/.test(n) ? '(?<![\\w-])' : '') + esc(n) + (/\w$/.test(n) ? '(?![\\w-])' : '');
// An alias MAY carry `paths` (regex): then it is masked only in matching files (an API field name like `parent` in the code that calls that API, never in prose).
const rxCache = new Map();
const derivedRxFor = (file) => { const names = derived.filter((a) => !a.paths || new RegExp(a.paths).test(file)).map((a) => a.name).sort((x, y) => y.length - x.length); const k = names.join('\u0000'); if (!rxCache.has(k)) rxCache.set(k, names.length ? new RegExp(names.map(bound).join('|'), 'g') : null); return rxCache.get(k); };
const derivedWhole = new Set(derived.filter((a) => !a.paths).map((a) => a.name));
let derivedRx = null;
// URLs are live addresses, not prose (a query key like ?list= is not a finding).
const URL_RX = /https?:\/\/[^\s)"'`<>\]]+/g;
const mask = (t) => { t = t.replace(URL_RX, (m) => ' '.repeat(m.length)); if (derivedRx) t = t.replace(derivedRx, (m) => ' '.repeat(m.length)); return approvedRx ? t.replace(approvedRx, (m) => ' '.repeat(m.length)) : t; };
const EXEMPT_KEYS = /^(also_called|also_called_add|Also_Called__c|live_address|old_address_map|replaces|Replaces__c|retired_.*|aliases|phrase_history|legacy_.*|Legacy_.*)$/;
function jsonText(text) { let d; try { d = JSON.parse(text); } catch { return null; } const o = []; const w = (v, k) => { if (k && EXEMPT_KEYS.test(k)) return; if (typeof v === 'string') o.push(v.replace(/\n/g, ' ')); else if (Array.isArray(v)) v.forEach((x) => w(x, null)); else if (v && typeof v === 'object') for (const [kk, x] of Object.entries(v)) w(x, kk); }; w(d, null); return o.join('\n'); }
function stripCode(text, file) {
  derivedRx = derivedRxFor(file);
  // raw = text with code stripped; masked = raw with live names and protected phrases blanked. A qualifier ("Youth Orchestra") is looked for in raw, so masking a phrase can never remove the context of a neighbouring word.
  if (/\.json$/i.test(file)) { const j = jsonText(text); if (j !== null) return { raw: j, masked: mask(j) }; }
  const raw = stripCode0(text, file);
  return { raw, masked: mask(raw) };
}
function stripCode0(text, file) {
  if (/\.(md|mdx|txt|html?)$/i.test(file)) return text.replace(/```[\s\S]*?```/g, (m) => '\n'.repeat(m.split('\n').length - 1)).replace(/`[^`\n]*`/g, ' ');
  const out = text.split('').map((c) => (c === '\n' ? '\n' : ' '));
  for (const m of text.matchAll(/(["'`])((?:\\.|(?!\1)[^\\\n])*)\1|\/\/[^\n]*|#[^\n]*|<!--[\s\S]*?-->/g)) { if (m[1] && derivedWhole.has(m[2])) continue; for (let k = 0; k < m[0].length; k++) out[m.index + k] = m[0][k]; } // a string literal that IS a live name (whole content) is not prose
  return out.join('');
}
function* walk(dir) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const q = path.join(dir, e.name); const rel = path.relative(ROOT, q);
    if (SKIP.test(rel)) continue;
    if (e.isDirectory()) yield* walk(q); else if (EXT.test(rel)) yield rel;
  }
}
const counts = {}; const found = [];
for (const rel of walk(ROOT)) {
  let text; try { text = fs.readFileSync(path.join(ROOT, rel), 'utf8'); } catch { continue; }
  if (text.length > 2_000_000) continue;
  const sc = stripCode(text, rel); const rawLines = sc.raw.split('\n');
  sc.masked.split('\n').forEach((line, i) => {
    for (const r of rules) {
      r.rx.lastIndex = 0; if (!r.rx.test(line)) continue;
      const q = QUALIFIED[r.word.toLowerCase()]; if (q && q.test(rawLines[i] ?? line)) continue;
      counts[rel] = (counts[rel] || 0) + 1; found.push({ file: rel, line: i + 1, word: r.word, use: r.use });
    }
  });
}
const total = Object.values(counts).reduce((a, b) => a + b, 0);
if (has('--update')) { fs.writeFileSync(baselineFile, JSON.stringify({ decision: 4171, total, files: counts }, null, 1) + '\n'); console.log(`baseline written: ${total} findings in ${Object.keys(counts).length} files`); process.exit(0); }
if (has('--list')) for (const f of found) console.log(`${f.file}:${f.line}: '${f.word}' -> ${f.use}`);
const worse = Object.entries(counts).filter(([f, n]) => n > (baseline[f] || 0));
for (const [f, n] of worse) { console.error(`lexicon: ${f} has ${n} findings, baseline ${baseline[f] || 0}`); for (const x of found.filter((y) => y.file === f).slice(0, 8)) console.error(`  ${x.file}:${x.line}: '${x.word}' -> ${x.use}`); }
console.log(`lexicon: ${total} findings in ${Object.keys(counts).length} files (baseline ${Object.values(baseline).reduce((a, b) => a + b, 0)}); ${worse.length ? 'REGRESSION in ' + worse.length + ' file(s)' : 'ok, no new findings'}`);
process.exit(worse.length ? 1 : 0);
