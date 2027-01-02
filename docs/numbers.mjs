#!/usr/bin/env node
// The reference PC's numbers (app/numbers.json) put into the pages that give them, and with them the benchmarks' three tables of
// graphics cards (app/cards.json):
//
//   node docs/numbers.mjs           writes them into the pages
//   node docs/numbers.mjs --check   changes nothing; says which page gives another number, and exits with 1 (check.mjs runs it)
//
// A place is the page's own words with the numbers between them. Its words must stand in the page exactly once (or once under
// its heading, `section`), so that a page whose words change cannot keep an old number unseen: mend the place here with the page.
// Of a table of cards the place is every row under its heads.
import fs from 'node:fs';
import path from 'node:path';

const root = path.join(import.meta.dirname, '..');
const read = (name) => JSON.parse(fs.readFileSync(path.join(root, 'app', name), 'utf8'));
const { files, llamacpp } = read('numbers.json'), { cards } = read('cards.json');

const places = (n) => (x) => x.toLocaleString('en-US', { minimumFractionDigits: n, maximumFractionDigits: n });
const [whole, one, two] = [places(0), places(1), places(2)];
/** Qwen4-35B-A3B's files, each with llama.cpp's numbers on it (`l`), NemoChonk-Nano's and Muse Glimmer's. */
const qwen4 = Object.entries(files).filter(([word]) => word.startsWith('qwen4')).map(([word, f]) => ({ ...f, l: llamacpp.files[word] }));
const [nemo, muse] = ['nemochonk', 'muse-glimmer'].map((model) => Object.entries(files).filter(([word]) => word.startsWith(model)).map(([, f]) => f));
const [xs, iq3, glimmer] = [[qwen4, 'UD-IQ4_XS'], [nemo, 'GSQ-RCO-IQ3_XXS'], [muse, 'GSQ-RCO-IQ3_XXS']].map(([of, name]) => of.find((f) => f.name === name));
const faster = (f, what) => one(f[what] / f.l[what]);
/** How the benchmarks' page names a file of the models whose files it lists: its size, and in bold the one that a card of 16 GB is led to. */
const SIZES = { 'UD-IQ4_XS': 32, 'UD-Q4_K_XL': 36, 'UD-Q5_K_M': 42, 'UD-Q6_K_XL': 52, 'GSQ-RCO-IQ3_XXS': 13, 'GSQ-RCO-IQ2_XS': 11 };
const sized = (f) => `${f === xs || f === glimmer ? `**${f.name}**` : f.name}, ${SIZES[f.name]} GB`;

/** A place: `find` finds its words whatever numbers stand between them, `now` is what it must be. A value given as { raw } is words
 *  too. */
const at = (given, ...all) => {
  const words = [given[0]], numbers = [];
  all.forEach((v, i) => { if (v?.raw != null) words[words.length - 1] += v.raw + given[i + 1]; else { numbers.push(v); words.push(given[i + 1]); } });
  return place(words, numbers);
};
const place = (words, numbers) => ({
  find: new RegExp(words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('[\\d.,-]+'), 'g'),
  now: words.reduce((text, w, i) => text + w + (numbers[i] ?? ''), ''),
});

/** How a long prompt is read as the app starts a file: with Faster reading, or marked where that was not measured; how a reply is written so, which Faster reading changes of Muse
 *  Glimmer's alone; and the release, a read's behind the writing's where it is another. */
const long = (f) => f.faster?.long ?? f.long, mark = (f) => ({ raw: f.faster ? '' : '\\*' }), writes = (f) => f.faster?.writing ?? f.writing;
const releases = (f) => ({ raw: f.faster && f.faster.version !== f.version && !f.faster.writing ? `${f.version}, ${f.faster.version}` : (f.faster?.writing ? f.faster : f).version });
/** A file's row in the benchmarks' page: the one test of every model (app/bench/tests.mjs), and the release. */
const row = (name, f) => at`| ${{ raw: name }} | **${whole(writes(f))}** | **${whole(long(f))}**${mark(f)} | ${releases(f)} |`;
/** The graphics cards measured with the file of `word`, in the section of its model: a row each, the fastest writer first, the reference PC's with the numbers of
 *  app/numbers.json, the others' with a link to their report. */
const table = (section, word) => {
  const numbered = cards[word].map((c) => (c.reference ? { ...c, writes: writes(files[word]), reads: files[word].long, version: files[word].version, faster: files[word].faster?.long, with: [files[word].faster?.version], plain: !files[word].faster } : { ...c, writes: c.quick ?? c.writes })).sort((a, b) => b.writes - a.writes);
  const report = (version, from) => (from ? `[${version}](https://github.com/iTroy0/Keyhole/${from})` : version);
  const rows = numbered.map((c) => `| ${c.card}${c.gb ? ` ${c.gb} GB` : ''}${c.file ? `, ${c.file}` : ''} | **${whole(c.writes)}** | ${(c.faster ?? c.reads) == null ? '–' : `**${whole(c.faster ?? c.reads)}**${c.plain ? '\\*' : ''}`} | ${c.cpu} | ${c.ram}&nbsp;GB | `
    + `${c.quick ? report(...c.with) : report(c.version, c.from)}${c.faster && !c.quick && (c.with[0] !== c.version || c.with[1] !== c.from) ? `, ${report(...c.with)}` : ''} |\n`);
  return { find: /(?<=\n\| Graphics card \|[^\n]*\n\|[-:|]+\|\n)(?:\|[^\n]*\n)+/g, now: rows.join(''), section, from: 'app/cards.json' };
};
/** The same in the full record: a file's row without Faster reading, and one of its prompts with it. */
const full = (f) => at`| ${{ raw: f.name }} | **${two(f.writing)}** | ${two(f.pass)} | ${two(f.prompt)} | ${two(f.tool)} | ${two(f.long)} | ${whole(f.vram)} | ${f.version}, ${f.date} |`;
const read16 = (name, f) => at`| ${{ raw: name }} | ${two(f.faster.prompt)} | ${two(f.faster.tool)} | **${two(f.faster.long)}** | ${f.faster.version}, ${f.faster.date} |`;

const PAGES = {
  'README.md': [
    at`Qwen4-35B-A3B writes **${whole(xs.writing)} tok/s** and reads **${whole(long(xs))} tok/s**.`,
    at`NemoChonk-Nano, 95 billion weights, writes **${whole(iq3.writing)} tok/s**`,
    at`UD-IQ4_XS, 32 GB | **${whole(xs.writing)} tok/s** | **${whole(long(xs))} tok/s** |`,
    at`GSQ-RCO-IQ3_XXS, 37 GB | **${whole(iq3.writing)} tok/s** | **${whole(long(iq3))} tok/s** |`,
    at`32 GB of RAM, writes **${whole(iq3.writing)} tok/s** on the PC above`,
    at`GSQ-RCO-IQ3_XXS, 13 GB | **${whole(writes(glimmer))} tok/s** | **${whole(long(glimmer))} tok/s** |`,
    at`IQ3_XXS writes at **${whole(writes(glimmer))} tok/s** in the Benchmark tab's test`,
    at`VRAM holds the ${whole(xs.vram)} most used of the 10,240 experts`,
  ],
  'docs/benchmarks.md': [
    ...[...qwen4, ...muse].map((f) => row(sized(f), f)),
    table('Qwen4-35B-A3B', 'qwen4-35b-iq4xs'),
    table('NemoChonk-Nano-95B-A7B', 'nemochonk-gsq-iq3xxs'),
    table('Muse Glimmer 1.5 30B', 'muse-glimmer-gsq-iq3xxs'),
    ...qwen4.map((f) => at`| ${{ raw: f.name }} | **${whole(f.writing)}** (${faster(f, 'writing')}x) | ${whole(f.l.writing)} | **${whole(f.tool)}** (${faster(f, 'tool')}x) | ${whole(f.l.tool)} |`),
  ],
  'results/benchmarks.md': [
    ...qwen4.map(full),
    ...nemo.map((f) => full({ ...f, name: `NemoChonk-Nano's ${f.name}` })),
    ...[...qwen4.map((f) => [f.name, f]), ...nemo.map((f) => [`NemoChonk-Nano ${f.name}`, f]), ...muse.map((f) => [`Muse Glimmer ${f.name}`, f])].filter(([, f]) => f.faster).map((of) => read16(...of)),
    ...qwen4.map((f) => at`| ${{ raw: f.name }} | ${two(f.l.writing)} | **${faster(f, 'writing')}x** |`),
    at`32 GB of DDR5 | ${xs.version}, UD-IQ4_XS | ${two(xs.writing)} | ${two(xs.pass)} | ${one(xs.prompt)} | ${two(xs.tool)} | ${two(xs.long)} | ${whole(xs.vram)} | above |`,
    at`--draft 8   # ${two(xs.writing)} tok/s on ${xs.version}`,
  ],
  'results/vs-llamacpp.md': [
    at`- On UD-IQ4_XS release ${xs.version} writes ${two(xs.writing)} tok/s where llama.cpp b13358's best placement writes ${two(xs.l.writing)}, ${faster(xs, 'writing')} times as fast`,
  ],
};

/** The first line in which two texts differ, of each. */
const differ = (was, now) => {
  const [a, b] = [was, now].map((text) => text.split('\n')), i = Array.from({ length: Math.max(a.length, b.length) }).findIndex((_, n) => a[n] !== b[n]);
  return [a[i] ?? '', b[i] ?? ''];
};

const check = process.argv.includes('--check');
let wrong = 0;
for (const [page, list] of Object.entries(PAGES)) {
  const name = path.join(root, page), before = fs.readFileSync(name, 'utf8');
  let text = before;
  for (const { find, now, section, from: source = 'app/numbers.json' } of list) {
    const from = section ? text.indexOf(`\n## ${section}\n`) : 0, end = section ? text.indexOf('\n## ', from + 1) : -1;
    const part = from < 0 ? '' : text.slice(from, end < 0 ? undefined : end), found = part.match(find) ?? [];
    if (found.length !== 1) { wrong++; console.error(`${page}: these words stand there ${found.length} times, not once (docs/numbers.mjs): ${now}`); continue; }
    if (found[0] === now) continue;
    if (check) { wrong++; const [is, should] = differ(found[0], now); console.error(`${page}: "${is}" is not ${source}'s "${should}": run node docs/numbers.mjs`); }
    text = text.slice(0, from) + part.replace(find, () => now) + text.slice(from + part.length);
  }
  if (!check && !wrong && text !== before) { fs.writeFileSync(name, text); console.log(`${page}: written`); }
}
console.log(wrong ? `${wrong} places are not right` : `the reference PC's numbers are in ${Object.keys(PAGES).length} pages`);
process.exit(wrong ? 1 : 0);
