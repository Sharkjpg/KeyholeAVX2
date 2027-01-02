// "Measure this PC" of a model without experts, Muse Glimmer: a part of the suite app/tests/glimmer.mjs, which needs no page for it. The lines of a real run read, its texts, a
// measurement with the scripted engine (app/tests/fake.mjs) and its report, the verdicts, and what the Benchmark tab says of it: nowhere a word of experts or their picks.
import assert from "node:assert";
import fs from "node:fs";
import path from "node:path";
import { REFERENCE, bencher, measurable, parse, referenceOf, runArgs } from "../../bench.mjs";
import { detail } from "../../bench/lines.mjs";
import { TOKENS, testOf } from "../../bench/tests.mjs";
import { verdictWhole } from "../../bench/whole.mjs";
import { KEYHOLE } from "../../common.mjs";
import { plan } from "../../engine/modes.mjs";
import { cards, details, kpis, work } from "../../web/screens/benchmark-view.js";
import { sparse } from "../scratch.mjs";

/** A run of IQ3_XXS on the reference PC, an RX 7900 GRE, as its engine printed it. */
const RUN = `loaded in 6.8 s: 52 blocks in VRAM, keys and values for 32768 positions; it writes with the draft model
prompt, in batches of up to 32: 1354 tokens in 4.02 s = 337.2 tok/s
written: 2999 tokens in 24.00 s = 124.9 tok/s
  647 passes, 4.64 tokens a pass; 4027 drafts made, 2352 kept
  ms a pass: 37.10, of it the drafts 7.25, the run 29.82, the picks 0.03
[173781, 19822, 198]`;

/** `large` and `small`: the model's files; `draft`: its draft model; `home`: a folder for the check. */
export async function measuredWhole(large, small, draft, home) {
    const GIB = 2 ** 30, models = path.join(home, "measured"), [WORD, SMALL] = [large, small].map(f => f.modes[0].word), size = x => ({ [x.shards[0].name]: x.shards[0].size });
    // The reference PC's numbers move with a release (app/numbers.json): what is said of them is made from them.
    const refs = [WORD, SMALL].map(word => REFERENCE.words[word]), as = (n, places = 1) => n.toLocaleString("en-US", { minimumFractionDigits: places, maximumFractionDigits: places }), beside = (rate, ref = refs[0]) => `Writing ${as(rate)} tok/s, ${Math.round(100 * rate / ref.writing)}% of the reference PC.`;
    const silent = (words, what) => assert.doesNotMatch(words, /expert|\bpicks?\b|the drive|matrix units|Kernel shapes/i, what);
    assert.deepStrictEqual(parse(RUN), { vram: null, prompt: { tokens: 1354, rate: 337.2 }, written: { tokens: 2999, rate: 124.9 }, pass: 4.64, drafts: { passes: 647, made: 4027, kept: 2352 } });
    assert.deepStrictEqual([detail(RUN).load.blocks, detail(RUN).written.pass], [52, { all: 37.1, drafts: 7.25, model: 29.82, sampling: 0.03 }]);
    // Its own texts, of as many tokens as the other models'; a run without a warm-up file.
    for (const part of ["code", "tool", "long"]) assert.strictEqual(fs.statSync(path.join(KEYHOLE, testOf(WORD)[part])).size, 4 * TOKENS[part], part);
    const vars = { KEYHOLE_MODELS: "M", KEYHOLE_CTX: "32768" }, [M, H] = [large, draft].map(x => path.join("M", x.folder, x.shards[0].name));
    assert.deepStrictEqual(runArgs(plan(WORD, vars, KEYHOLE, [], () => true).args, "P.bin", 32, 300), ["run", M, "P.bin", "--tokens", "32", "--ctx", "32768", "--head", H, "--batch", "300"]);

    // Measured: a card of 16 GB holds all of it. Nothing of the other models' figures is in the result, the report or the tab.
    sparse(path.join(models, large.folder), { ...size(large), ...size(small), ...size(draft) });
    assert.deepStrictEqual(measurable(models), [large, small].map(f => ({ word: f.modes[0].word, file: f.id, reference: true, blocks: 52 })));
    let others = 0.9e9, env = {};
    const pc = { cpu: { name: "AMD Ryzen 7 7800X3D 8-Core Processor", threads: 16 }, gpu: { name: "AMD Radeon RX 7900 GRE", bytes: 17163091968, driver: "32.0.32029.2010" }, ram: 33913995264 };
    const b = bencher({ root: KEYHOLE, engine: [process.execPath, path.join(import.meta.dirname, "..", "fake.mjs")], folder: () => models, pc: () => pc, others: () => others, vars: () => ({ env: { ...vars, KEYHOLE_MODELS: models, ...env }, flags: [], extra: [] }) });
    // The scripted engine is no job for the rig, which another program may hold (KEYHOLE_RIG_HELD).
    const measure = async (word, more = {}) => { const set = { ...more, KEYHOLE_RIG_HELD: "1" }; Object.assign(process.env, set); await b.start(word); for (const name in set) delete process.env[name]; const { job } = b.view(); assert.strictEqual(job.state, "done", job.error); return job; };
    const seen = word => { const bench = b.view(), pick = bench.files.find(f => f.word === word), app = { bench }, w = work(app, pick); return { ...w, bars: w.bars.map(x => `${x.name}: ${x.words.map(p => p.join(" ")).join(", ")}`), kpis: kpis(app, pick).map(k => `${k.got} ${k.sub}`), rows: details(app, pick).rows }; };
    const job = await measure(WORD), text = job.report.text;
    assert.deepStrictEqual([job.got, job.drafts, job.runs, job.experts], [{ writing: 125.1, pass: 4.64, prompt: 337.2, blocks: 52, tool: 379.6, long: 355.3 }, { passes: 647, made: 4027, kept: 2352 },
        { writing: { load: 6.8, pass: { all: 37.1, drafts: 7.25, model: 29.82, sampling: 0.03 } }, tool: { load: 6.8, pass: null }, long: { load: 6.8, pass: null } }, null]);
    assert.deepStrictEqual([job.verdict, job.report.title.replace(/Keyhole [\d.]+$/, "Keyhole V")], [{ limit: "gpu", line: `${beside(125.1)} The main limit: the GPU itself, with the whole model in its memory.`, change: null }, "Benchmark: AMD Radeon RX 7900 GRE, Muse Glimmer 1.5 GSQ-RCO-IQ3_XXS, Keyhole V"]);
    for (const line of [`| Writing: the code reply of 3,000 tokens, tok/s | **125.1** | ${as(refs[0].writing)} |`, `| Tokens a pass (the draft model) | **4.64** | ${as(refs[0].pass, 2)} |`, `| A long read, 16,384 tokens, tok/s | **355.3** | ${as(refs[0].long)} |`, `| Blocks in VRAM, of 52 | **52** | ${refs[0].blocks} |`, `, ${large.id}, exact, without Faster reading\n`, "\n- Writing, ms a pass: 37.10, of it the drafts 7.25, the model 29.82, the choice of tokens 0.03; 647 passes.\n",
        "\n- The GPU's memory (16 GB): all 52 blocks of the model; other programs held 0.9 GB before the runs.\n"]) assert.ok(text.includes(line), `${line}\n${text}`);
    silent(text, "the report");
    const tab = seen(WORD);
    assert.deepStrictEqual([tab.bars, tab.box.lines, tab.rows, tab.tiers], [["The model's blocks: VRAM 52, RAM 0", "Writing, ms a pass: model 29.8, drafts 7.3, sampling 0.0"], ["Limit: the GPU.", "647 passes of 37.1 ms."], [["ms a token", "8.0", "2.6", "2.8"], ["Load, s", "6.8", "6.8", "6.8"]], undefined]);
    assert.deepStrictEqual(tab.kpis, ["125.1 3,000 tokens in 24.0 s", "380 1,200 tokens, 300 at a time", "355 16,384 tokens in 46.1 s", "4.64 4,027 drafts, 58% kept"]);
    silent(JSON.stringify(tab), "the tab");
    // Beside the reference PC's own numbers, of which there is no other card's: this PC has its parts, so once it is measured the row is its own.
    const others3 = word => { const bench = b.view(); return cards({ bench }, bench.files.find(f => f.word === word)).rows.map(r => `${r.name} ${r.writes} ${r.reads}`); };
    assert.deepStrictEqual([others3(WORD), others3(SMALL)], [["RX 9070 157 \u2013", "This PC 125 355", "RX 6900 XT 107 \u2013", "RX 6800 XT 94 \u2013", "Vega Frontier Edition 26 \u2013"], [`RX 7900 GRE ${as(refs[1].writing, 0)} ${as(refs[1].long, 0)}`, "This PC \u2013 \u2013"]]);

    // Blocks in RAM are the limit; the change is other programs' room where it holds them all, else the file with less there, else some of that room, else none.
    others = 5.5e9;
    const crowded = await measure(WORD, { FAKE_ASIDE: "8" });
    assert.deepStrictEqual([crowded.got.blocks, seen(WORD).bars[0], seen(WORD).box.lines[0], crowded.verdict], [44, "The model's blocks: VRAM 44, RAM 8", "Limit: the blocks in RAM.", { limit: "ram",
        line: `${beside(60.2)} The main limit: 8 of the model's 52 blocks lie in RAM, where the GPU reads them for every token. Other programs hold 5.5 GB of the GPU's memory: closing them lets these into VRAM.`, change: "Other programs hold 5.5 GB of the GPU's memory: closing them lets these into VRAM." }]);
    assert.ok(crowded.report.text.includes("(16 GB): 44 of the model's 52 blocks, the other 8 in RAM (1.3 GB); other programs held 5.5 GB"), crowded.report.text);
    pc.gpu.bytes = 12 * GIB;
    others = 1.2e9;
    assert.deepStrictEqual([(await measure(WORD, { FAKE_ASIDE: "15" })).verdict.change, (await measure(SMALL, { FAKE_ASIDE: "15" })).verdict.change], ["GSQ-RCO-IQ2_XS, the file that the Models page picks for this PC, has less there.", "Other programs hold 1.2 GB of the GPU's memory: closing them lets about 7 of these into VRAM."]);
    assert.strictEqual(verdictWhole({ load: { blocks: 52, moved: 15, movedGb: 2.4 }, others: 0.5e9 }).change, null);
    // With Faster reading, on a card with matrix units: the prompts read in 16 bits and the reply written so, which is compared with the reference PC's written so.
    env = { KEYHOLE_READ16: "1" };
    const both = await measure(WORD), { faster, ...plain } = refs[0];
    assert.ok(both.fast && both.report.text.includes("exact, with Faster reading: prompts read in 16 bits, and the code reply written in 16"), both.report.text);
    REFERENCE.words[WORD] = { ...plain, faster: { ...faster, writing: 190.3, pass: 6.21 } };
    assert.deepStrictEqual([true, false].map(fast => { const { writing, pass, long } = referenceOf(WORD, fast); return [writing, pass, long]; }), [[190.3, 6.21, faster.long], [plain.writing, plain.pass, plain.long]]);
    REFERENCE.words[WORD] = refs[0];
    env = {};
    // Without its draft model, which is to be downloaded; with Faster reading, on a card without matrix units, in 8 bits.
    fs.rmSync(path.join(models, draft.folder, draft.shards[0].name));
    const alone = await measure(WORD);
    assert.deepStrictEqual([alone.got.pass, alone.verdict.limit, alone.verdict.change, seen(WORD).box.lines[0]], [1, "head", "Download the draft model on the Models page.", "Limit: no draft model."]);
    // (of the run that reads the code prompt so for its speed, and of the two that read alone).
    env = { KEYHOLE_READ16: "1" };
    const quick = await measure(WORD, { FAKE_BITS: "8" });
    assert.ok(quick.fast && / GSQ-RCO-IQ3_XXS, Faster reading, /.test(quick.report.title) && quick.report.text.includes("exact, with Faster reading: prompts read in 8 bits, but for the one before the code reply"), quick.report.text);
}
