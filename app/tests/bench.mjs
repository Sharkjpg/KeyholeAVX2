// "Measure this PC" (app/bench.mjs): what a run of the engine prints read as the app reads it, a start's arguments turned
// into a run's, the report (its numbers beside the reference PC's, no path or name of the person's, GitHub's form filled
// in), the verdict and where the time goes on real runs' lines (app/tests/bench-runs: the reference PC's, an RTX 3090's,
// one where other programs' VRAM overfilled it, an RTX 3070 Laptop GPU's), what a run tells of itself as it goes on put
// together, the results kept and what changed since, other PCs' numbers of a file, and a
// measurement with the scripted engine (app/tests/fake.mjs): done, refused, failed, stopped, measured again. No
// model, no GPU, no window:  node app/tests/bench.mjs
// With it what the Benchmark tab says in each of its states (bench-words.mjs), read without a page.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { LONG, LONG_TOKENS, PIECE, PROMPT, REFERENCE, TOOL, WRITTEN, bencher, measurable, othersNow, parse, report, runArgs } from "../bench.mjs";
import { ISSUES, LONGEST, issueForm } from "../web/issue.js";
import { cardsOf } from "../bench/cards.mjs";
import { MOST, history, newest, shows, since } from "../bench/history.mjs";
import { detail, unitsOf } from "../bench/lines.mjs";
import { merged, paced, toldOf } from "../bench/progress.mjs";
import { TOKENS, testOf } from "../bench/tests.mjs";
import { EXPERTS, verdict } from "../bench/verdict.mjs";
import { where } from "../bench/where.mjs";
import { shapesOf } from "../tune/shapes.mjs";
import { APP, KEYHOLE } from "../common.mjs";
import { cause, status, whyEnded } from "../engine/ended.mjs";
import { plan } from "../engine/modes.mjs";
import { STARTS } from "../models/catalog.mjs";
import { tabWords } from "./bench-words.mjs";
import { MODEL_FILES, sparse } from "./scratch.mjs";

process.env.KEYHOLE_RIG_HELD = "1"; // the measurement's engine is the scripted one: no rig to wait for
const top = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-bench-")), models = path.join(top, "models");
const pc = { cpu: { name: "AMD Ryzen 7 7800X3D 8-Core Processor", threads: 16 }, gpu: { name: "AMD Radeon RX 7900 GRE", bytes: 17163091968, driver: "32.0.32029.2010" }, ram: 33913995264 };
const GIB = 2 ** 30, runOf = name => detail(fs.readFileSync(path.join(import.meta.dirname, "bench-runs", name), "utf8"));
// The reference PC's numbers move with a release (app/numbers.json): what the report must say of them is made from them (IQ4);
// the verdicts on the runs kept here are judged beside a speed that stays (THEN).
const IQ4 = REFERENCE.words["qwen4-35b-iq4xs"], as = (n, places = 1) => n.toLocaleString("en-US", { minimumFractionDigits: places, maximumFractionDigits: places }), THEN = { writing: 296.45 }, judge = (name, more = {}) => { const write = runOf(name); return verdict({ got: { writing: parse(fs.readFileSync(path.join(import.meta.dirname, "bench-runs", name), "utf8")).written?.rate ?? null }, ref: THEN, write, ...more }); };
try {
    // The lines the app reads, as the engine's run prints them (results of release 0.1.15, a written list cut short).
    const said = ["  RAM: 16.0 GB locked of the 16.0 asked for", "loaded in 12.1 s: 6305 experts in VRAM, room for 9322 in RAM (locked)",
        "written: [2477, 9363, 957, 348]", "prompt, in batches of up to 1354: 1354 tokens in 1.4 s = 951.20 tok/s", "written: 3000 tokens in 11.9 s = 252.61 tok/s",
        "  with the head: 713 passes, 4.21 tokens a pass; 2789 drafts made, 2287 kept"].join("\n");
    assert.deepEqual(parse(said), { vram: 6305, prompt: { tokens: 1354, rate: 951.2 }, written: { tokens: 3000, rate: 252.61 }, pass: 4.21, drafts: { passes: 713, made: 2789, kept: 2287 } });
    assert.deepEqual(parse("nothing of it"), { vram: null, prompt: null, written: null, pass: null, drafts: null });

    // A start's arguments for `serve`, as a run's: the prompt after the warm-up, the tokens, the flags without the vision file.
    const made = plan("qwen4-35b-iq4xs", { KEYHOLE_CTX: "32768" });
    assert.ok(made.args.includes("--vision") || !fs.existsSync(path.join(KEYHOLE, "models")), "the start sees pictures where its vision file is here");
    const run = runArgs([...made.args.filter((a, i, all) => a !== "--vision" && all[i - 1] !== "--vision"), "--vision", "mmproj.gguf"], "P.bin", WRITTEN);
    assert.deepEqual(run.slice(0, 6), ["run", made.args[0], made.args[1], "P.bin", "--tokens", "3000"]);
    assert.equal(run.includes("--vision") || run.includes("mmproj.gguf"), false);
    assert.equal(run[run.indexOf("--ctx") + 1], "32768");
    assert.deepEqual(runArgs(["M", "W", "--ctx", "32768"], "T.bin", 32, PIECE).slice(-2), ["--batch", "300"]);

    // The report: each number beside the reference PC's, this PC's parts, no path and no name of the person's; GitHub's
    // form for a new issue under the benchmark template, its title and body the report's.
    const got = { writing: 180.42, pass: 4.1, prompt: 700.5, vram: 5000, tool: 650.25 };
    const r = report({ word: "qwen4-35b-iq4xs", got, pc, ram: 16, extra: ["KEYHOLE_X=1"] });
    assert.equal(r.title.replace(/Keyhole [\d.]+$/, "Keyhole V"), "Benchmark: AMD Radeon RX 7900 GRE, IQ4_XS, Keyhole V");
    assert.ok(r.text.includes(`| Writing: the code reply of 3,000 tokens, tok/s | **180.4** | ${as(IQ4.writing)} |`), r.text);
    assert.ok(r.text.includes(`| Tokens a pass (the drafting head) | **4.10** | ${as(IQ4.pass, 2)} |`));
    assert.ok(r.text.includes(`| Experts in VRAM, of 10,240 | **5,000** | ${as(IQ4.vram, 0)} |`));
    const platform = process.platform === "linux" ? `Linux ${os.release()}` : "Windows ";
    assert.ok(r.text.includes(`AMD Radeon RX 7900 GRE, 16 GB, driver 32.0.32029.2010; AMD Ryzen 7 7800X3D 8-Core Processor (16 threads); 32 GB of RAM; ${platform}`));
    assert.ok(r.text.includes("; 16 GB of RAM locked for experts") && r.text.includes("Settings beyond the app's own: KEYHOLE_X=1"));
    for (const own of [os.homedir(), os.userInfo().username, top]) assert.ok(!r.text.includes(own) && !r.title.includes(own), own);
    // Nor one that the engine says, of a tune file that does not read, or that a switch of the settings has.
    const pathed = report({ word: "qwen4-35b-iq4xs", got, pc, extra: [`KEYHOLE_SSD_LOG=${path.join(os.homedir(), "reads.log")}`], unborne: `${path.join(os.homedir(), "models", "m.gguf")}: it ended`,
        shapes: shapesOf(`tune: ${path.join(os.homedir(), "Keyhole", "tune.json")} does not read as JSON: line 3: the defaults run`) }).text;
    assert.ok(!pathed.includes(os.homedir()) && ["KEYHOLE_SSD_LOG=[a path]", "ended with it: [a path]: it ended", "Kernel shapes: the defaults: [a path] does not read as JSON"].every(words => pathed.includes(words)), pathed);
    const url = new URL(issueForm("benchmark.md", r.title, [r.text]).url);
    assert.equal(url.origin + url.pathname, ISSUES);
    assert.deepEqual([url.searchParams.get("template"), url.searchParams.get("title"), url.searchParams.get("body")], ["benchmark.md", r.title, r.text]);
    assert.ok(encodeURIComponent(url.href).length <= LONGEST, `${url.href.length} characters`); // as GitHub's sign-in page gets it
    // With Faster reading the title and the text say so, and the reference PC's prompts were read with it too, where they were.
    const quick = report({ word: "qwen4-35b-iq4xs", got, pc, fast: true });
    assert.equal(quick.title, r.title.replace("IQ4_XS,", "IQ4_XS, Faster reading,"));
    assert.ok(quick.text.includes("Qwen4-35B-A3B-UD-IQ4_XS, exact, with Faster reading: prompts read in 16 bits, but for the one before the code reply") && r.text.includes("Qwen4-35B-A3B-UD-IQ4_XS, exact, without Faster reading\n"), quick.text);
    assert.ok(quick.text.includes(`| ${as(IQ4.faster.long)} |`) && quick.text.includes(`, its reads ${IQ4.faster.version} (docs/benchmarks.md)`) && r.text.includes(`| ${as(IQ4.long)} |`) && !/its reads|- Faster reading/.test(r.text), quick.text);
    const plainly = report({ word: "qwen4-35b-q6kxl", got, pc, fast: true }), unborne = report({ word: "qwen4-35b-iq4xs", got, pc, unborne: "the driver refused a kernel" });
    assert.ok(/\n- The reference PC: .*, without Faster reading/.test(plainly.text) && unborne.text.includes("\n- Faster reading was on, but the engine ended with it: the driver refused a kernel\n") && !/Faster/.test(unborne.title), plainly.text);
    const other = report({ word: "qwen4-35b-q4km", got, pc: null }); // no reference, no parts read
    // The kernel shapes the run's load took, as its lines say them (app/tune/shapes.mjs), in the report: shared numbers
    // compare only where they are known.
    const TUNED = "  tune: this card's own kernel shapes, tuned 2026-12-19 (writing +3.1%, reading +0.6% of the GPU's time saved, the noise 0.3% and 0.4%; KEYHOLE_TUNED=0: the defaults)";
    assert.deepEqual(shapesOf(`loaded in 1.0 s\n${TUNED}`), { state: "tuned", words: "this card's own, tuned 2026-12-19 (writing +3.1%, reading +0.6% of the GPU's time saved, the noise 0.3% and 0.4%)" });
    assert.deepEqual(shapesOf("  tune: the defaults are best on this card, checked 2026-12-19 (KEYHOLE_TUNED=0: the file left out)"), { state: "checked", words: "the defaults, which a tune on 2026-12-19 found best on this card" });
    assert.equal(shapesOf("tune: this card (Intel Arc A770, driver 1) has no tuned kernel shapes for this model; keyhole-cli tune (a few minutes) may make it faster").state, "none");
    assert.deepEqual(shapesOf("tune: the driver changed since this card was tuned (A to B): the defaults run; keyhole-cli tune --check (under a minute) checks it again"), { state: "unverified", words: "the defaults: the driver changed since this card was tuned (A to B)" });
    assert.deepEqual(shapesOf("tune: the first load with this card's new tune (2026-12-19) did not end: the defaults run; keyhole-cli tune --check checks it again"), { state: null, words: "the defaults: the first load with this card's new tune (2026-12-19) did not end" });
    assert.equal(shapesOf("loaded in 1.0 s: 6305 experts in VRAM").state, "built-in");
    // No line, where the switches gave every part, or the tune file was left out: said so, not "built in".
    assert.deepEqual(shapesOf("loaded in 1.0 s", { KEYHOLE_STEP_SHAPES: "0", KEYHOLE_READ_SHAPES: "0", KEYHOLE_KQ_SHAPE: "32x1g32" }),
        { state: "switches", words: "the switches' (KEYHOLE_STEP_SHAPES=0, KEYHOLE_READ_SHAPES=0, KEYHOLE_KQ_SHAPE=32x1g32)" });
    assert.equal(shapesOf("loaded in 1.0 s", { KEYHOLE_KQ_SHAPE: "32x1g32" }).state, "built-in");
    assert.deepEqual(shapesOf("loaded in 1.0 s", { KEYHOLE_TUNED: "0" }), { state: "off", words: "the defaults, the tune file left out (KEYHOLE_TUNED=0)" });
    assert.ok(report({ word: "qwen4-35b-iq4xs", got, pc, shapes: shapesOf(TUNED) }).text.includes("\n- Kernel shapes: this card's own, tuned 2026-12-19 (writing +3.1%"));
    assert.ok(!r.text.includes("Kernel shapes"), "none said where the run's lines were not read");
    assert.ok(other.text.includes("| **180.4** | – |") && other.text.includes("This PC: GPU not read; CPU not read; RAM not read"));

    // The lines of real runs read (app/bench/lines.mjs). The reference PC's first run: its load, each part's split of a
    // token's time on the CPU's clock and its experts' picks, the kernels' shapes, the matrix units (AMD's: no line).
    const gre = runOf("rx-7900-gre-write.txt");
    assert.deepEqual([gre.load.vram, gre.load.ram, gre.load.lockedGb, gre.load.used, gre.load.budget, gre.load.drive.rate], [6235, 5826, 10, 14.67, 15.24, 4.07]);
    assert.deepEqual([gre.written.tokens, gre.written.rate, gre.written.reads, gre.written.ms, gre.written.drive, gre.written.moved],
        [3000, 254.74, { vram: 96.1, ram: 3.8, ssd: 0.1 }, { gpu: 3, ssd: 0.3, cpu: 0.6 }, 0.3, 5258]);
    assert.deepEqual([gre.prompt.batch, gre.prompt.tokens, gre.prompt.rate], [1354, 1354, 888.65]);
    assert.deepEqual(gre.shapes, { read: true, step: true, experts: "gate and up in IQ4_XS 32x1g32, down in Q4_K 16x2" });
    assert.deepEqual([gre.units, runOf("rtx-3090-units-write.txt").units], [{ on: null }, { on: true, checked: true }]);
    assert.deepEqual(runOf("rx-7900-gre-read.txt").prompt.batch, 300);
    assert.deepEqual(runOf("rtx-3090-overfull-load.txt").shapes, { read: false, step: false, experts: "fewer threads a row" });
    // The units off, in each of the load's words for it (gpu.rs, mma.rs).
    assert.deepEqual(unitsOf(["the matrix units are not taken: the driver has no VK_KHR_cooperative_matrix"]), { on: false, why: "the driver has no VK_KHR_cooperative_matrix" });
    assert.deepEqual(unitsOf(["the matrix units stay off: the probe found subgroups of 64 threads"]), { on: false, why: "the probe found subgroups of 64 threads" });
    assert.deepEqual(unitsOf(["the matrix units' own check: a product differs: they stay off"]), { on: false, why: "their own check at the load: a product differs" });
    assert.equal(unitsOf(["the GPU is opened as wgpu opens it, not as the engine asks for it: no copy engine"]).on, false);

    // The verdict on each real run (app/bench/verdict.mjs). The reference PC: the CPU's experts and the drive's reads 23% of
    // a written token on the CPU's clock (its GPU waited for the CPU 10% of its time on its own clock): the GPU itself.
    assert.deepEqual(judge("rx-7900-gre-write.txt", { card: pc.gpu.bytes, others: 0.9e9 }),
        { limit: "gpu", line: "Writing 254.7 tok/s, 86% of the reference PC. The main limit: the GPU itself.", change: null });
    // An RTX 3090's: every expert in VRAM, the GPU 98% of a token: the GPU itself, other programs' 2.19 GB no matter.
    assert.deepEqual(judge("rtx-3090-write.txt", { card: 24 * GIB, others: 2.19e9 }).line, "Writing 174.5 tok/s, 59% of the reference PC. The main limit: the GPU itself, with every expert in VRAM.");
    assert.equal(judge("rtx-3090-units-write.txt", { card: 24 * GIB, others: 3.0e9 }).limit, "gpu");
    // Its memory overfull by a little: the cap named is one that the setting takes, 16 GB at most, where 16.5 would do.
    assert.equal(judge("rtx-3090-write.txt", { card: 24 * GIB, others: 4e9 }).change, "Closing them, or \"VRAM for experts, at most\" at 16 GB, gives the engine its room.");
    // The RTX 3090 whose load an engine that did not count other programs' VRAM filled: 23.72 GB beside their 2.25 of a card
    // of 24 GiB, past what Windows leaves programs: overfull, whatever the runs' split.
    const over = verdict({ got: {}, write: runOf("rtx-3090-overfull-load.txt"), card: 24 * GIB, others: 2.25e9 });
    assert.deepEqual(over, { limit: "memory", line: "The main limit: the GPU's memory is overfull: other programs hold 2.3 GB of its 24 GB beside the engine's 23.7 GB, so part of it is kept in RAM. Closing them gives the engine its room.", change: "Closing them gives the engine its room." });
    // The same load where they held 1 GB: not overfull, and no split to say more from.
    assert.deepEqual(verdict({ got: {}, write: runOf("rtx-3090-overfull-load.txt"), card: 24 * GIB, others: 1e9 }), { limit: null, line: "", change: null });
    // An RTX 3070 Laptop GPU's (8 GB): VRAM holds 1,731 experts, the CPU computes 26.5% of the picks, 42% of a token; the
    // drive 16% more. Other programs held none of its VRAM: no change to name.
    const laptop = judge("rtx-3070-laptop-write.txt", { card: 8 * GIB, others: 0 });
    assert.deepEqual(laptop, { limit: "cpu", line: "Writing 48.5 tok/s, 16% of the reference PC. The main limit: the CPU computes 26.5% of the experts' picks, 42% of a written token's time, and reads from the drive take 16% more.", change: null });
    // Its changes, each where the numbers back it (the figures given, not measured there): other programs' 1.2 GB is about
    // 600 more experts in VRAM (4,078 experts to 7 GB of RAM); 2 GB of theirs beside its 6.70 would be past the card's 8 GiB
    // less Windows' 0.5 GB: overfull. A cap that leaves 0.9 GB unused is less than RULES.free.
    assert.equal(judge("rtx-3070-laptop-write.txt", { card: 8 * GIB, others: 1.2e9 }).change, "Other programs hold 1.2 GB of the GPU's memory: closing them lets about 600 more experts into VRAM.");
    assert.equal(judge("rtx-3070-laptop-write.txt", { card: 8 * GIB, others: 2e9 }).limit, "memory");
    assert.equal(judge("rtx-3070-laptop-write.txt", { card: 8 * GIB, others: 0, limits: { vram: 4 } }).change, null);
    // Where the drive is the limit and RAM for experts was set below this PC's default, the default.
    const drive = runOf("rtx-3070-laptop-write.txt");
    drive.written.ms = { gpu: 4, ssd: 5, cpu: 2 };
    assert.deepEqual(verdict({ got: { writing: 60 }, ref: THEN, write: drive, card: 8 * GIB, others: 0, limits: { ram: 7, ramDefault: 9, ramSet: true } }),
        { limit: "drive", line: "Writing 60.0 tok/s, 20% of the reference PC. The main limit: experts read from the drive, 9.4 a token, 45% of a written token's time; the CPU's experts take 18%. \"RAM for experts\" is 7 GB, below this PC's default of 9 GB: at the default about 1,100 more experts stay in RAM.",
            change: "\"RAM for experts\" is 7 GB, below this PC's default of 9 GB: at the default about 1,100 more experts stay in RAM." });
    // No one part stands out between the thresholds; nothing but the headline where the lines are missing.
    drive.written.ms = { gpu: 6.5, ssd: 0.5, cpu: 3 };
    assert.equal(verdict({ got: { writing: 60 }, write: drive }).line, "Writing 60.0 tok/s. No one part stands out: the GPU's work takes 65% of a written token's time, the CPU's experts 30% and the drive's reads 5%.");
    assert.deepEqual(verdict({ got: { writing: 60 }, ref: THEN, write: detail("nothing of it") }), { limit: null, line: "Writing 60.0 tok/s, 20% of the reference PC.", change: null });
    // Written without a drafting head: that first, whatever the split, with how this start gets one where there is a way.
    const alone = "The main limit: no drafting head, so each pass of the GPU writes one token.", get = "Download the drafting head on the Models page.";
    assert.deepEqual(judge("rtx-3070-laptop-write.txt", { card: 8 * GIB, others: 2e9, headless: { change: get } }), { limit: "head", line: `Writing 48.5 tok/s, 16% of the reference PC. ${alone} ${get}`, change: get });
    assert.deepEqual(verdict({ got: { writing: 60 }, write: drive, headless: { change: null } }), { limit: "head", line: `Writing 60.0 tok/s. ${alone}`, change: null });
    assert.equal(EXPERTS, 10240);

    // Where the time goes (app/bench/where.mjs), the laptop's two runs: a line each, no path.
    const lines = where({ write: runOf("rtx-3070-laptop-write.txt"), read: runOf("rtx-3070-laptop-read.txt"), others: 0, card: 8 * GIB, env: {}, verdict: laptop.line });
    assert.deepEqual(lines, [
        "Writing, ms a token on the CPU's clock: the GPU's work and hand-offs 8.6 (42%), the CPU's experts 8.5 (42%), reads from the drive 3.2 (16%); the experts' picks from VRAM 73.5%, RAM 24.0%, the drive 2.5% (9.4 a token).",
        "Reading a tool's result in pieces of 300, ms a token on the CPU's clock: the GPU's work and hand-offs 2.7 (52%), the CPU's experts 2.4 (46%), reads from the drive 0.1 (2%); the experts' picks from VRAM 84.1%, RAM 14.8%, the drive 1.1% (3.4 a token).",
        "The drive at the load: 3.05 GB/s (9.90 GB of the file's 20.52 GB in 3.25 s).",
        "The GPU's memory (8 GB): the engine used 6.70 GB of a budget of 7.60 GB at the load, 1,731 experts; other programs held 0.0 GB before the runs.",
        "The matrix units: on.",
        "The kernels' shapes: reading, the card's own; writing, the card's own; the VRAM experts, gate and up in IQ4_XS 32x4/gather, down in Q4_K 16x2.",
        `As the app reads these: ${laptop.line}`]);
    // The units off by a switch, or by the load's word; shapes set by a switch; other programs' VRAM not read.
    const off = where({ write: { ...gre, units: { on: false, why: "the driver has no VK_KHR_cooperative_matrix" } }, env: { KEYHOLE_STEP_SHAPES: "q8:256x8192@1=1x1a16" } });
    assert.ok(off.includes("The matrix units: off: the driver has no VK_KHR_cooperative_matrix.") && off.some(l => l.includes("writing, set by KEYHOLE_STEP_SHAPES") && l.includes("reading, the card's own")), off.join("\n"));
    assert.ok(off.some(l => l.endsWith("other programs' use not read.")) && where({ write: gre, env: { KEYHOLE_MMA: "0" } }).includes("The matrix units: off (KEYHOLE_MMA=0)."));
    // In the report, under its numbers; still no path and no name of the person's.
    const told = report({ word: "qwen4-35b-iq4xs", got, pc, ram: 16, why: lines });
    assert.ok(told.text.includes("\n\n**Where the time goes**, from the same runs:\n\n- Writing, ms a token on the CPU's clock:") && told.text.endsWith(`- As the app reads these: ${laptop.line}`), told.text);
    for (const own of [os.homedir(), os.userInfo().username, top]) assert.ok(!told.text.includes(own), own);

    // What a run tells of itself as it goes on (app/bench/progress.mjs): its lines among the others, and what holds after each.
    assert.deepEqual([toldOf(`progress {"at":"read","tokens":8}`), toldOf("progress of the work"), toldOf("progress {half"), toldOf("loaded in 1.0 s")], [{ at: "read", tokens: 8 }, null, null, null]);
    const held = { each: 256, picks: 8, vram: [200, 100], ram: [56, 100] }, tolds = [
        { at: "loading", each: 256, vram: [200, 0], ram: [0, 0], all: [300, 156] }, { at: "loaded", ...held },
        { at: "reading", tokens: 0, of: 600, pieces: [300, 300], s: 0 }, { at: "reading", layer: 3, layers: 28, s: 0.1, from: { vram: 90, ram: 10, drive: 0 } }, { at: "reading", tokens: 600, of: 700, pieces: [100], s: 0.2 },
        { at: "read", tokens: 700, of: 700, s: 0.3, ms: { gpu: 0.7, cpu: 0.2, drive: 0 }, vram: [201, 99], ram: [55, 101] },
        { at: "writing", tokens: 5, of: 9, passes: 1, s: 0.01, text: "", newest: "let a" }, { at: "written", tokens: 9, of: 9, passes: 2, s: 0.02, text: " = 1;", newest: "\n}" }];
    const stages = []; // after each line
    for (const told of tolds) stages.push(merged(stages.at(-1) ?? null, told));
    const plain = o => JSON.parse(JSON.stringify(o)), places = { each: 256, picks: 8, vram: [201, 99], ram: [55, 101] };
    assert.deepEqual(plain(stages.slice(1)), [{ at: "loaded", ...held, all: [300, 156] }, { at: "reading", ...held, tokens: 0, of: 600, pieces: [300, 300], size: 300, s: 0 },
        { at: "reading", ...held, tokens: 0, of: 600, pieces: [300, 300], size: 300, layer: 3, layers: 28, s: 0.1, from: { vram: 90, ram: 10, drive: 0 } },
        { at: "reading", ...held, tokens: 600, of: 700, pieces: [100], size: 300, layers: 28, s: 0.2, from: { vram: 90, ram: 10, drive: 0 } }, // the layer was of the pieces before, and the last piece is short
        { at: "read", ...places, tokens: 700, of: 700, pieces: [100], size: 300, layers: 28, s: 0.3, ms: { gpu: 0.7, cpu: 0.2, drive: 0 }, from: { vram: 90, ram: 10, drive: 0 } },
        { at: "writing", ...places, tokens: 5, of: 9, passes: 1, s: 0.01, text: "", newest: "let a" }, { at: "written", ...places, tokens: 9, of: 9, passes: 2, s: 0.02, text: "let a = 1;", newest: "\n}" }]);
    let grown = null; // of a long reply the last of its text, never from the middle of a character
    for (let i = 0; i < 1000; i++) grown = merged(grown, { at: "writing", text: "", newest: "\u{1f511}" });
    assert.ok(grown.text.length <= 400 && grown.text.length >= 398 && /^(\u{1f511})+$/u.test(grown.text), String(grown.text.length));
    // Told on at most every so many ms, the last always. How often that is follows from how long the 20 asks take, which a busy PC stretches.
    const at0 = Date.now(), times = [], ask = paced(() => times.push(Date.now() - at0), 60);
    for (let i = 0; i < 20; i++) { ask(); await new Promise(resolve => setTimeout(resolve, 10)); }
    await new Promise(resolve => setTimeout(resolve, 120));
    assert.ok(times.length >= 3 && times.length < 20 && times.slice(1).every((t, i) => t - times[i] >= 55), times.join(" "));

    // Other PCs' numbers of a file (app/cards.json), the fastest writer first, the reference PC's from app/numbers.json; a PC of this one's parts marked, by its
    // whole name: an RX 7900 GRE is no RX 7900 XTX, an RX 9070 no XT. A file without a list has the reference PC's own, and one that it was not measured with none.
    const others = cardsOf("qwen4-35b-iq4xs", pc), marked = (gpu, cpu = "AMD Ryzen 9 7950X 16-Core Processor", ram = 64) => cardsOf("qwen4-35b-iq4xs", { gpu: { name: gpu }, cpu: { name: cpu }, ram: ram * GIB * 0.97 }).filter(c => c.own).map(c => c.card);
    assert.deepEqual(others.map(c => c.writes), others.map(c => c.writes).sort((a, b) => b - a));
    assert.deepEqual(others.filter(c => c.own), [{ card: "RX 7900 GRE", writes: IQ4.writing, reads: IQ4.long, own: true }]);
    assert.ok(others.length > 4 && !others.some(c => /740M/.test(c.card)) && others.some(c => c.card === "RX 9070") && others.some(c => c.reads === null), "a card measured with another file is not among them, one whose long read was not measured is");
    // With Faster reading here: the cards' reads with it, where they were measured so, and one that can and was not is marked.
    const faster = cardsOf("qwen4-35b-iq4xs", pc, true), read = (list, card) => { const { reads, plain } = list.find(c => c.card === card); return [reads, plain]; };
    assert.deepEqual([read(faster, "RX 7900 GRE"), read(faster, "RX 9070"), read(others, "RX 9070"), read(faster, "RX 7900 XTX"), read(faster, "RX 6800")], [[IQ4.faster.long, undefined], [3308, undefined], [2273, undefined], [2989, true], [724, undefined]]);
    assert.deepEqual([cardsOf("qwen4-35b-q2kxl", pc), cardsOf("qwen4-35b-q3kxl", pc)], [[{ card: "Radeon 740M", writes: 19, reads: 65 }], []]); // but with that file's
    assert.deepEqual([marked("AMD Radeon RX 7900 XTX"), marked("AMD Radeon RX 7900 XT"), marked("AMD Radeon RX 7900 XTX", "AMD Ryzen 9 7950X3D 16-Core Processor"), marked("AMD Radeon RX 7900 XTX", undefined, 32)], [["RX 7900 XTX"], [], [], []]);
    assert.deepEqual([marked("AMD Radeon(TM) 890M Graphics", "AMD Ryzen AI 9 HX PRO 370 w/ Radeon 890M", 94), marked("NVIDIA GeForce RTX 3090")], [["Radeon 890M"], []]);
    assert.deepEqual([cardsOf("qwen4-35b-q5km", null), cardsOf("qwen4-35b-q4km", pc)], [[{ card: "RX 7900 GRE", writes: REFERENCE.words["qwen4-35b-q5km"].writing, reads: REFERENCE.words["qwen4-35b-q5km"].long }], []]);

    tabWords();

    // The results kept (app/bench/history.mjs): oldest first, the newest 200, a damaged file taken as empty; what changed.
    const keptFile = path.join(top, "data", "benchmarks.json"), kept = history(keptFile);
    assert.deepEqual([kept.all(), kept.last("qwen4-35b-iq4xs"), history(null).all()], [[], null, []]);
    // A result with Faster reading is held against one with it, and one without against one without, also where it was asked for and the card could not (`asked`). The newest
    // that the tab shows with the switch on, and with it off, has its report and its experts' places, the others no more.
    const kinds = history(path.join(top, "data", "kinds.json")), keep = (writing, more) => kinds.add({ word: "w", got: { writing }, report: { title: `${writing}` }, experts: {}, ...more });
    (keep(1, { fast: true }), keep(2), keep(3, { fast: true }), keep(4));
    assert.deepEqual([undefined, true, false].map(fast => kinds.last("w", undefined, fast).got.writing), [4, 3, 4]);
    assert.deepEqual(kinds.all().map(e => [e.report?.title, "experts" in e]), [[undefined, false], [undefined, false], ["3", true], ["4", true]]);
    keep(5, { asked: true });
    assert.deepEqual([kinds.last("w", undefined, true).got.writing, kinds.last("w", undefined, false).got.writing, kinds.all().map(e => e.report?.title)], [3, 5, [undefined, undefined, undefined, undefined, "5"]]);
    keep(6);
    assert.deepEqual([newest(kinds.all(), "w", undefined, e => shows(e, true)).got.writing, newest(kinds.all(), "w", undefined, e => shows(e, false)).got.writing, kinds.all().slice(-2).map(e => e.report?.title)], [5, 6, ["5", "6"]]);
    // Each kind by its own edition of the file's test: one with Faster reading from before its reply was written behind a prompt read exactly is held against none.
    keep(7, { fast: true, edition: 2 });
    assert.deepEqual([{ fastEdition: 2 }, { fastEdition: 3 }, { edition: 2 }].map(test => [true, false].map(fast => kinds.last("w", test, fast)?.got.writing)), [[7, 6], [undefined, 6], [3, undefined]]);
    for (let i = 0; i < MOST + 2; i++) kept.add({ word: i % 2 ? "qwen4-35b-q5km" : "qwen4-35b-iq4xs", got: { writing: i } });
    assert.deepEqual([kept.all().length, kept.all()[0].got.writing, kept.last("qwen4-35b-iq4xs").got.writing], [MOST, 2, MOST]);
    fs.writeFileSync(keptFile, "{ damaged");
    assert.deepEqual(kept.all(), []);
    fs.rmSync(keptFile);
    assert.deepEqual(since({ got: { writing: 250 }, driver: "B", version: "0.1.20" }, { got: { writing: 274.42 }, driver: "A", version: "0.1.20" }),
        { writing: 250 / 274.42 - 1, driver: { from: "A", to: "B" }, version: null });
    assert.equal(since({ got: {} }, null), null);

    // Other programs' VRAM, read once by the engine's `watch` before a measurement: the scripted one's says the card holds
    // 15.9 GB of which this process 15.06 (app/tests/fake.mjs, WATCH). On Linux the kernel's files are read instead.
    const otherVram = await othersNow([process.execPath, path.join(import.meta.dirname, "fake.mjs")]);
    if (process.platform === "win32") assert.equal(Math.round(otherVram / 1e6), 840);
    else assert.ok(otherVram === null || otherVram >= 0, String(otherVram));

    // With the scripted engine: no file here, nothing to measure; the IQ4_XS file put in place (sparse files of its sizes).
    assert.deepEqual(measurable(models), []);
    sparse(models, Object.fromEntries(Object.entries(MODEL_FILES).filter(([name]) => name.includes("IQ4_XS"))));
    fs.mkdirSync(path.join(models, "Qwen4-35B-A3B-GGUF"), { recursive: true });
    fs.writeFileSync(path.join(models, "Qwen4-35B-A3B-GGUF", "mtp-Qwen4-35B-A3B-Q4_0.gguf"), "the drafting head"); // a start drafts where its head is here
    assert.deepEqual(measurable(models), [{ word: "qwen4-35b-iq4xs", file: "Qwen4-35B-A3B-UD-IQ4_XS", reference: true, layers: 40, experts: 10240 }]);
    let serving = false, tells = 0, parts = pc, read16 = {};
    const logged = [], steps = [], fars = []; // each state and step the page is told, once each in a row; and how far the runs were, as it is told
    const b = bencher({ root: KEYHOLE, engine: [process.execPath, path.join(import.meta.dirname, "fake.mjs")], folder: () => models, pc: () => parts, running: () => serving, others: () => 0.9e9, kept: keptFile, printed: path.join(top, "measure-last.log"),
        tell: () => { tells++; const j = b.view().job, now = j && `${j.state}${j.step ? ` ${j.step}` : ""}`; if (now && steps.at(-1) !== now) steps.push(now); }, far: live => fars.push({ ...live, state: b.view().job.state }), say: line => logged.push(line), vars: () => ({ env: { KEYHOLE_MODELS: models, KEYHOLE_CTX: "32768", ...read16 }, flags: [], extra: [] }) });
    assert.deepEqual(b.view(), { files: measurable(models), last: {}, cards: { "qwen4-35b-iq4xs": others }, job: null });
    assert.throws(() => b.start("qwen"), e => e.status === 400);
    assert.throws(() => b.start("qwen4-35b-q5km"), e => e.status === 409 && /not downloaded/.test(e.message));
    serving = true;
    assert.throws(() => b.start("qwen4-35b-iq4xs"), e => e.status === 409 && /stop it first/.test(e.message));
    serving = false;
    await b.start("qwen4-35b-iq4xs");
    const job = b.view().job;
    assert.equal(job.state, "done", job.error);
    // The scripted engine writes 3,000 tokens in 12 s and reads a prompt in 1.4 s: the code prompt's 1,354 tokens, the
    // tool's 1,200, its load of the second run with more experts in VRAM, as a run with pieces of 300 has, and the long
    // prompt's 16,384.
    assert.deepEqual(job.got, { writing: 250, pass: 4.2, prompt: 967.14, vram: 6305, tool: 857.14, long: 11702.86 });
    assert.ok(job.report.text.includes(`| A long read, 16,384 tokens, tok/s | **11,702.9** | ${as(IQ4.long)} |`), job.report.text);
    assert.ok(job.report.text.includes(`| **250.0** | ${as(IQ4.writing)} |`));
    assert.ok(job.report.text.includes("\n- Kernel shapes: built in (the card family's set, or the engine's own where a tune does not cover the file)\n"), job.report.text);
    assert.ok(logged.at(-1).startsWith("bench: Qwen4-35B-A3B-UD-IQ4_XS wrote 250 tok/s (4.2 tokens a pass)") && tells >= 3);
    // Its verdict and where the time goes, from the scripted engine's lines (the reference PC's), in the report too; the
    // result kept, with nothing before it.
    const beside = `Writing 250.0 tok/s, ${Math.round(25000 / IQ4.writing)}% of the reference PC. The main limit: the GPU itself.`;
    assert.deepEqual(job.verdict, { limit: "gpu", line: beside, change: null });
    assert.ok(job.report.text.includes("\n- The GPU's memory (16 GB): the engine used 14.67 GB of a budget of 15.24 GB at the load, 6,305 experts; other programs held 0.9 GB before the runs.\n"), job.report.text);
    assert.ok(!/progress/.test(job.report.text), "what the runs told as they went on is in no report");
    // The figures behind it: the passes and drafts, a token's milliseconds and its picks in each run as the engine told them at the end (two places, where its last
    // lines have one), and the experts of each of the 40 layers in VRAM and RAM as the reply ended.
    assert.deepEqual([job.drafts, job.runs], [{ passes: 714, made: 10, kept: 8 }, { writing: { ms: { gpu: 3.04, cpu: 0.58, drive: 0.31 }, from: { vram: 96.1, ram: 3.8, drive: 0.1 } },
        ...Object.fromEntries(["tool", "long"].map(run => [run, { ms: { gpu: 0.71, cpu: 0.22, drive: 0.18 }, from: { vram: 96.3, ram: 3.5, drive: 0.2 } }])) }]);
    const sum = list => list.reduce((a, b) => a + b, 0);
    assert.deepEqual([job.experts.each, job.experts.vram.length, sum(job.experts.vram), sum(job.experts.vram) + sum(job.experts.ram), job.live], [256, 40, 6305, 10240, null]);
    assert.ok(job.report.text.includes(`- As the app reads these: ${beside}`));
    assert.deepEqual([job.before, job.changed, job.lastTime], [null, null, ""]);
    const first = history(keptFile).all(), { limit, ...rest } = first[0];
    assert.deepEqual([rest.drafts, rest.runs, rest.experts, rest.verdict, rest.report], [job.drafts, job.runs, job.experts, job.verdict, job.report]); // all that the tab shows of it after a restart
    assert.deepEqual(first.map(e => [e.word, e.file, e.version, e.gpu, e.driver, e.ctx, e.got, e.limit]),
        [["qwen4-35b-iq4xs", "Qwen4-35B-A3B-UD-IQ4_XS", job.report.title.split("Keyhole ").at(-1), pc.gpu.name, pc.gpu.driver, 32768, job.got, "gpu"]]);
    assert.ok(!fs.readFileSync(keptFile, "utf8").includes(os.homedir()));
    assert.match(b.view().last["qwen4-35b-iq4xs"].line, /^Last measured \d+ \w+: writing 250\.0 tok\/s \(Keyhole [\d.]+, driver 32\.0\.32029\.2010\)\.$/);
    // What the page was told as the runs went: each run's load until its line "loaded in", then the run itself.
    assert.deepEqual(steps, ["waiting", "writing loading", "writing running", "reading loading", "reading running", "long loading", "long running", "done"]);
    for (const f of [PROMPT, TOOL]) assert.ok(fs.statSync(path.join(KEYHOLE, f)).size > 0, f);
    assert.equal(fs.statSync(path.join(KEYHOLE, LONG)).size, 4 * LONG_TOKENS, "the long prompt's tokens, four bytes each");
    // Measured again after the GPU's driver changed: the card says the last result, the change of speed and of the driver.
    parts = { ...pc, gpu: { ...pc.gpu, driver: "32.0.40000.1" } };
    await b.start("qwen4-35b-iq4xs");
    const again = b.view().job;
    assert.deepEqual([again.before.got, again.changed.writing, again.changed.driver], [job.got, 0, { from: "32.0.32029.2010", to: "32.0.40000.1" }]);
    assert.match(again.lastTime, /^Last time, \d+ \w+: writing 250\.0 tok\/s \(Keyhole [\d.]+, driver 32\.0\.32029\.2010\)\. About the same now\. Since: the GPU's driver 32\.0\.32029\.2010 then, 32\.0\.40000\.1 now\.$/);
    assert.equal(history(keptFile).all().length, 2);
    // With Faster reading switched on (the setting's variable, `read16`) the results of exact mode are not shown for its own. A card that cannot read so says that at the load:
    // what is measured there is exact, by its report and beside the result it is held against, and it is what the tab shows with the switch on, and with it off.
    read16 = { KEYHOLE_READ16: "1" };
    assert.deepEqual([b.view().files[0].fast, b.view().last], [true, {}]);
    process.env.FAKE_NO_READ16 = "1";
    await b.start("qwen4-35b-iq4xs");
    delete process.env.FAKE_NO_READ16;
    const refused = b.view().job;
    assert.deepEqual([refused.asked, refused.fast, refused.before.got, /, exact, without Faster reading\n/.test(refused.report.text), b.view().last["qwen4-35b-iq4xs"].asked, history(keptFile).all().map(e => !!e.asked)], [true, false, job.got, true, true, [false, false, true]]);
    read16 = {};
    assert.deepEqual([b.view().files[0].fast, b.view().last["qwen4-35b-iq4xs"].asked], [undefined, true]);
    // An engine that tells nothing of its runs, of a release before that: measured as before, its last lines' figures, no experts by layer.
    fars.length = 0;
    process.env.FAKE_NO_PROGRESS = "1";
    await b.start("qwen4-35b-iq4xs");
    delete process.env.FAKE_NO_PROGRESS;
    assert.deepEqual([b.view().job.state, b.view().job.got, b.view().job.runs.writing, b.view().job.experts, fars.length], ["done", job.got, { ms: { gpu: 3, cpu: 0.6, drive: 0.3 }, from: { vram: 96.1, ram: 3.8, drive: 0.1 } }, null, 0]);
    // On an integrated GPU, whose bytes are the driver's budget of the PC's RAM: the engine fills it as it should, which is
    // no overfull memory, and other programs' part is out of the budget already.
    parts = { ...pc, gpu: { ...pc.gpu, integrated: true, bytes: 14.9e9 } };
    await b.start("qwen4-35b-iq4xs");
    assert.deepEqual(b.view().job.verdict, { limit: "gpu", line: beside, change: null });
    parts = pc;
    // Without the drafting head's file here the start writes a token a pass, and the verdict says where to get it.
    const headFile = path.join(models, "Qwen4-35B-A3B-GGUF", "mtp-Qwen4-35B-A3B-Q4_0.gguf");
    fs.renameSync(headFile, `${headFile}.away`);
    await b.start("qwen4-35b-iq4xs");
    assert.deepEqual([b.view().job.got.pass, b.view().job.verdict.limit, b.view().job.verdict.change], [null, "head", get]);
    fs.renameSync(`${headFile}.away`, headFile);
    // With Faster reading the load says so, and so do the report and the result kept: it is held against no exact one.
    process.env.KEYHOLE_READ16 = "1";
    await b.start("qwen4-35b-iq4xs");
    delete process.env.KEYHOLE_READ16;
    const quickJob = b.view().job, entries = history(keptFile).all();
    assert.ok(/, IQ4_XS, Faster reading, Keyhole /.test(quickJob.report.title) && /, exact, with Faster reading: /.test(quickJob.report.text), quickJob.report.title);
    assert.deepEqual([entries.at(-1).fast, entries.at(-2).fast, quickJob.before], [true, undefined, null]);
    // Its prompt was read so in a run of its own; the reply is the one behind a prompt read exactly, where the scripted engine writes 7.9 tokens a pass behind one read in 16 bits.
    assert.deepEqual([quickJob.got, entries.at(-1).edition], [job.got, 2]);
    assert.equal(b.view().last["qwen4-35b-iq4xs"].fast, undefined); // the tab shows it where the switch is on, and an exact one where it is off
    read16 = { KEYHOLE_READ16: "1" };
    assert.equal(b.view().last["qwen4-35b-iq4xs"].report.title, quickJob.report.title);
    read16 = {};
    // A card that does not bear it: the first run ends of it, and all is measured without, which the report says.
    [read16, process.env.FAKE_BREAK16] = [{ KEYHOLE_READ16: "1" }, "run"];
    await b.start("qwen4-35b-iq4xs");
    delete process.env.FAKE_BREAK16;
    const without = b.view().job;
    assert.deepEqual([without.state, without.asked, without.fast, without.got, without.report.text.includes("the engine ended with it: the driver refused a kernel")], ["done", true, false, job.got, true]);
    read16 = {};
    // A run that panics says what lies under the panic, not the last line of what the engine says as it puts its things away.
    process.env.FAKE_RUN_FAIL = "panic";
    await b.start("qwen4-35b-iq4xs");
    assert.deepEqual([b.view().job.state, b.view().job.error], ["error", "no score of the next token is a number: what the GPU computed is broken"]);
    assert.deepEqual(["", "error: the GPU stopped answering\nread ahead: 5 experts", "one\ntwo", "thread 'main' panicked at a.rs:1:2:\nwgpu error: Validation Error\n\nCaused by:\n  In Device::create_buffer\n    Not enough memory left.\n\nread ahead"].map(cause),
        ["", "the GPU stopped answering", "", "wgpu error: Validation Error; In Device::create_buffer; Not enough memory left.; read ahead"]);
    // A run that ends without a word on why, as in a crash of the card's driver, says so: its last line is no cause (issue #117). What it printed is kept for a report, and
    // the key for other devices, which its variables may hold, is not in that file.
    assert.deepEqual([status(1), status(0xC0000005), status("SIGKILL")], ["status 1", "status 0xC0000005 (a crash)", "status SIGKILL"]);
    assert.deepEqual([whyEnded("one\ntwo\nerror: the engine has ended\n", 3), whyEnded("", 3), whyEnded("error: no file\ntwo", 1)],
        ["the engine ended by itself, with status 3, and did not say why; its last line was: two", "the engine ended by itself, with status 3, and did not say why", "no file"]);
    read16 = { KEYHOLE_READ16: "1", KEYHOLE_LAN_KEY: "a-key-of-this-check" };
    process.env.FAKE_RUN_FAIL = "silent";
    await b.start("qwen4-35b-iq4xs");
    read16 = {};
    const silent = b.view().job, printed = fs.readFileSync(path.join(top, "measure-last.log"), "utf8");
    assert.ok(!("failed" in silent), "what the failed runs printed goes to its file, not to the page with every state");
    assert.deepEqual([silent.state, silent.error, silent.log], ["error", "the engine ended by itself, with status 3, and did not say why; its last line was: the matrix units: a run's products in the engine's own kernels", path.relative(KEYHOLE, path.join(top, "measure-last.log"))]);
    assert.ok(/^Keyhole [\d.]+, /.test(printed) && printed.split("the engine ended with status 3\n").length === 3 && printed.split(" (Faster reading)\n").length === 2 && !printed.includes("a-key-of-this-check"), printed);
    // A run that fails otherwise says the engine's error; one stopped says so and keeps nothing. Its engine was asked to stop
    // through its stop file, as the app's engine is, so that it leaves the GPU nothing to wait on: not ended hard.
    process.env.FAKE_RUN_FAIL = "1";
    await b.start("qwen4-35b-iq4xs");
    assert.deepEqual([b.view().job.state, b.view().job.error], ["error", "the model's file could not be read"]);
    delete process.env.FAKE_RUN_FAIL;
    const stopped = path.join(top, "stopped.txt");
    process.env.FAKE_STOPPED = stopped;
    process.env.FAKE_RUN_MS = "5000";
    fars.length = 0;
    const under = b.start("qwen4-35b-iq4xs");
    assert.throws(() => b.start("qwen4-35b-iq4xs"), e => e.status === 409 && /already/.test(e.message));
    await new Promise(resolve => setTimeout(resolve, 300));
    assert.deepEqual([b.view().job.state, b.view().job.step], ["writing", "loading"]);
    const loadedAt = Date.now();
    while (b.view().job.step === "loading" && Date.now() - loadedAt < 5000) await new Promise(resolve => setTimeout(resolve, 50));
    assert.deepEqual([b.view().job.state, b.view().job.step], ["writing", "running"]); // the load over at half of FAKE_RUN_MS
    // Meanwhile the page is told how far it is, ten times a second at most: the load's experts, more each time, then the prompt and the reply.
    const goes = Date.now();
    while (b.view().job.live?.at !== "writing" && Date.now() - goes < 5000) await new Promise(resolve => setTimeout(resolve, 50));
    const loads = fars.filter(f => f.at === "loading").map(f => sum(f.vram) + sum(f.ram)), took = Date.now() - loadedAt;
    assert.ok(loads.length >= 8 && loads.every((n, i) => !i || n > loads[i - 1]) && fars.length <= took / 100 + 6, `${fars.length} in ${took} ms: ${loads.join(" ")}`);
    assert.ok(["reading", "writing"].every(at => fars.some(f => f.at === at && f.state === "writing" && f.vram.length === 40)) && b.view().job.live.newest, fars.map(f => f.at).join(" "));
    await b.stop();
    await under;
    assert.deepEqual([b.view().job.state, b.view().job.error, b.view().job.got, b.view().job.live], ["stopped", "", {}, null]);
    assert.match(fs.existsSync(stopped) ? fs.readFileSync(stopped, "utf8") : "", /^asked \d+\n$/, "the stopped run's engine was not asked through its stop file");
    delete process.env.FAKE_RUN_MS;
    delete process.env.FAKE_STOPPED;

    // A file of one's own (the settings' `own`): measurable where it is Qwen4-35B-A3B's by its last check and its file is
    // here; measured as a start of it runs (its own flags; `--name`, which only `serve` takes, left out of a run); its
    // report says that it does not compare, stands beside no reference, and holds no path of it.
    const mine = path.join(top, "my models", "Swift-Qwen4-35B-A3B-IQ4_XS.gguf");
    fs.mkdirSync(path.dirname(mine), { recursive: true });
    fs.writeFileSync(mine, "GGUF a fine-tune of the model");
    const owns = [{ id: "a1", name: "Swift-Qwen4-35B-A3B-IQ4_XS", model: mine, ple: "", mtp: "default", mtpFile: "", vision: "", family: "Qwen4-35B-A3B" },
        { id: "b2", name: "Flash-mine", model: mine, ple: "", mtp: "default", mtpFile: "", vision: "", family: "Qwen3.8-Flash-Next" },
        { id: "c3", name: "Gone", model: path.join(top, "no such file.gguf"), ple: "", mtp: "default", mtpFile: "", vision: "", family: "Qwen4-35B-A3B" }];
    assert.deepEqual(measurable(models, owns).filter(f => f.own), [{ word: "own:a1", file: "Swift-Qwen4-35B-A3B-IQ4_XS", reference: false, own: true, layers: 40, experts: 10240 }]);
    assert.deepEqual(runArgs(["M", "W", "--ple", "T", "--mtp", "default", "--name", "Swift"], "P.bin", 2), ["run", "M", "W", "P.bin", "--tokens", "2", "--ple", "T", "--mtp", "default"]); // its n-gram table with it
    const ob = bencher({ root: KEYHOLE, engine: [process.execPath, path.join(import.meta.dirname, "fake.mjs")], folder: () => models, owns: () => owns, pc: () => pc, others: () => 0.9e9,
        vars: () => ({ env: { KEYHOLE_MODELS: models, KEYHOLE_CTX: "32768" }, flags: [], extra: [] }) });
    assert.ok(ob.view().files.some(f => f.word === "own:a1" && f.own));
    assert.throws(() => ob.start("own:zz"), e => e.status === 400);
    assert.throws(() => ob.start("own:b2"), e => e.status === 409 && /not of a model that this measures/.test(e.message));
    assert.throws(() => ob.start("own:c3"), e => e.status === 409);
    await ob.start("own:a1");
    const ownJob = ob.view().job;
    assert.equal(ownJob.state, "done", ownJob.error);
    assert.deepEqual([ownJob.file, ownJob.own, ob.view().cards["own:a1"]], ["Swift-Qwen4-35B-A3B-IQ4_XS", true, []]);
    assert.equal(ownJob.report.title.replace(/Keyhole [\d.]+$/, "Keyhole V"), "Benchmark: AMD Radeon RX 7900 GRE, Swift-Qwen4-35B-A3B-IQ4_XS (own file), Keyhole V");
    assert.ok(ownJob.report.text.includes("\n- A file of one's own, not one of the app's catalog: its numbers do not compare with the reference PC's"), ownJob.report.text);
    assert.ok(ownJob.report.text.includes("| A long read, 16,384 tokens, tok/s | **11,702.9** | – |"), ownJob.report.text);
    assert.deepEqual([ownJob.verdict.limit, ownJob.verdict.change], ["head", "None was found that fits it: with the file chosen, the Start page offers the drafting head to download, or takes one of your own."]);
    for (const part of [mine, "my models"]) assert.ok(!ownJob.report.text.includes(part), part);

    // NemoChonk-Nano's files: a test of as many tokens as Qwen4-35B-A3B's, its own; a report that counts them and its 14,336 experts beside the reference PC's, with no
    // line of matrix units it does not take; its drafts counted where its head is here, and its head asked for where it is not.
    const nemo = path.join(top, "nemo"), NEMO = "nemochonk-gsq-iq3xxs", file = STARTS.find(s => s.word === NEMO).file, ref = REFERENCE.words[NEMO];
    sparse(path.join(nemo, file.folder), { [file.shards[0].name]: file.shards[0].size });
    assert.deepEqual(measurable(nemo), [{ word: NEMO, file: file.id, reference: true, layers: 28, experts: 14336 }]);
    for (const name of ["code", "tool", "long"]) {
        const [own, qwen4] = [NEMO, "qwen4-35b-iq4xs"].map(word => { const bytes = fs.readFileSync(path.join(KEYHOLE, testOf(word)[name])); return Array.from({ length: bytes.length / 4 }, (_, i) => bytes.readUInt32LE(4 * i)); });
        assert.deepEqual([own.length, qwen4.length, own[0], own.every(id => id < 262144)], [TOKENS[name], TOKENS[name], 1, true], name);
    }
    const nb = bencher({ root: KEYHOLE, engine: [process.execPath, path.join(import.meta.dirname, "fake.mjs")], folder: () => nemo, pc: () => pc, others: () => 0.9e9, vars: () => ({ env: { KEYHOLE_MODELS: nemo, KEYHOLE_CTX: "32768" }, flags: [], extra: [] }) });
    await nb.start(NEMO);
    let nj = nb.view().job;
    assert.deepEqual([nj.state, nj.error, nj.experts.vram.length, nj.got.pass, nj.verdict.limit, nj.verdict.change], ["done", "", 28, 1.8, "head", get]);
    assert.equal(nj.verdict.line, `Writing 250.0 tok/s, ${Math.round(25000 / ref.writing)}% of the reference PC. The main limit: no drafting head, so only what can be copied from the context is drafted. ${get}`);
    assert.ok(nj.report.text.includes(`| Tokens a pass (no drafting head: drafts copied from the context alone) | **1.80** | ${as(ref.pass, 2)} |`), nj.report.text);
    sparse(path.join(nemo, "NemoChonk-Nano-95B-A7B-Preview-GGUF"), { "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf": 1000 });
    await nb.start(NEMO);
    nj = nb.view().job;
    assert.deepEqual([nj.verdict.limit, nj.report.title.replace(/Keyhole [\d.]+$/, "Keyhole V")], ["gpu", "Benchmark: AMD Radeon RX 7900 GRE, NemoChonk-Nano GSQ-RCO-IQ3_XXS, Keyhole V"]);
    for (const line of [`| Tokens a pass (the drafting head, and drafts copied from the context) | **1.80** | ${as(ref.pass, 2)} |`, `| Writing: the code reply of 3,000 tokens, tok/s | **250.0** | ${as(ref.writing)} |`, `| Reading the code prompt, 1,354 tokens, tok/s | **967.1** | ${as(ref.prompt)} |`, `| A tool's result, 1,200 tokens in pieces of 300, tok/s | **857.1** | ${as(ref.tool)} |`, `| A long read, 16,384 tokens, tok/s | **11,702.9** | ${as(ref.long)} |`, `| Experts in VRAM, of 14,336 | **6,305** | ${as(ref.vram, 0)} |`]) assert.ok(nj.report.text.includes(line), `${line}\n${nj.report.text}`);
    assert.ok(!/matrix units|kernels' shapes/.test(nj.report.text) && nj.report.text.split("**Where the time goes**")[1].match(/\n- /g).length >= 4, nj.report.text);
    // A result kept of the test that the model had up to release 0.1.29 is none to compare with; one of this test is.
    const keptNemo = path.join(top, "nemo-kept.json"), kb = bencher({ root: KEYHOLE, engine: [process.execPath, path.join(import.meta.dirname, "fake.mjs")], folder: () => nemo, pc: () => pc, others: () => 0.9e9, kept: keptNemo, vars: () => ({ env: { KEYHOLE_MODELS: nemo, KEYHOLE_CTX: "32768" }, flags: [], extra: [] }) });
    history(keptNemo).add({ at: new Date().toISOString(), version: "0.1.29", word: NEMO, file: file.id, got: { writing: 149.2 } });
    assert.deepEqual(kb.view().last, {});
    await kb.start(NEMO);
    assert.deepEqual([kb.view().job.before, kb.view().job.lastTime, kb.view().last[NEMO].got.writing], [null, "", 250]);
    await kb.start(NEMO);
    assert.equal(kb.view().job.before.got.writing, 250);
    // With Faster reading switched on it is measured with it, as Qwen4-35B-A3B's files are, and no exact result is held against that.
    const rb = bencher({ root: KEYHOLE, engine: [process.execPath, path.join(import.meta.dirname, "fake.mjs")], folder: () => nemo, pc: () => pc, others: () => 0.9e9, kept: keptNemo, vars: () => ({ env: { KEYHOLE_MODELS: nemo, KEYHOLE_CTX: "32768", KEYHOLE_READ16: "1" }, flags: [], extra: [] }) });
    assert.deepEqual([rb.view().files[0].fast, rb.view().last], [true, {}]);
    await rb.start(NEMO);
    assert.deepEqual([rb.view().job.error, rb.view().job.fast, rb.view().job.before, rb.view().job.report.title.replace(/Keyhole [\d.]+$/, "Keyhole V")], ["", true, null, "Benchmark: AMD Radeon RX 7900 GRE, NemoChonk-Nano GSQ-RCO-IQ3_XXS, Faster reading, Keyhole V"]);
    // Where its drive is the limit and another of its files is held by this PC's memory, that file is the change.
    drive.written.ms = { gpu: 4, ssd: 5, cpu: 2 };
    assert.equal(verdict({ got: { writing: 60 }, write: drive, experts: 14336, instead: "GSQ-RCO-IQ3_XXS" }).change, "GSQ-RCO-IQ3_XXS, the file that the Models page picks for this PC, seldom reads the drive.");

    // The change names another file only where this PC's memory holds that one: on a card of 16 GB beside 32 GB of RAM IQ3_XXS for UD-Q4_K_XL,
    // beside 16 GB none, since every file of the model reads the drive there.
    const big = STARTS.find(s => s.word === "nemochonk-q4kxl").file;
    sparse(path.join(nemo, big.folder), Object.fromEntries(big.shards.map(s => [s.name, s.size])));
    for (const [ram, says] of [[32, "GSQ-RCO-IQ3_XXS, the file that the Models page picks for this PC, seldom reads the drive."], [16, null]]) {
        const at = { ...pc, ram: ram * 2 ** 30, gpu: { ...pc.gpu, bytes: 16 * 2 ** 30 } };
        const b = bencher({ root: KEYHOLE, engine: [process.execPath, path.join(import.meta.dirname, "fake.mjs")], folder: () => nemo, pc: () => at, others: () => 0.9e9, vars: () => ({ env: { KEYHOLE_MODELS: nemo, KEYHOLE_CTX: "32768", FAKE_BENCH_DRIVE: "1" }, flags: [], extra: [] }) });
        await b.start("nemochonk-q4kxl");
        assert.deepEqual([b.view().job.error, b.view().job.verdict.limit, b.view().job.verdict.change], ["", "drive", says], `${ram} GB of RAM`);
    }

    // The app's host gone in the middle of a measurement (ended hard, as by the Task Manager): the engine does not run on,
    // and the rig the measurement held is freed at once by the engine's watcher (engine/watch.mjs). On Windows the engine
    // ends with the host's process (Node's job); elsewhere the watcher asks it to stop through its file, unless it has ended by
    // itself: one that tells its progress does so at its next line, which nobody reads any more. So this one tells none. The host here is a
    // process of its own, with a Keyhole folder and rig of its own (no git: the rig is in its results/cache).
    const own = path.join(top, "keyhole"), pids = path.join(top, "pids.txt"), asked = path.join(top, "asked.txt"), lock = path.join(own, "results", "cache", "rig.lock");
    for (const f of [PROMPT, TOOL]) { fs.mkdirSync(path.dirname(path.join(own, f)), { recursive: true }); fs.copyFileSync(path.join(KEYHOLE, f), path.join(own, f)); }
    const runner = path.join(top, "host.mjs");
    fs.writeFileSync(runner, `import { bencher } from ${JSON.stringify(pathToFileURL(path.join(APP, "bench.mjs")).href)};
const [root, models, fake] = process.argv.slice(2);
bencher({ root, engine: [process.execPath, fake], folder: () => models, vars: () => ({ env: { KEYHOLE_MODELS: models, KEYHOLE_CTX: "32768" }, flags: [], extra: [] }) }).start("qwen4-35b-iq4xs");
setInterval(() => {}, 1000);
`);
    const env = { ...process.env, FAKE_RUN_MS: "120000", FAKE_PIDS: pids, FAKE_STOPPED: asked, FAKE_NO_PROGRESS: "1" };
    delete env.KEYHOLE_RIG_HELD;
    const host = spawn(process.execPath, [runner, own, models, path.join(import.meta.dirname, "fake.mjs")], { env, stdio: "ignore", windowsHide: true });
    const alive = pid => { try { process.kill(pid, 0); return true; } catch { return false; } };
    let engine = 0;
    try {
        for (let i = 0; i < 200 && !(engine && fs.existsSync(path.join(lock, "who"))); i++) { await new Promise(resolve => setTimeout(resolve, 50)); engine = +(fs.existsSync(pids) ? fs.readFileSync(pids, "utf8").trim() : 0); }
        assert.ok(engine && alive(engine) && /: measure this PC \(process \d+/.test(fs.readFileSync(path.join(lock, "who"), "utf8")), "the measurement's engine under way, the rig held");
        const killed = Date.now();
        host.kill();
        for (let i = 0; i < 200 && (alive(engine) || fs.existsSync(lock)); i++) await new Promise(resolve => setTimeout(resolve, 50));
        assert.deepEqual([alive(engine), fs.existsSync(lock), fs.existsSync(asked) ? fs.readFileSync(asked, "utf8") : ""], [false, false, process.platform === "win32" ? "" : `asked ${engine}\n`],
            `${(Date.now() - killed) / 1000} s after the host was ended: its engine runs on or was not asked to stop, or the rig is held`);
    } finally {
        host.kill();
        if (engine && alive(engine)) process.kill(engine);
    }
    console.log("ok: a run read, a start's arguments as a run's, the report and its link, real runs' lines read and judged (the reference PC, an RTX 3090, one overfull, an RTX 3070 Laptop GPU), where the time goes, results kept, others' VRAM read, measured, refused, failed, stopped (asked through its file), measured again with a new driver, with Faster reading and by an engine that tells nothing as it goes, how far a run is told ten times a second, other PCs' cards, a file of one's own measured and marked; the host gone, its engine stopped and the rig freed");
} finally {
    fs.rmSync(top, { recursive: true, force: true });
}
