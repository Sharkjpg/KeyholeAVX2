#!/usr/bin/env node
// "Measure this PC" (the Benchmark tab, docs/app.md): the README's own measurement of a file of Qwen4-35B-A3B, NemoChonk-Nano or Muse Glimmer on this PC, in
// one click, and a report of it to share. Three runs of the engine's `run`, the file as the app starts it at a context of
// 32,768 (app/engine/modes.mjs, with this PC's settings: its RAM, its models' folder, its switches): the code prompt's
// reply of 3,000 tokens, after the prompt's 1,354 tokens are read (the README's writing), then a tool's result: 1,200
// tokens of an article read in pieces of 300 (the README's "150 to 300 tokens at a time"), then a long read: 16,384
// tokens of the README's long prompt read as the app reads a long prompt (its pieces as long as the engine's own, which
// the card's matrix units take where they are on). With Faster reading a fourth run, before them, reads the code prompt in
// 16 bits for its speed, and the reply is written behind the prompt read exactly. The other models' tests are of as many tokens, their own (app/bench/tests.mjs,
// which files are measured and with what). The engine must not serve
// meanwhile, and the rig is held, as for a start. The report gives this PC's parts, the app's version, the file and
// each number beside the reference PC's, then where the time goes (app/bench/where.mjs) and the verdict: the main limit on
// this PC and one change where the numbers back one (app/bench/verdict.mjs), from what the same runs print and the VRAM
// other programs held before them. It holds no path and no name of the person's, and the app sends it nowhere: Share
// opens GitHub's form for a new issue with it filled in, for the person to read and send. Each result is kept on this PC
// (app/bench/history.mjs), and the tab shows what the last one gave and what changed since. While a run goes on its engine
// tells how far it is, which the tab shows as it comes (app/bench/progress.mjs).
//
//   node app/bench.mjs [WORD] [--models DIR]    the same from a terminal (WORD: qwen4-35b-iq4xs unless another is
//                                               given; DIR: Keyhole's models folder unless another is given)
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DATA, KEYHOLE, engineExe, fold } from "./common.mjs";
import { status, whyEnded } from "./engine/ended.mjs";
import { take } from "./engine/rig.mjs";
import { FAMILIES, likeOf, plan } from "./engine/modes.mjs";
import { ask, stopFile, watched } from "./engine/serve.mjs";
import { loadOf } from "./engine/load.mjs";
import { cardsOf } from "./bench/cards.mjs";
import { editionOf, history, newest, shows, since } from "./bench/history.mjs";
import { detail } from "./bench/lines.mjs";
import { merged, paced, toldOf } from "./bench/progress.mjs";
import { TOKENS, measured, testOf } from "./bench/tests.mjs";
import { verdict } from "./bench/verdict.mjs";
import { where } from "./bench/where.mjs";
import { blocksIn, verdictWhole, whereWhole } from "./bench/whole.mjs";
import { beginOf, fit, ramVars, sparing } from "./fit.mjs";
import { tilde } from "./logs.mjs";
import { me, scrub } from "./tune/run.mjs";
import { shapesOf } from "./tune/shapes.mjs";
import { STARTS } from "./models/catalog.mjs";
import { present } from "./models/download.mjs";
import { watch } from "./pc.mjs";
import { goesBy, isOwn, ownWord } from "./settings.mjs";
import { VERSION } from "./version.mjs";
import { drafting, shortOf } from "./web/figures.js";
import { ISSUES } from "./web/issue.js";
import NUMBERS from "./numbers.json" with { type: "json" };

export const CTX = 32768, WRITTEN = TOKENS.written, PIECE = 300, LONG_TOKENS = TOKENS.long;
/** Qwen4-35B-A3B's, the README's (app/bench/tests.mjs). */
export const PROMPT = testOf("").code, TOOL = testOf("").tool;
/** The long read's prompt: the first 16,384 tokens of the README's long one (`p100k.bin`: docs/*.md, then engine/src's
 *  Rust files, each in the order of their names, as main held them at 0.1.12; results/archive/cards-history.md says how it is made). */
export const LONG = testOf("").long;
const refuse = (status, words) => Object.assign(new Error(words), { status });
const UNDER_WAY = ["waiting", "writing", "reading", "long"];
/** How often at most the page is told how far a run is, in ms. */
const EVERY = 100;
/** The load's line where the engine reads long prompts in 16 bits: Faster reading (engine/src/qwen4/room.rs, `rounding`); Muse Glimmer's in 8 where the card has no matrix units. */
const READS16 = /^\s*long prompts are read in (16|8) bits/;
/** The same where it writes replies in 16 bits too: Muse Glimmer's (engine/src/slabs/own.rs). */
const WRITES16 = /^\s*replies are written in 16 bits/m;

/** The reference PC's numbers (app/numbers.json, which the README and docs/ take theirs from too): each file as the app starts it, with the
 *  release whose engine was measured (`version`), the writing the faster of two runs. `writing`, `pass` (tokens a pass), `prompt` (its
 *  tokens read), `vram` (experts in VRAM at that load) or `blocks` (a model's without experts), `tool` (the pieces of 300), `long` (the long read);
 *  `faster`: the prompts with Faster reading, and the writing of a model whose replies go in 16 bits with it. */
export const REFERENCE = {
    pc: NUMBERS.pc,
    words: Object.fromEntries(Object.entries(NUMBERS.files).map(([word, { name, date, ...numbers }]) => [word, numbers])),
};
/** Those of the start `word`, or null; of a measurement with Faster reading (`fast`) its prompts as they were read with it, its reply where it was written so, and the release of
 *  that, `reads`, where they are known. */
export function referenceOf(word, fast = false) {
    if (!REFERENCE.words[word]) return null;
    const { faster, ...ref } = REFERENCE.words[word];
    if (!fast || !faster) return ref;
    const { version, date, ...got } = faster;
    return { ...ref, ...got, reads: version };
}

/** The starts that can be measured, those with a reference first. */
const MEASURED = measured(Object.keys(REFERENCE.words));
/** The families whose files are measured: those that have a test (app/bench/tests.mjs), so all but Flash-Next. */
const TESTED = Object.keys(FAMILIES).filter(name => FAMILIES[name].kind !== "flash");
/** Those of one's own files (`owns`: the settings' `own`) that are of `families` by their last check and whose model file is there. */
export const ownOnes = (owns, families = TESTED) => owns.filter(p => families.includes(p.family) && !!p.model && fs.existsSync(p.model));

/** Those whose files are in the models' folder `models`, as { word, file, reference, layers, experts }, or with its `blocks` in place of these two for a
 *  model without experts; then the files of one's own (`ownOnes`), as { word: "own:ID", file: their name, reference: false, own: true, ... }. One of those
 *  is measured as a start of it runs (app/engine/modes.mjs, `ownPlan`), by the test of its family's model, and its report says that it does not compare with the table's. */
export const measurable = (models, owns = []) => [
    ...MEASURED.filter(s => s.file.shards.every(sh => present(models, s.file, sh))).map(s => [s.word, { word: s.word, file: s.file.id, reference: !!REFERENCE.words[s.word] }]),
    ...ownOnes(owns).map(p => [likeOf(p.family), { word: ownWord(p), file: p.name, reference: false, own: true }]),
].map(([like, f]) => { const { layers, experts, blocks } = testOf(like); return { ...f, ...(blocks ? { blocks } : { layers, experts }) }; });

/** The engine's arguments for a `run` of `prompt` writing `tokens`, from a start's (plan's) arguments for `serve`: the
 *  model and its warm-up, which a model without experts has not, the prompt, then the start's flags without the vision file (a run reads
 *  no picture) and without a served name (a file of one's own: `--name`, which only `serve` takes). */
export function runArgs(args, prompt, tokens, batch = 0) {
    const flags = [], files = args.slice(0, args[1]?.startsWith("--") ? 1 : 2);
    for (let i = files.length; i < args.length; i++) {
        if (args[i] === "--vision" || args[i] === "--name") { i++; continue; }
        flags.push(args[i]);
    }
    return ["run", ...files, prompt, "--tokens", String(tokens), ...flags, ...(batch ? ["--batch", String(batch)] : [])];
}

/** What a run printed: the experts in VRAM at its load, the prompt's tokens and rate, the reply's tokens and rate, and
 *  the tokens a pass where drafts were checked (Qwen4-35B-A3B's by its head; NemoChonk-Nano's by its head or copied from the context, which its line does
 *  not tell apart; Muse Glimmer's by its draft model, or 1 without it), with the passes and the drafts made and kept. Null where a line is missing. */
export function parse(text) {
    const loaded = text.match(/^loaded in [\d.]+ s: (\d+) experts in VRAM/m);
    const prompt = text.match(/^prompt, in batches of up to \d+: (\d+) tokens in [\d.]+ s = ([\d.]+) tok\/s/m);
    const written = text.match(/^written: (\d+) tokens in [\d.]+ s = ([\d.]+) tok\/s/m);
    const pass = text.match(/^\s*(?:with the head: )?(\d+) passes, ([\d.]+) tokens a pass(?:; (\d+) drafts made, (\d+) kept)?/m);
    return { vram: loaded ? +loaded[1] : null, prompt: prompt ? { tokens: +prompt[1], rate: +prompt[2] } : null,
        written: written ? { tokens: +written[1], rate: +written[2] } : null, pass: pass ? +pass[2] : null, drafts: pass?.[3] ? { passes: +pass[1], made: +pass[3], kept: +pass[4] } : null };
}

const num = (n, places = 1) => (n == null ? "–" : n.toLocaleString("en-US", { minimumFractionDigits: places, maximumFractionDigits: places }));
const gb = bytes => Math.round(bytes / 1024 ** 3);
/** The operating system in the report; Windows' build number distinguishes Windows 10 and 11. */
export const platformLine = () => {
    if (process.platform === "win32") {
        const build = +os.release().split(".")[2] || 0;
        return build ? `Windows ${build >= 22000 ? 11 : 10} (build ${build})` : `Windows ${os.release()}`;
    }
    return process.platform === "linux" ? `Linux ${os.release()}` : `${os.platform()} ${os.release()}`;
};
/** This PC in one line of the report: the GPU, its memory and driver, the CPU, RAM and operating system. */
export const pcLine = pc => [pc?.gpu ? `${pc.gpu.name}, ${pc.gpu.integrated ? "integrated, up to " : ""}${gb(pc.gpu.bytes)} GB${pc.gpu.integrated ? " of the RAM" : ""}${pc.gpu.driver ? `, driver ${pc.gpu.driver}` : ""}` : "GPU not read",
    pc?.cpu ? `${pc.cpu.name} (${pc.cpu.threads} threads)` : "CPU not read", pc?.ram ? `${gb(pc.ram)} GB of RAM` : "RAM not read", platformLine()].join("; ");

/** The report of a measurement `got` ({ writing, pass, prompt, vram, tool, long }; `blocks` for `vram` of a model without experts) of the start `word` on this PC `pc`, with
 *  the RAM it locked for experts (`ram`, GB), `extra` (the settings it ran with beyond the app's own), `why` (the lines
 *  of where the time goes, app/bench/where.mjs) and `shapes` (the kernel shapes its load took, app/tune/shapes.mjs: tuned,
 *  checked, built in or the defaults): its title and its text in Markdown, which the tab's Share fills GitHub's form for a new
 *  issue with (app/web/issue.js). `own`: the name of a file of one's own measured (`measurable`), whose numbers stand beside
 *  no reference and which the report says do not compare with the table's; never its path; `like`: the catalog's word that it goes by. `headless`: NemoChonk-Nano's reply was
 *  written without its drafting head: its tokens a pass are then those of drafts copied from the context alone, and the row says so; or Muse Glimmer's without its draft model. `fast`: measured with
 *  Faster reading, which the title and the text say; `bits`: what it rounds to, and `short`: the reply was written in 16 bits too; `unborne`: why the engine ended with it on, where
 *  the measurement went without it for that. `[a path]` stands for any that the engine's words (a tune file that does not read) or a switch's value has. */
export function report({ word, like = word, got, pc, ram = null, extra = [], why = [], shapes = null, own = null, headless = false, fast = false, bits = 16, short: writes = false, unborne = "" }) {
    const start = STARTS.find(s => s.word === word), ref = own ? null : referenceOf(word, fast), file = own ?? start?.file.id ?? word, { experts, nemo, blocks } = testOf(like);
    const short = own ? `${own} (own file)` : file.replace(/^Qwen4-35B-A3B-(UD-)?/, "").replace(/^NemoChonk-Nano-95B-A7B-Preview-/, "NemoChonk-Nano ").replace(/^Muse-Glimmer-1\.5-30B-/, "Muse Glimmer 1.5 ");
    const title = `Benchmark: ${pc?.gpu?.name ?? "a PC"}, ${short}${fast ? ", Faster reading" : ""}, Keyhole ${VERSION}`;
    const drafts = blocks ? `${headless ? "no" : "the"} draft model` : !nemo ? "the drafting head" : headless ? "no drafting head: drafts copied from the context alone" : "the drafting head, and drafts copied from the context";
    const row = (what, mine, theirs, places = 1) => `| ${what} | **${num(mine, places)}** | ${ref ? num(theirs, places) : "–"} |`;
    const text = [
        `Measured with the app's "Measure this PC" (the README's test: the file as the app starts it, a context of ${CTX.toLocaleString("en-US")}).`,
        "",
        "| | This PC | The reference PC |",
        "|---|---:|---:|",
        row(`Writing: the code reply of ${num(WRITTEN, 0)} tokens, tok/s`, got.writing, ref?.writing),
        row(`Tokens a pass (${drafts})`, got.pass, ref?.pass, 2),
        row(`Reading the code prompt, ${num(TOKENS.code, 0)} tokens, tok/s`, got.prompt, ref?.prompt),
        row(`A tool's result, ${num(TOKENS.tool, 0)} tokens in pieces of ${PIECE}, tok/s`, got.tool, ref?.tool),
        row(`A long read, ${num(LONG_TOKENS, 0)} tokens, tok/s`, got.long, ref?.long),
        blocks ? row(`Blocks in VRAM, of ${blocks}`, got.blocks, ref?.blocks, 0) : row(`Experts in VRAM, of ${num(experts, 0)}`, got.vram, ref?.vram, 0),
        "",
        `- Keyhole ${VERSION}, ${file}, exact, ${fast ? `with Faster reading: prompts read in ${bits} bits, ${writes ? "and the code reply written in 16" : "but for the one before the code reply, whose text is then the same on every PC"}` : "without Faster reading"}`,
        ...(unborne ? [`- Faster reading was on, but the engine ended with it: ${unborne}`] : []),
        ...(own ? ["- A file of one's own, not one of the app's catalog: its numbers do not compare with the reference PC's, nor with the table of docs/benchmarks.md"] : []),
        `- This PC: ${pcLine(pc)}${ram ? `; ${ram} GB of RAM locked for experts` : ""}`,
        `- Settings beyond the app's own: ${extra.length ? extra.join(", ") : "none"}`,
        ...(shapes ? [`- Kernel shapes: ${shapes.words}`] : []),
        `- The reference PC: ${REFERENCE.pc}${ref ? `, Keyhole ${ref.version}${ref.reads && ref.reads !== ref.version ? `, its reads ${ref.reads}` : ""}` : ""} (docs/benchmarks.md)${fast && ref && !ref.reads ? ", without Faster reading" : ""}`,
        ...(why.length ? ["", "**Where the time goes**, from the same runs:", "", ...why.map(line => `- ${line}`)] : []),
    ].join("\n");
    return { title, text: scrub(text, me()) };
}

/** The VRAM other programs hold now, in bytes: what every program holds of the GPU, less what this process holds, from one
 *  sample of the engine's `watch` (`engine`: its command; app/pc.mjs: Windows' counters, or the kernel's files on Linux).
 *  Taken before a measurement's first engine starts, so that the engine's own is not in it. Null where it cannot be read
 *  within 3 s. */
export function othersNow(engine) {
    return new Promise(resolve => {
        let stop = null, done = false;
        const end = bytes => { if (done) return; done = true; clearTimeout(timer); stop?.(); resolve(bytes); };
        const timer = setTimeout(() => end(null), 3000);
        stop = watch(process.pid, engine, s => { if (s.card != null) end(Math.max(0, s.card - (s.vram ?? 0))); }, 100);
        if (done) stop();
    });
}

/** The start's memory settings the verdict may name, from its engine arguments (`args`) and its variables (`v`): the RAM
 *  locked for experts, this PC's default for it and whether it was set by hand, and "VRAM for experts, at most". */
const limitsOf = (args, v) => {
    const at = flag => (args.includes(flag) ? +args[args.indexOf(flag) + 1] : null);
    return { ram: at("--ram-gb"), ramDefault: v.ramDefault ?? null, ramSet: !!v.ramSet, vram: at("--vram-gb") };
};

/** Where a run wrote without a drafting head (it said no tokens a pass, `pass`), how its start gets one, for the verdict
 *  ({ change }): from the Models page where its plan found none there (`made.without`), on the Start page for a file of one's
 *  own (`own`); no change to name where a setting or a switch (`env`) leaves the head out. Null where the head drafted.
 *  Muse Glimmer's head is its draft model, which its load names (`load`), and so does the run's `text` the head that the engine found for a file of one's own. Of its `test` (tests.mjs): the runs of the two other models say tokens a pass without one too. */
function headlessOf({ pass, load, text, made, own, env }, { nemo, blocks }) {
    if (blocks ? load?.drafts : nemo ? made.args.includes("--head") || /^MTP: (default|custom), /m.test(text) : pass != null) return null; // NemoChonk-Nano's drafts copied from the context are told as a head's
    const what = blocks ? "draft model" : "drafting head";
    if (own) return { change: own.mtp !== "off" && env.KEYHOLE_HEAD !== "0" ? `None was found that fits it: with the file chosen, the Start page offers the ${what} to download, or takes one of your own.` : null };
    return { change: drafting(made.without) ? `Download the ${what} on the Models page.` : null };
}

/** Measuring: `root` Keyhole's folder (the rig, the prompts), `engine` the engine's command ([the exe], or a stand-in's
 *  [node, script]), `folder()` the models' folder, `owns()` the files of one's own (the settings' `own`), `vars(word)` the
 *  start's variables and flags as the app would start it at a context of 32,768 ({ env, flags, extra, ramDefault,
 *  ramSet }; a file of one's own by its word, "own:ID"), `env(vars)` the process's environment for them,
 *  `pc()` this PC's parts (app/pc.mjs), `running()` whether the engine serves now, `others()` the VRAM other programs
 *  hold now (`othersNow`), `kept` the file the results are kept in (null: none kept), `printed` the one for what failed runs printed; `tell()` and `say(line)` as the
 *  app's, and `far(live)` told how far the run under way is, ten times a second at most, where `tell()` has the page draw
 *  the whole app anew. */
export function bencher({ root = KEYHOLE, engine = [engineExe(root)], folder, owns = () => [], vars, env = v => ({ ...process.env, ...v }), pc = () => null, running = () => false, others = () => othersNow(engine), kept = null, printed = path.join(root, "results", "cache", "measure-last.log"), tell = () => {}, far = () => {}, say = () => {} }) {
    // job: { word, file, own, asked, fast, version, state, since, holder, step, stepSince, live, error, got, drafts, runs, experts, verdict, report, before, changed, abort }.
    // A measurement's figures fill in run by run, in the form in which its result is kept (history.mjs): `got` the headline numbers, `drafts` the
    // passes and the drafts made and kept, `runs` a token's milliseconds and where its experts were picked from in each run (writing, tool, long), or for a model
    // without experts the seconds of its load and a written pass's milliseconds, `experts` how many of each layer VRAM and RAM hold as the reply ends (null: an engine that does not say); then `verdict` ({ limit, line, change })
    // and `report`. `before` is the result kept last for the same start before this one, `changed` what changed since it (`since`). `holder` is the job
    // that holds the rig while this one waits for it. `asked`: Faster reading was asked for, and `fast`: the engine reads so, by its own word at the first
    // load (as asked until then; a card that cannot reads exactly). While a run is under way (state "writing", "reading" or "long"), `step` says what its engine
    // does: "loading" the model until its line "loaded in", then "running" (the prompt read, and the reply written), `stepSince` when that began, and
    // `live` how far it is, as the engine tells it (bench/progress.mjs; null where it does not).
    let job = null, under = Promise.resolve();
    const results = history(kept), profileOf = word => (isOwn(word) ? owns().find(p => ownWord(p) === word) ?? null : null);
    /** The catalog's word that a start of `word` goes by, and its test. */
    const like = word => goesBy(word, profileOf(word)?.family), testFor = word => testOf(like(word));
    const busy = () => !!job && UNDER_WAY.includes(job.state);
    const live = paced(() => { if (busy() && job.live) far(job.live); }, EVERY);
    /** Whether a start of `word` asks for Faster reading now: by the setting, or by the variable in the app's own environment. */
    const asks = word => (vars(word).env.KEYHOLE_READ16 ?? process.env.KEYHOLE_READ16) === "1";
    // `last`: the result kept last for each file that can be measured, of the kind that a measurement now would be (`fast`: Faster reading is asked for);
    // `cards`: what other PCs gave for it.
    const view = () => {
        const files = measurable(folder(), owns()).map(f => ({ ...f, ...(asks(f.word) && { fast: true }) })), parts = pc(), entries = results.all();
        return { files, last: Object.fromEntries(files.map(f => [f.word, newest(entries, f.word, testFor(f.word), e => shows(e, !!f.fast))]).filter(([, e]) => e).map(([w, e]) => [w, { ...e, line: keptLine(e) }])),
            cards: Object.fromEntries(files.map(f => [f.word, cardsOf(f.word, parts, !!f.fast)])),
            job: job && (({ abort, before, failed, ...told }) => ({ ...told, before: before && { at: before.at, got: before.got }, lastTime: lastTime(job) }))(job) };
    };

    /** Begins a measurement of `word`: refused while one is under way, while the engine serves, or where its files are
     *  not here. What follows is told to the page. */
    function start(word) {
        const own = profileOf(word), s = own ? null : MEASURED.find(m => m.word === word);
        if (!s && !own) throw refuse(400, `${word || "that"} is not a file this measures: one of Qwen4-35B-A3B's, in exact mode, of NemoChonk-Nano's or of Muse Glimmer's`);
        if (busy()) throw refuse(409, "this PC is being measured already");
        if (running()) throw refuse(409, "the engine is running: stop it first");
        if (!measurable(folder(), owns()).some(m => m.word === word)) throw refuse(409, own ? `${own.name} is not of a model that this measures, by its last check, or its file is not there` : `${s.file.id} is not downloaded`);
        const abort = new AbortController();
        job = { word, file: own ? own.name : s.file.id, own: !!own, asked: asks(word), fast: asks(word), version: VERSION, state: "waiting", since: Date.now(), holder: "", step: "", stepSince: 0, live: null, error: "", got: {}, drafts: null, runs: {}, experts: null, verdict: null, report: null, before: null, changed: null, abort };
        tell();
        under = run(word, abort, own);
        return under;
    }

    const s = word => STARTS.find(x => x.word === word);
    /** The file of the model of `start` picked for this PC, `parts`, where it is another than the one measured and this PC's memory holds it, or nearly,
     *  by its short name; or null: of a PC that holds none, the one picked reads the drive too. For the models that have picks of their own (app/fit/picks.mjs). */
    const otherFile = ({ file }, parts) => {
        const id = beginOf(file.model, parts), at = id && id !== file.id ? fit(STARTS.find(x => x.file.id === id).file, parts) : null;
        return at?.fits || at?.nearly ? shortOf(file.family, id) : null;
    };
    /** A step of the run under way, told to the page. */
    const step = name => { [job.step, job.stepSince] = [name, Date.now()]; tell(); };
    /** What a run's engine prints, a line at a time: its load's end, with where the blocks of a model without experts lie, and whether it takes Faster reading where
     *  that was asked for. */
    const heard = line => {
        if (job.step === "loading" && /^loaded in [\d.]+ s:/.test(line)) {
            const blocks = blocksIn(loadOf([line]));
            if (blocks != null) job.live = { at: "loaded", blocks };
            step("running");
        }
        const fast = READS16.test(line) || (job.fast && !/^\s*KEYHOLE_READ16=1 is not taken/.test(line));
        if (fast !== job.fast) { job.fast = fast; tell(); }
    };
    /** A run's figures of a token: as its engine told them at the end (`told`), else from the lines it ends with (`said`, bench/lines.mjs, of the `name`d part); of a
     *  model without experts its load's seconds and its passes' milliseconds. */
    const figures = (told, said, name) => { const part = said[name]; return said.load?.blocks ? { load: said.load.seconds, pass: part?.pass ?? null } : ({ ms: told?.ms ?? (part?.ms ? { gpu: part.ms.gpu, cpu: part.ms.cpu, drive: part.ms.ssd } : null), from: told?.from ?? (part?.reads ? { vram: part.reads.vram, ram: part.reads.ram, drive: part.reads.ssd } : null) }); };

    /** A run of the measurement, `state` its word: the engine's `args`, and what it printed, with its figures as they were at the end of its prompt
     *  (`read`) and of its reply (`written`) where it tells them. The few tokens that a run writes behind the prompt it measures (`replies` false) are not told. */
    async function measure(state, args, envs, abort, rig, replies = state === "writing") {
        const ends = {};
        Object.assign(job, { state, since: Date.now(), live: null });
        step("loading");
        const text = await engineRun(args, envs, abort.signal, rig, heard, told => {
            if (/^writ/.test(told.at) && !replies) return;
            job.live = merged(job.live, told);
            if (told.at === "read" || told.at === "written") ends[told.at] = job.live;
            live();
        });
        return { text, ...ends };
    }

    async function run(word, abort, own) {
        let rig = null;
        const test = testFor(word);
        try {
            const v = vars(word), made = plan(own ? { own } : word, v.env, root, v.flags);
            if (made.error) throw new Error(made.error);
            rig = await take(root, { signal: abort.signal, what: "measure this PC", told: who => { job.holder = who; tell(); } });
            if (!rig) throw new Error("stopped");
            job.holder = "";
            // Other programs' VRAM, read once before the first engine starts (a fraction of a second): not in the runs.
            const otherVram = await Promise.resolve(others()).catch(() => null);
            if (abort.signal.aborted) throw new Error("stopped");
            say(`bench: ${job.file}, the code reply of ${WRITTEN} tokens, then a tool's result in pieces of ${PIECE}, then a long read of ${LONG_TOKENS} tokens${otherVram != null ? `; other programs hold ${(otherVram / 1e9).toFixed(1)} GB of VRAM` : ""}`);
            let runEnv = env({ ...v.env, ...made.env });
            // With Faster reading the code prompt's speed has a run of its own, and the reply is written behind the prompt read exactly. What is written is computed
            // exactly either way, but behind a prompt read in 16 bits it is another text, and one that repeats itself has nearly every draft kept: 328 to 496 tok/s on
            // the reference PC for 325 (results/benchmarks.md, "With Faster reading"). Muse Glimmer's reply, and the prompt before it, are computed in 16 bits with it on, where
            // the card does that: so they are here (KEYHOLE_WRITE16, which the other models do not know).
            const code = path.join(root, test.code), quick = job.asked ? await measure("writing", runArgs(made.args, code, 2), runEnv, abort, rig, false).catch(e => { if (abort.signal.aborted) throw e; return e; }) : null;
            // A card or a driver that does not bear it (engine/faster.mjs): all of the measurement goes without it, and the report says so.
            const unborne = quick instanceof Error ? quick.message : "";
            if (unborne) [runEnv, job.fast] = [{ ...runEnv, KEYHOLE_READ16: "0" }, false];
            const first = await measure("writing", [...runArgs(made.args, code, WRITTEN), ...test.draw], quick ? { ...runEnv, KEYHOLE_READ16: "0", ...(!unborne && { KEYHOLE_WRITE16: "1" }) } : runEnv, abort, rig), a = parse(first.text), write = detail(first.text);
            const prompt = quick && !unborne ? parse(quick.text).prompt : a.prompt;
            if (!a.written || !prompt) throw new Error("the engine's run did not say how fast it wrote");
            Object.assign(job, { got: { writing: a.written.rate, pass: a.pass, prompt: prompt.rate, ...(test.blocks ? { blocks: blocksIn(write.load) } : { vram: a.vram }) }, drafts: a.drafts, runs: { writing: figures(first.written, write, "written") },
                experts: first.written?.vram?.length ? { each: first.written.each, vram: first.written.vram, ram: first.written.ram } : null });
            const second = await measure("reading", runArgs(made.args, path.join(root, test.tool), 32, PIECE), runEnv, abort, rig), b = parse(second.text), read = detail(second.text);
            if (!b.prompt) throw new Error("the engine's run did not say how fast it read");
            Object.assign(job, { got: { ...job.got, tool: b.prompt.rate }, runs: { ...job.runs, tool: figures(second.read, read, "prompt") } });
            const third = await measure("long", runArgs(made.args, path.join(root, test.long), 2), runEnv, abort, rig), c = parse(third.text);
            if (!c.prompt) throw new Error("the engine's run did not say how fast it read the long prompt");
            const got = { ...job.got, long: c.prompt.rate }, runs = { ...job.runs, long: figures(third.read, detail(third.text), "prompt") };
            const limits = limitsOf(made.args, v), parts = pc(), card = parts?.gpu?.bytes ?? null;
            // An integrated GPU's bytes are the driver's budget of the PC's RAM (app/pc.mjs), other programs' part out of it
            // already: the rules on a card's own memory are not for it.
            const shared = parts?.gpu?.integrated === true;
            const headless = headlessOf({ pass: a.pass, load: write.load, text: first.text, made, own, env: v.env }, test), bits = +(quick?.text?.split("\n").map(line => READS16.exec(line)?.[1]).find(Boolean) ?? 0), fast = bits > 0; // Faster reading, by the engine's own word
            const ref = referenceOf(word, fast), theirs = shared ? null : otherVram, beside = theirs != null && parts?.gpu ? { ...parts, gpu: { ...parts.gpu, others: theirs } } : parts;
            const told = test.blocks ? verdictWhole({ got, ref, load: write.load, others: theirs, headless, instead: own ? null : otherFile(s(word), sparing(beside, v.env.KEYHOLE_SPARE_GB)) })
                : verdict({ got, ref, write, card: shared ? null : card, others: theirs, headless, limits, experts: test.experts, instead: test.nemo && !own ? otherFile(s(word), parts) : null });
            const why = test.blocks ? whereWhole({ write, drafts: job.drafts, others: otherVram, card, verdict: told.line }) : where({ write, read, others: otherVram, card, env: { ...v.env, ...made.env }, verdict: told.line, nemo: test.nemo });
            const shown = report({ word, like: like(word), got, pc: parts, ram: write.load?.lockedGb ?? limits.ram, extra: v.extra ?? [], why, shapes: test.blocks ? null : shapesOf(first.text, runEnv), own: own?.name ?? null, headless: !!headless, fast, ...(fast && { bits, short: WRITES16.test(first.text) }), unborne });
            const entry = { at: new Date().toISOString(), version: VERSION, word, file: job.file, gpu: parts?.gpu?.name ?? null, driver: parts?.gpu?.driver || null, ctx: CTX, ...(editionOf(test, fast) && { edition: editionOf(test, fast) }), ...(fast && { fast }), ...(!fast && job.asked && { asked: true }),
                got, drafts: job.drafts, runs, experts: job.experts, limit: told.limit, verdict: told, report: shown };
            const before = results.last(word, test, fast);
            try { results.add(entry); } catch (e) { say(`bench: the result was not kept (${e.code ?? e.message})`); }
            Object.assign(job, { state: "done", since: Date.now(), step: "", live: null, fast, got, runs, verdict: told, before, changed: since(entry, before), report: shown });
            say(`bench: ${job.file} wrote ${got.writing} tok/s (${got.pass ?? "?"} tokens a pass), read the prompt at ${got.prompt}, the pieces at ${got.tool}, the long prompt at ${got.long}; ${test.blocks ? `${got.blocks} of ${test.blocks} blocks` : `${got.vram} experts`} in VRAM. ${told.line}`);
        } catch (e) {
            Object.assign(job, { state: abort.signal.aborted ? "stopped" : "error", since: Date.now(), step: "", live: null, error: abort.signal.aborted ? "" : e.message });
            say(`bench: ${abort.signal.aborted ? "stopped" : `failed: ${e.message}`}`);
        } finally {
            rig?.release();
            tell();
        }
    }

    /** What the failed runs of a measurement printed, in a file to attach to a report: this PC, and of each run its arguments, its lines and its status. Its variables are not
     *  in it: the key for other devices may be one of them. */
    function keepFailed(args, envs, all, code) {
        job.failed = [...(job.failed ?? [`Keyhole ${VERSION}, ${pcLine(pc())}`]), `${args.join(" ")}${envs.KEYHOLE_READ16 === "1" ? " (Faster reading)" : ""}\n${all}the engine ended with ${status(code)}`];
        try { fs.writeFileSync(printed, `${tilde(job.failed.join("\n\n"))}\n`); job.log = path.relative(root, printed); } catch (e) { say(`bench: what the failed run printed was not kept (${e.code ?? e.message})`); }
    }

    /** One run of the engine; resolves with what it printed, rejects with why it ended (engine/ended.mjs). `heard(line)` has
     *  each line of its output and its errors as it comes, `far(told)` what it tells of its progress, which is not part of
     *  what it printed. As the app's engine is (engine/serve.mjs), a stop asks it first
     *  through its stop file, so that it leaves the GPU nothing to wait on, and ends it 3 s later if it is still there;
     *  its watcher does the same if this process is gone, and frees the rig held for it (`rig`). */
    function engineRun(args, envs, signal, rig, heard, far) {
        return new Promise((resolve, reject) => {
            const file = stopFile(path.join(root, "results", "cache"), "bench");
            const child = spawn(engine[0], [...engine.slice(1), ...args], { cwd: root, env: { ...envs, KEYHOLE_PROGRESS: "1", KEYHOLE_STOP: file }, windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
            const ended = new Promise(done => child.on("close", done).on("error", done));
            ended.then(() => fs.rmSync(file, { force: true }));
            watched(child, file, rig);
            let out = "", err = "", all = ""; // `all`: both streams, as their lines came
            const stop = () => ask(child, file, ended);
            signal.addEventListener("abort", stop, { once: true });
            // Each stream's lines as they come: a piece may end in the middle of one, which waits for its end (`null`: the stream's).
            const lines = each => { let part = ""; return chunk => { const all = (part + (chunk ?? "")).split(/\r?\n/); part = chunk === null ? "" : all.pop(); all.forEach(each); }; };
            const said = line => { all = `${all}${line}\n`.slice(-(1 << 20)); heard(line); };
            const outLine = lines(line => { const told = toldOf(line); if (told) return far(told); out += `${line}\n`; said(line); }), errLine = lines(said);
            child.stdout.setEncoding("utf8").on("data", outLine).on("end", () => outLine(null));
            // Its errors' stream whole up to 1 MB: the load's lines on it (the matrix units) come first.
            child.stderr.setEncoding("utf8").on("data", chunk => { err = (err + chunk).slice(-(1 << 20)); errLine(chunk); }).on("end", () => errLine(null));
            child.on("error", e => { signal.removeEventListener("abort", stop); reject(new Error(`the engine could not be started (${e.code ?? e.message})`)); });
            child.on("close", (ends, sign) => {
                signal.removeEventListener("abort", stop);
                const code = ends ?? sign; // the signal that ended it, where there is no status
                if (signal.aborted) return reject(new Error("stopped")); // an engine stopped as asked ends with status 0
                if (code === 0) return resolve(out + "\n" + err);
                keepFailed(args, envs, all, code);
                reject(new Error(whyEnded(all, code)));
            });
        });
    }

    /** Stops a measurement under way (its engine ended, the rig freed); resolves once that is done. */
    const stop = () => { job?.abort?.abort(); return under; };
    return { view, start, stop, busy };
}

const day = at => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
/** A result kept (history.mjs), in a sentence. */
export const keptLine = e => `Last measured ${day(e.at)}: writing ${e.got.writing.toFixed(1)} tok/s (Keyhole ${e.version}${e.fast ? ", Faster reading" : ""}${e.driver ? `, driver ${e.driver}` : ""}).`;

/** The last result kept for the same file before this measurement and what changed since, in a sentence (the terminal's, and the
 *  tab's behind its share of faster or slower); "" where none was kept. */
export function lastTime(job) {
    const b = job?.before, c = job?.changed;
    if (!b) return "";
    const moved = c?.writing == null ? "" : Math.abs(c.writing) < 0.01 ? " About the same now." : ` Now ${Math.abs(100 * c.writing).toFixed(1)}% ${c.writing > 0 ? "faster" : "slower"}.`;
    const news = [c?.version && `Keyhole ${c.version.from} then, ${c.version.to} now`, c?.driver && `the GPU's driver ${c.driver.from} then, ${c.driver.to} now`].filter(Boolean);
    return `Last time, ${day(b.at)}: writing ${b.got.writing.toFixed(1)} tok/s (Keyhole ${b.version}${b.driver ? `, driver ${b.driver}` : ""}).${moved}${news.length ? ` Since: ${news.join("; ")}.` : ""}`;
}

if (process.argv[1] && fold(fs.realpathSync(process.argv[1])) === fold(fileURLToPath(import.meta.url))) {
    const args = process.argv.slice(2), at = args.indexOf("--models"), models = at >= 0 ? path.resolve(args[at + 1]) : path.join(KEYHOLE, "models");
    const word = args.find((a, i) => !a.startsWith("--") && args[i - 1] !== "--models") ?? "qwen4-35b-iq4xs";
    const { parts } = await import("./pc.mjs"), found = await parts().catch(() => null);
    const file = STARTS.find(s => s.word === word)?.file, ram = fit(file, found, CTX).ram, sized = ramVars(file, found, CTX);
    const b = bencher({ folder: () => models, pc: () => found, say: line => console.error(line), kept: path.join(DATA, "benchmarks.json"),
        vars: () => ({ env: { KEYHOLE_MODELS: models, KEYHOLE_CTX: String(CTX), ...sized }, flags: [], extra: [], ramDefault: ram, ramSet: false }) });
    try {
        await b.start(word);
    } catch (e) {
        console.error(e.message);
        process.exit(1);
    }
    const job = b.view().job;
    if (job.state !== "done") { console.error(`${job.error || job.state}${job.log ? `\nWhat the engine printed is in ${job.log}` : ""}`); process.exit(1); }
    console.log(`# ${job.report.title}\n\n${job.report.text}\n\n${lastTime(job) ? `${lastTime(job)}\n\n` : ""}To share it: ${ISSUES}?template=benchmark.md (or open the link the app's Share button opens)`);
}
