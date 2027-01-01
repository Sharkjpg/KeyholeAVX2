// The reference PC's numbers for a release: its engine's runs of two files, Qwen4-35B-A3B's UD-IQ4_XS and NemoChonk-Nano's
// GSQ-RCO-IQ3_XXS, each as the app starts it, in the one test of "Measure this PC" (app/bench/tests.mjs): 3,000 tokens of code
// written, a tool's result and a long prompt read, without Faster reading; and the code prompt, the tool's result and the long prompt with it, as the app reads
// them unless it is switched off (`faster`), of Muse Glimmer the code reply too, which is then written in 16 bits. They go into app/numbers.json, from there into the README and the documents
// (docs/numbers.mjs), and as rows of "Each release on its day" into results/vs-llamacpp.md. Some five minutes, three more with
// the release before, with nothing else running on the PC:
//
//   node app/release/measure.mjs [--before FOLDER] [--files WORD,WORD] [--reads]
//
// --reads: what Faster reading changes alone, some 80 seconds a file; the other numbers stay as they are, and no row is added.
// The engine is the release's own, built as pack.mjs says. FOLDER is the release before it, unpacked: its engine and its app's
// starts run the same test in the same sitting, the writing in the order before, now, now, before, since a number of another day
// does not compare; the table of both, for the release's notes, is printed at the end. --files: other files than those two, by the
// words of their starts (app/models/catalog.mjs). The runs' logs are kept in results/cache/release, by the release and its engine's
// contents: a run that has its log is not run again, so that a measurement that was stopped goes on.
import { spawn, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { CTX, PIECE, parse } from "../bench.mjs";
import { detail } from "../bench/lines.mjs";
import { TOKENS, testOf } from "../bench/tests.mjs";
import { blocksIn } from "../bench/whole.mjs";
import { KEYHOLE } from "../common.mjs";
import { take } from "../engine/rig.mjs";
import { STARTS } from "../models/catalog.mjs";
import { VERSION } from "../version.mjs";

const args = process.argv.slice(2), option = name => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
const reads = args.includes("--reads"), before = !reads && option("--before") && path.resolve(option("--before")), words = (option("--files") ?? "qwen4-35b-iq4xs,nemochonk-gsq-iq3xxs").split(",");
// The models and results/cache are the main checkout's: a worktree has none of its own.
const shared = spawnSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd: KEYHOLE, encoding: "utf8", windowsHide: true }).stdout?.trim() ?? "";
const MAIN = path.basename(shared) === ".git" ? path.dirname(shared) : KEYHOLE;
const stop = why => { console.error(why); process.exit(1); };
const NUMBERS = path.join(KEYHOLE, "app", "numbers.json"), RECORD = path.join(KEYHOLE, "results", "vs-llamacpp.md");
const sha = file => crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");

/** A file's short name (UD-IQ4_XS), and its model's before it. */
const nameOf = word => (STARTS.find(s => s.word === word) ?? stop(`${word} is not a start of the app's`)).file.id.replace(/^Qwen4-35B-A3B-|^.*-Preview-|^Muse-Glimmer-1\.5-30B-/, "");
const long = word => `${testOf(word).nemo ? "NemoChonk-Nano" : testOf(word).blocks ? "Muse Glimmer 1.5" : "Qwen4-35B-A3B"}, ${nameOf(word)}`;
words.forEach(nameOf);
/** Each part of the test: its text, the tokens written behind it, its pieces' length (0: the engine's own) and how they are drawn. */
const partOf = (word, kind) => { const t = testOf(word); return { writing: [t.code, TOKENS.written, 0, t.draw], code: [t.code, 2, 0, []], tool: [t.tool, 32, PIECE, []], long: [t.long, 2, 0, []] }[kind.replace("faster-", "")]; };
/** The two sides: a folder of Keyhole's, its engine, and what that release says of its start and its runs. */
async function side(root, engine) {
    if (!fs.existsSync(engine)) stop(`${engine} is not there`);
    const has = file => import(pathToFileURL(path.join(root, "app", ...file.split("/"))));
    return { root, engine, sha: sha(engine), version: (await has("version.mjs")).VERSION, plan: (await has("engine/modes.mjs")).plan, runArgs: (await has("bench.mjs")).runArgs };
}
/** Whether Faster reading writes a model's replies faster too: then the code reply written so is a part of its own, "faster-writing", behind the prompt read as without it (app/bench.mjs). */
const shorter = word => !!testOf(word).blocks;
const sides = { now: await side(KEYHOLE, path.join(KEYHOLE, "results", "cache", "release", "target", "release", "keyhole-engine.exe")), ...(before && { before: await side(before, path.join(before, "bin", "keyhole-engine.exe")) }) };
const legs = words.flatMap(word => [
    ...(reads ? [] : before ? ["before", "now", "now", "before"] : ["now", "now"]).map(s => [s, word, "writing"]),
    ...(reads ? [] : ["tool", "long"]).flatMap(kind => (before ? ["now", "before"] : ["now"]).map(s => [s, word, kind])),
    ...(!shorter(word) ? [] : before ? ["before", "now", "now", "before"] : ["now", "now"]).map(s => [s, word, "faster-writing"]),
    ...["faster-code", "faster-tool", "faster-long"].map(kind => ["now", word, kind]),
]);

const rig = await take(MAIN, { what: "measure a release", told: who => console.log(`waiting for: ${who}`) }), since = Date.now(), got = { now: {}, before: {} };
process.on("exit", () => rig.release());
for (const [s, word, kind] of legs) {
    const { root, engine, version, plan, runArgs, sha: id } = sides[s];
    const runs = ((got[s][word] ??= {})[kind] ??= []), dir = path.join(MAIN, "results", "cache", "release", `${version}-runs-${id.slice(0, 8)}`), log = path.join(dir, `${word}-${kind}-${runs.length + 1}.txt`);
    let text = fs.existsSync(log) ? fs.readFileSync(log, "utf8") : "";
    if (!text.endsWith("\nended with 0\n")) {
        const [prompt, tokens, piece, draw] = partOf(word, kind);
        // The RAM for experts as every release's numbers were taken: 16 GB, 17 for Qwen4-35B-A3B's largest file, 21 for NemoChonk-Nano's.
        const env = { KEYHOLE_MODELS: path.join(MAIN, "models"), KEYHOLE_CTX: String(CTX), KEYHOLE_RAM_GB: testOf(word).nemo ? "21" : word.endsWith("q6kxl") ? "17" : "16", ...(kind === "faster-writing" ? { KEYHOLE_READ16: "0", KEYHOLE_WRITE16: "1" } : kind.startsWith("faster-") && { KEYHOLE_READ16: "1" }) }, made = plan(word, env, root, []);
        if (made.error) stop(made.error);
        const clean = Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith("KEYHOLE_")));
        fs.mkdirSync(dir, { recursive: true });
        const out = fs.openSync(log, "w"), child = spawn(engine, [...runArgs(made.args, path.resolve(KEYHOLE, prompt), tokens, piece), ...draw], { cwd: KEYHOLE, env: { ...clean, ...env, ...made.env }, stdio: ["ignore", out, out], windowsHide: true });
        const code = await new Promise(resolve => child.on("close", resolve).on("error", e => resolve(e.code)));
        fs.writeSync(out, `\nended with ${code}\n`);
        fs.closeSync(out);
        text = fs.readFileSync(log, "utf8");
        if (code !== 0) stop(`${long(word)}, ${kind}: the engine ended with ${code}; ${log}`);
    }
    // What VRAM held of the model: so many of its experts, or of a model without experts so many of its blocks.
    const { blocks } = testOf(word), r = parse(text), wrote = kind.endsWith("writing"), rate = wrote ? r.written?.rate : r.prompt?.rate, held = blocks ? { blocks: blocksIn(detail(text).load) } : { vram: r.vram };
    if (!rate || !Object.values(held)[0]) stop(`${log} does not say how fast it went`);
    const quick = kind.startsWith("faster-");
    if ((quick && !wrote) !== /^\s*long prompts are read in 16 bits/m.test(text)) stop(`${log} was ${quick ? "not " : ""}read with Faster reading`);
    if (wrote && s === "now" && quick !== /^\s*replies are written in 16 bits/m.test(text)) stop(`${log} was ${quick ? "not " : ""}written in 16 bits`);
    runs.push({ rate, held, pass: r.pass, prompt: r.prompt?.rate });
    console.log(`${version} ${long(word)}, ${kind}: ${rate} tok/s, ${blocks ? `${held.blocks} of ${blocks} blocks` : `${held.vram} experts`} in VRAM${wrote ? `, ${r.pass} tokens a pass` : ""} (${Math.round((Date.now() - since) / 1000)} s)`);
}

const two = x => x.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }), whole = x => Math.round(x).toLocaleString("en-US");
const mean = runs => runs.reduce((all, r) => all + r.rate, 0) / runs.length;
if (before) {
    // A difference smaller than that of two runs of one engine is no difference, nor is one under 1.5%, or 3% of single runs: two sittings of one engine give that.
    const more = (x, y) => { const d = 100 * (mean(y) / mean(x) - 1), noise = x.length < 2 ? 3 : Math.max(1.5, ...[x, y].map(v => 100 * Math.abs(v[0].rate / v[1].rate - 1))); return Math.abs(d) <= noise ? "the same" : `${d > 0 ? "+" : "−"}${Math.abs(d).toFixed(1)}%`; };
    const PARTS = [[`${TOKENS.written.toLocaleString("en-US")} tokens of code written`, "writing"], ["a tool's result read", "tool"], [`${TOKENS.long.toLocaleString("en-US")} tokens read`, "long"]];
    console.log(["", "On the reference PC, both in one sitting:", "", `| | ${sides.before.version} | ${VERSION} | |`, "|---|---:|---:|---:|",
        ...words.flatMap(word => PARTS.map(([what, kind]) => [`${long(word)}: ${what}`, ...[got.before, got.now].map(side => side[word][`${kind === "writing" ? "faster-" : ""}${kind}`] ?? side[word][kind])]))
            .map(([what, a, b]) => `| ${what} | ${whole(mean(a))} tok/s | **${whole(mean(b))} tok/s** | ${more(a, b)} |`), ""].join("\n"));
}

const day = new Date(), date = [day.getFullYear(), day.getMonth() + 1, day.getDate()].map(n => String(n).padStart(2, "0")).join("-");
const best = runs => runs.reduce((a, b) => (b.rate > a.rate ? b : a));
/** One line a file, as app/numbers.json is written by hand: in the place of the file's own, or behind the last. */
let text = fs.readFileSync(NUMBERS, "utf8");
const inLine = row => `{ ${Object.entries(row).map(([k, v]) => `"${k}": ${v !== null && typeof v === "object" ? inLine(v) : JSON.stringify(v)}`).join(", ")} }`;
for (const word of words) {
    const g = got.now[word], w = reads ? null : best(g.writing), quick = g["faster-writing"] && best(g["faster-writing"]), { faster: was, ...kept } = JSON.parse(text).files[word] ?? {};
    if (reads && !kept.name) stop(`${word} has no numbers without Faster reading yet: measure it whole`);
    const row = { ...(reads ? kept : { name: nameOf(word), version: VERSION, date, writing: w.rate, pass: w.pass, prompt: w.prompt, ...w.held, tool: best(g.tool).rate, long: best(g.long).rate }),
        faster: { version: VERSION, date, ...(quick && { writing: quick.rate, pass: quick.pass }), prompt: g["faster-code"][0].rate, tool: g["faster-tool"][0].rate, long: g["faster-long"][0].rate } };
    const line = `"${word}": ${inLine(row)}`, own = new RegExp(`(?<=\\n        )"${word}": \\{ "name".*\\}(?=,?\\n)`);
    text = own.test(text) ? text.replace(own, () => line) : text.replace(/ \}(\n    \},\n    "llamacpp")/, (all, rest) => ` },\n        ${line}${rest}`);
}
JSON.parse(text);
fs.writeFileSync(NUMBERS, text);
if (reads) process.exit(spawnSync(process.execPath, ["docs/numbers.mjs"], { cwd: KEYHOLE, stdio: "inherit" }).status);

const rates = runs => runs.map(r => two(r.rate)).join(", ");
const rows = words.flatMap(word => (before ? ["now", "before"] : ["now"]).map(s => {
    const g = got[s][word], w = best(g.writing);
    return `| ${sides[s].version}${s === "before" ? `, beside ${VERSION}` : ""} | ${date} | ${testOf(word).blocks ? "Muse Glimmer's " : ""}${nameOf(word)} | ${rates(g.writing)} | ${two(w.pass)} | ${w.held.vram ? whole(w.held.vram) : "–"} | ${two(w.prompt)} | – | ${rates(g.tool)} | ${rates(g.long)} | – |`;
}));
const record = fs.readFileSync(RECORD, "utf8"), head = /(### Each release on its day\n[\s\S]*?\n\|---[^\n]*\n)/;
if (!head.test(record)) stop(`${RECORD} has no table "Each release on its day": the numbers are in app/numbers.json, the rows are\n${rows.join("\n")}`);
fs.writeFileSync(RECORD, record.replace(head, (all, table) => `${table}${rows.join("\n")}\n`));
process.exitCode = spawnSync(process.execPath, ["docs/numbers.mjs"], { cwd: KEYHOLE, stdio: "inherit" }).status;
