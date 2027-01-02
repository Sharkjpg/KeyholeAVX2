// The check of the model files of one's own: `node app/tests/own.mjs`. No model and no GPU: their settings' rules (and a file of
// before them read as it was), the engine's flags a start of one gets (app/engine/modes.mjs) beside the catalog's words'
// unchanged, the shed of the server's flags, the engine's check of its files (`keyhole-engine inspect`, which reads the
// files' headers alone: the scripted engine's, and this checkout's engine on the real files where they are on this PC),
// the host's calls that add, change and take one off the list, a start of one of each family and a start its check refuses (with the
// scripted engine, app/tests/fake.mjs, in a scratch copy as app/tests/app.mjs has it), the log's lines of its files, and
// chat.sh's word `own` beside the app's.
import assert from "node:assert";
import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { PICKS, shellEnv } from "../app.mjs";
import { KEYHOLE } from "../common.mjs";
import { advice } from "../engine/advice.mjs";
import { inspect } from "../engine/inspect.mjs";
import { nameOf, plan, served } from "../engine/modes.mjs";
import { fitHere } from "../fit.mjs";
import { entry, keeper } from "../models/own.mjs";
import { MODELS } from "../models/catalog.mjs";
import { start } from "../host/start.mjs";
import { reader } from "../host/status.mjs";
import { gitBash } from "../tools/run.mjs";
import { removed, scratch, sparse } from "./scratch.mjs";
import { OWN_MOST, contexts, goesBy, isOwn, launch, ownWord, startWord, store } from "../settings.mjs";
import { apply, call, empty, listen } from "../web/state.js";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const { home, repo, work, port: free, log, starts, alive, engine } = await scratch("keyhole-own-");
process.chdir(work);
const slash = p => p.replaceAll("\\", "/");
// The files of the models of one's own here: small stand-ins the scripted engine reads (fake.mjs, `inspect`).
const files = path.join(home, "own files");
fs.mkdirSync(files);
const put = (name, text) => { const f = path.join(files, name); fs.writeFileSync(f, text); return fs.realpathSync.native(f); };
const fable = put("Fable-Q4_K_M.gguf", "no-table"), table = put("Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", "table"), whole = put("Whole-00001-of-00002.gguf", "whole");
const head = put("mtp-Mine-Q4_0.gguf", "head"), eyes = put("mmproj-F16.gguf", "eyes"), flashy = put("Flash-Tune.gguf", "flash"), muse = put("Muse-Tune.gguf", "muse"), other = put("Other.gguf", "llama"), junk = put("notes.gguf", "not gguf");

try {
    // 1. The settings. A file of before (v 1 and v 2, no models of one's own) reads as it did, with none; a model of one's
    // own is kept by its id, name and files, each file by its whole path and there; one whose file is gone when the
    // settings are read again stays kept (a drive not plugged in), and a change to another is not refused for it.
    const dir = path.join(home, "settings-check");
    fs.mkdirSync(dir);
    const old = path.join(dir, "old.json");
    fs.writeFileSync(old, JSON.stringify({ v: 2, mode: "qwen4-35b-q4", effort: "high", context: 65536, recent: [] }));
    const was = store(old).get();
    assert.deepStrictEqual([was.mode, was.effort, was.context, was.own, was.ownId], ["qwen4-35b-q4", "high", 65536, [], ""]);
    fs.writeFileSync(old, JSON.stringify({ v: 1, mode: "qwen", ramGb: 24 }));
    assert.deepStrictEqual([store(old).get().mode, store(old).get().ramGb, store(old).get().own], ["qwen", null, []]);
    const s = store(path.join(dir, "settings.json")), mine = { id: "fable", name: "Fable-5", model: fable, ple: table, mtp: "custom", mtpFile: head, vision: eyes };
    s.set({ own: [mine], ownId: "fable" });
    assert.deepStrictEqual(s.get().own, [{ ...mine, family: "" }]);
    const refused = [{ own: [{ ...mine, id: "Fable" }] }, { own: [{ ...mine, id: "a b" }] }, { own: [{ ...mine, name: "two words" }] }, { own: [{ ...mine, name: "a;rm -rf" }] },
        { own: [{ ...mine, model: "relative.gguf" }] }, { own: [{ ...mine, model: path.join(files, "gone.gguf") }] }, { own: [{ ...mine, ple: files }] }, { own: [{ ...mine, mtpFile: "" }] },
        { own: [{ ...mine, mtp: "sometimes" }] }, { own: [{ ...mine, family: "Llama" }] }, { own: [mine, { ...mine, id: "other" }] }, { own: [mine, { ...mine, name: "other" }] },
        { own: Array.from({ length: OWN_MOST + 1 }, (_, i) => ({ ...mine, id: `m${i}`, name: `m${i}` })) }, { own: {} }, { ownId: "Not an id" }, { ownId: "x\n" }];
    for (const set of refused) assert.throws(() => s.set(set), e => e.status === 400, JSON.stringify(set));
    assert.deepStrictEqual(s.get().own, [{ ...mine, family: "" }]); // nothing changed by a refusal
    assert.deepStrictEqual(s.set({ own: [{ ...mine, mtp: "off", mtpFile: head }] }).own[0].mtpFile, ""); // a head's file only with a head of one's own
    const gone = put("Gone.gguf", "x");
    s.set({ own: [mine, { ...mine, id: "gone", name: "Gone", model: gone, ple: "", mtp: "default", mtpFile: "", vision: "" }] });
    fs.rmSync(gone);
    if (process.platform !== "win32") assert.strictEqual(fs.statSync(s.file).mode & 0o777, 0o600); // it holds the network switch's key
    const again = store(s.file);
    assert.deepStrictEqual(again.get().own.map(p => p.id), ["fable", "gone"]);
    again.set({ own: [...again.get().own, { ...mine, id: "third", name: "Third" }] });
    assert.deepStrictEqual(again.get().own.map(p => p.id), ["fable", "gone", "third"]);
    assert.throws(() => again.set({ own: [{ ...again.get().own[1], name: "Gone2" }] }), e => e.status === 400); // a changed one is checked whole
    // A start of one has a word of its own, and goes by the catalog's start that its family names: it takes the settings that this one does (RAM, pictures,
    // the head's switch, drafts, faster reading), but no LoRA adapter, which is made for the released model; its contexts are its family's.
    assert.deepStrictEqual([ownWord(mine), isOwn("own:fable"), isOwn("qwen"), startWord({ mode: "own", ownId: "fable" }), startWord({ mode: "qwen", ownId: "fable" })], ["own:fable", true, false, "own:fable", "qwen"]);
    assert.deepStrictEqual(["Qwen4-35B-A3B", "Qwen3.8-Flash-Next", "Muse-Glimmer-1.5-30B", "NemoChonk-Nano-95B-A7B", ""].map(family => goesBy("own:fable", family)), ["qwen4-35b-iq4xs", "qwen-exact", "muse-glimmer-gsq-iq3xxs", "nemochonk-gsq-iq3xxs", "qwen4-35b-iq4xs"]);
    const some = { ramGb: 20, vision: false, head: false, draft: 5, lora: "F.gguf", lora35: "Q.gguf", shed: 49152, faster: true }, given = launch(some, "own:fable", null, "Qwen4-35B-A3B"), its = launch(some, "own:fable", null, "Muse-Glimmer-1.5-30B");
    assert.deepStrictEqual([given.env, given.flags], [{ KEYHOLE_SHED: "49152", KEYHOLE_RAM_GB: "20", KEYHOLE_HEAD: "0", KEYHOLE_VISION: "0", KEYHOLE_READ16: "1" }, ["--draft", "5"]]);
    assert.deepStrictEqual([its.env, its.flags], [{ KEYHOLE_HEAD: "0", KEYHOLE_VISION: "0", KEYHOLE_READ16: "1" }, []]); // neither RAM for experts, nor a shed, nor the head's drafts a pass
    assert.deepStrictEqual(["", "Qwen4-35B-A3B", "Qwen3.8-Flash-Next", "Muse-Glimmer-1.5-30B"].map(family => contexts("own:fable", family).at(-1)), [262144, 262144, 131072, 1048576]);

    // 2. The engine's flags for a model of one's own: the model, its family's warm-up, the context and RAM, the n-gram
    // table, the head as chosen, pictures, its name, then the settings' flags; Qwen4-35B-A3B's switches as its 4-bit
    // words have them.
    const own = { ...mine, family: "Qwen4-35B-A3B" }, fixture4 = "engine/fixtures/qwen4-35b-warm-wiki-1200.bin", root = path.join(home, "root");
    fs.mkdirSync(root);
    const p = plan({ own }, { KEYHOLE_CTX: "65536" }, root, ["--draft", "5"]);
    assert.deepStrictEqual(p.args, [fable, fixture4, "--ctx", "65536", "--ram-gb", "16", "--ple", table, "--mtp", head, "--vision", eyes, "--name", "Fable-5", "--draft", "5"]);
    const all = path.join(root, "models"); // where the engine looks too for a head or a vision file that none names
    assert.deepStrictEqual([p.env, p.used, p.without, p.family], [{ KEYHOLE_MODELS: all, KEYHOLE_SPARE_GB: "0.6", KEYHOLE_SAMPLING: "model", KEYHOLE_REJECT: "1", KEYHOLE_BAR: "0", KEYHOLE_HEAD_LIST: "65536", KEYHOLE_TABLE: "1", KEYHOLE_HALVES: "0", KEYHOLE_WARM: "card", KEYHOLE_PARK: "2" },
        ["mtp", "vision"], [], "Qwen4-35B-A3B"]);
    const args = (o, env = {}) => plan({ own: { ...own, ...o } }, env, root).args.slice(6);
    assert.deepStrictEqual([args({ mtp: "default" }), args({ mtp: "off" }), args({ ple: "", vision: "" }), args({ ple: "", vision: "off" }), args({}, { KEYHOLE_VISION: "0" }), args({}, { KEYHOLE_HEAD: "0" })], [
        ["--ple", table, "--mtp", "default", "--vision", eyes, "--name", "Fable-5"], ["--ple", table, "--no-mtp", "--vision", eyes, "--name", "Fable-5"], ["--mtp", head, "--vision", "default", "--name", "Fable-5"], ["--mtp", head, "--name", "Fable-5"],
        ["--ple", table, "--mtp", head, "--name", "Fable-5"], ["--ple", table, "--no-mtp", "--vision", eyes, "--name", "Fable-5"]]);
    // Without a head neither rejection sampling nor the head's list; past 131,072 the keys in 16 bits and the old ones in RAM.
    const off = plan({ own: { ...own, mtp: "off" } }, { KEYHOLE_CTX: "262144", KEYHOLE_RAM_GB: "21" }, root);
    assert.deepStrictEqual([off.args.slice(2, 6), off.env.KEYHOLE_REJECT, off.env.KEYHOLE_HEAD_LIST, off.env.KEYHOLE_KV16, off.env.KEYHOLE_KVRAM], [["--ctx", "262144", "--ram-gb", "21"], undefined, undefined, "1", "1"]);
    // A head's file or a vision file that is gone: started without it, and named so; the model's file or its table gone, or
    // no family known: no start.
    const lost = path.join(files, "lost.gguf");
    const without = plan({ own: { ...own, mtpFile: lost, vision: lost } }, {}, root);
    assert.deepStrictEqual([without.args.slice(6), without.without], [["--ple", table, "--no-mtp", "--name", "Fable-5"], ["mtp", "vision"]]);
    assert.deepStrictEqual([{ model: lost }, { ple: lost }, { family: "" }].map(o => /^Fable-5 (needs|is not)/.test(plan({ own: { ...own, ...o } }, {}, root).error)), [true, true, true]);
    // Flash-Next's: its warm-up, 24 GB, the long prompt's products off the matrix units, none of Qwen4-35B-A3B's switches.
    const flash = plan({ own: { ...own, family: "Qwen3.8-Flash-Next", model: flashy, ple: "", mtp: "default" } }, {}, root);
    assert.deepStrictEqual([flash.args.slice(1, 6), flash.env], [["engine/fixtures/qwen-warm-wiki-1200.bin", "--ctx", "32768", "--ram-gb", "24"], { KEYHOLE_MODELS: all, KEYHOLE_SPARE_GB: "0.6", KEYHOLE_SAMPLING: "model", KEYHOLE_MMA: "0", KEYHOLE_PARK: "2" }]);
    // Muse Glimmer's: no warm-up and no RAM for experts, which it has not, and the variables of its own words, the VRAM left free among them only where it is set.
    const light = (env = {}) => plan({ own: { ...own, family: "Muse-Glimmer-1.5-30B", model: muse, ple: "", mtp: "default", vision: "" } }, env, root);
    assert.deepStrictEqual([light({ KEYHOLE_CTX: "65536", KEYHOLE_RAM_GB: "16" }).args, light().env, light({ KEYHOLE_SPARE_GB: "1" }).env.KEYHOLE_SPARE_GB], [[muse, "--ctx", "65536", "--mtp", "default", "--vision", "default", "--name", "Fable-5"],
        { KEYHOLE_MODELS: all, KEYHOLE_SAMPLING: "model", KEYHOLE_PARK: "2" }, "1"]);
    // NemoChonk-Nano's: its warm-up, 24 GB, and the variables of its own words.
    const nano = (env = {}) => plan({ own: { ...own, family: "NemoChonk-Nano-95B-A7B", model: muse, ple: "", mtp: "default", vision: "" } }, env, root);
    assert.deepStrictEqual([nano({ KEYHOLE_CTX: "65536" }).args, nano({ KEYHOLE_RAM_GB: "21", KEYHOLE_HEAD: "0" }).args.slice(5, 7), nano().env], [[muse, "engine/fixtures/nemo-warm-1200.bin", "--ctx", "65536", "--ram-gb", "24", "--mtp", "default", "--vision", "default", "--name", "Fable-5"],
        ["21", "--no-mtp"], { ...plan("nemochonk-gsq-iq3xxs", {}, root).env, KEYHOLE_MODELS: all }]);
    // The cache's warm-up where it is there, as for the catalog's words.
    fs.mkdirSync(path.join(root, "results", "cache", "qwen4-35b"), { recursive: true });
    fs.writeFileSync(path.join(root, "results", "cache", "qwen4-35b", "warm-wiki-1200.bin"), "");
    assert.strictEqual(plan({ own }, {}, root).args[1], "results/cache/qwen4-35b/warm-wiki-1200.bin");
    // The server's flags: the shed for a model of one's own of either family by its family, whatever its file's name; the
    // catalog's by their files' names, as before.
    const shed = { KEYHOLE_SHED: "49152" }, tail = a => a.slice(a.indexOf("--port"));
    assert.deepStrictEqual([tail(served(p.args, shed, 9000, "Qwen4-35B-A3B")), tail(served(flash.args, shed, 9000, "Qwen3.8-Flash-Next")), tail(served(p.args, shed, 9000))],
        [["--port", "9000", "--ctx", "65536", "--shed", "49152", "--shed-whole", "2"], ["--port", "9000", "--ctx", "32768", "--shed", "49152", "--shed-whole", "2"], ["--port", "9000", "--ctx", "65536"]]);
    // The catalog's words are as they were: their whole flags and switches (the command `node app/engine/modes.mjs WORD`
    // prints, as before this change); an exact word of a file in 4 to 6 bits with the head's list of 32,768 tokens and
    // those the context holds, the list of 65,536 alone where KEYHOLE_HEAD_SEEN is 0, and a never-waiting word without.
    const iq4 = plan("qwen4-35b-iq4xs", { KEYHOLE_CTX: "262144" }, root), q = plan("qwen", {}, root);
    assert.deepStrictEqual([iq4.args.map(slash), iq4.env, q.args.map(slash), q.env, tail(served(iq4.args, shed, 9000))], [
        ["models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "results/cache/qwen4-35b/warm-wiki-1200.bin", "--ctx", "262144", "--ram-gb", "16"],
        { KEYHOLE_SPARE_GB: "0.6", KEYHOLE_SAMPLING: "model", KEYHOLE_BAR: "0", KEYHOLE_HEAD_LIST: "32768", KEYHOLE_HEAD_SEEN: "4096", KEYHOLE_TABLE: "1", KEYHOLE_KV16: "1", KEYHOLE_KVRAM: "1", KEYHOLE_HALVES: "0", KEYHOLE_WARM: "card", KEYHOLE_PARK: "2" },
        ["models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf", "engine/fixtures/qwen-warm-wiki-1200.bin", "--ctx", "32768", "--ram-gb", "24", "--no-wait", "0"],
        { KEYHOLE_SPARE_GB: "0.6", KEYHOLE_SAMPLING: "model", KEYHOLE_MMA: "0" }, ["--port", "9000", "--ctx", "262144", "--shed", "49152", "--shed-whole", "4"]]);
    const lists = env => { const e = plan("qwen4-35b-iq4xs", env, root).env; return [e.KEYHOLE_HEAD_LIST, e.KEYHOLE_HEAD_SEEN]; };
    assert.deepStrictEqual([lists({ KEYHOLE_HEAD_SEEN: "0" }), lists({ KEYHOLE_HEAD_LIST: "0" }), lists({ KEYHOLE_HEAD_LIST: "65536" }), plan("qwen4-35b", {}, root).env.KEYHOLE_HEAD_SEEN],
        [["65536", undefined], [undefined, undefined], ["65536", "4096"], undefined]);

    // 3. The engine's check, with the scripted engine: what it said, the repacked tensors summed by name; a start that would
    // stop still gives the engine's answer (status 1); a file that is no GGUF; an engine that says nothing, or too late.
    const check = (o, ms) => inspect(engine, { model: fable, ple: "", mtp: "default", mtpFile: "", vision: "", ...o }, ms);
    const missing = await check({}), given2 = await check({ ple: table, mtp: "custom", mtpFile: head, vision: eyes });
    assert.deepStrictEqual([missing.ok, missing.ple.status, missing.errors.length, missing.family, missing.repacked], [false, "missing", 1, "Qwen4-35B-A3B", { tensors: 2, by: [{ tensors: "attn_q.weight", count: 2, from: ["Q4_K", "Q6_K"] }] }]);
    assert.deepStrictEqual([given2.ok, given2.ple.status, given2.mtp.mode, given2.mtp.file, given2.vision.fits], [true, "from --ple", "custom", head, true]);
    assert.deepStrictEqual([(await check({ model: junk })).errors, (await check({ model: flashy, mtp: "off" })).mtp.mode], [[`${junk}: it is not a GGUF file`], "off"]);
    process.env.FAKE_INSPECT_MS = "3000";
    const late = await check({}, 500);
    delete process.env.FAKE_INSPECT_MS;
    assert.deepStrictEqual([late.ok, late.errors], [false, ["the engine's check took more than 0.5 s"]]);
    const absent = await inspect([path.join(home, "no-engine.exe")], { model: fable, mtp: "off" });
    assert.deepStrictEqual(absent.errors, ["the engine's program was not found"]);
    // Neither of these two is the engine's word of the file: it is not kept as that, and the next look asks again. (A file that is said not to start has no Start.)
    const says = [late, absent, missing], kept = keeper({ list: () => [own], ask: async () => says.shift(), kept: path.join(home, "kept", "own-files.json"), release: "1" }), heard = [];
    for (let i = 0; i < 4; i++) { await kept.look(); heard.push(kept.said(own)?.errors.length ?? null); }
    assert.deepStrictEqual([heard, says.length], [[null, null, 1, 1], 0]);
    // Its files changed while the engine still reads the ones before: the look asked for then comes after this one.
    let chosen = { ...own, vision: "" };
    const slowly = keeper({ list: () => [chosen], ask: async f => { await sleep(100); return { ...given2, vision: { file: f.vision } }; }, kept: path.join(home, "kept", "changed.json"), release: "1" }), looked = slowly.look();
    await sleep(30);
    chosen = { ...own, vision: eyes };
    slowly.look();
    await looked;
    assert.strictEqual(slowly.said(chosen)?.vision.file, eyes);
    // What it takes of a PC is reckoned at its family's longest context where the settings hold a longer one, which the list's files of that model take: the figures
    // are of a start that can be made of it.
    const at = ctx => { const { full, ram, drive } = fitHere(entry(own, given2), { ram: 31.1 * 2 ** 30, gpu: { bytes: 16 * 2 ** 30 } }, ctx); return [full, ram, drive]; };
    assert.deepStrictEqual([at(524288), at(131072)[0]], [at(262144), 131072]);
    // This checkout's engine on the real files' headers, where they are on this PC (no GPU, no model loaded).
    const real = [path.join(KEYHOLE, "engine", "target", "release", "keyhole-engine.exe"), path.join(KEYHOLE, "models", "Qwen4-35B-A3B-UD-GGUF", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
        path.join(KEYHOLE, "models", "Qwen4-35B-A3B-GGUF", "mtp-Qwen4-35B-A3B-Q4_0.gguf")];
    let ran = "the real engine's check skipped: its program or the model's files are not on this PC";
    if (real.every(f => fs.existsSync(f))) {
        const stock = await inspect([real[0]], { model: real[1], ple: "", mtp: "custom", mtpFile: real[2], vision: "" });
        assert.deepStrictEqual([stock.ok, stock.family, stock.ple.status, stock.mtp.mode, stock.mtp.type, stock.errors], [true, "Qwen4-35B-A3B", "in the model's file", "custom", "Q4_0", []]);
        const notGguf = await inspect([real[0]], { model: junk, ple: "", mtp: "off", mtpFile: "", vision: "" });
        assert.deepStrictEqual([notGguf.ok, notGguf.errors.length], [false, 1]);
        ran = "the real engine's check ran on UD-IQ4_XS's header";
    }

    // 4. The host's calls, with a scripted dialog that notes what it was asked.
    const asked = [], settings = store(path.join(home, "settings", "settings.json")), models = path.join(home, "models");
    let picked = table;
    const dialog = (from, file, title) => { asked.push([file, title]); return Promise.resolve(file ? picked : ""); };
    fs.mkdirSync(models);
    settings.set({ models });
    const host = await start({ engine: `http://127.0.0.1:${free}`, ctx: 0, effort: "medium", log, bash: gitBash(), chats: path.join(home, "chats"), quiet: true,
        claudeConfig: path.join(home, "claude.json"), app: { repo, bash: gitBash(), settings, engine, dialog, events: () => Promise.resolve("") } });
    const state = empty(), stop = new AbortController();
    listen(host.url, host.token, e => apply(state, e), stop.signal).catch(() => {});
    const post = (route, body) => call(host.url, host.token, route, body);
    const until = async (test, what, tries = 600) => {
        for (let i = 0; i < tries; i++, await sleep(25)) if (test(state)) return;
        throw new Error(`waited in vain for ${what}: ${JSON.stringify({ phase: state.app?.phase, why: state.app?.why })}`);
    };
    /** The files of one's own as the page has them, and one of them. */
    const mines = () => state.app.catalog.find(m => m.id === "own")?.files ?? [], file = word => mines().find(f => f.id === word);
    try {
        await until(s => s.app?.catalog, "the app's view");
        assert.deepStrictEqual(mines(), []); // no such model before one is added
        // The file dialog's title is the host's own by what the page names, any other its first.
        assert.deepStrictEqual([(await post("/api/app/pick", { file: true, what: "ple" })).file, (await post("/api/app/pick", { file: true, what: "<b>" })).file], [table, table]);
        assert.deepStrictEqual(asked, [[true, PICKS.ple], [true, PICKS.lora]]);
        // A file added by its path: refused where it is not there, is no GGUF file, or is of a model that Keyhole does not run, in the engine's words.
        const add = async file => { const { status, error, word } = await post("/api/app/own-add", { file }); return [status, error ?? word]; };
        assert.deepStrictEqual([await add(path.join(files, "gone.gguf")), await add(junk), await add(other)], [[400, "the model's file: there is no such file"], [409, `${junk}: it is not a GGUF file`],
            [409, "this engine serves qwen4exp, nemochonk and muse-glimmer models, and this file is of llama"]]);
        // One added by the dialog: kept under its file's name, and once, though it lacks its n-gram table: the page says what.
        picked = fable;
        const word = "own:fable-q4-k-m";
        assert.deepStrictEqual(await Promise.all([post("/api/app/own-add", {}), add(fable)]).then(async two => [...two, await add(fable), asked.at(-1)]), [{ status: 200, word }, [200, word], [200, word], [true, PICKS.model]]); // from two pages at once too
        await until(() => file(word), "the file on the list");
        const first = file(word), { said, own: kept, ...shown } = first;
        assert.deepStrictEqual([shown.name, shown.family, shown.of, shown.like, shown.here, shown.path, shown.quant, shown.modes], ["Fable-Q4_K_M", "Qwen4-35B-A3B", "qwen4-35b", "qwen4-35b-iq4xs", true, fable, "experts IQ4_XS and Q4_K", [{ word, name: "Exact", more: false }]]);
        assert.deepStrictEqual([said.ok, said.ple.status, said.mtp.file, said.vision.file, kept.model, mines().length, state.app.contextsOf[word].at(-1)], [false, "missing", head, eyes, fable, 1, 262144]);
        assert.match(state.app.starts[word].error, /has no per_layer_token_embd\.weight/);
        // A start that the check refuses says why, in the engine's words, and starts nothing.
        assert.deepStrictEqual(await post("/api/app/start", { mode: word, context: 32768, folder: work }), { status: 200 });
        await until(s => s.app.phase === "ended", "the refused start");
        assert.match(state.app.why, /^Fable-Q4_K_M would not start: .* has no per_layer_token_embd\.weight/);
        assert.strictEqual(starts().length, 0);
        // Changed: another name, which has to be a plain one, and the files beside it named. It is looked at anew by itself.
        assert.strictEqual((await post("/api/app/own-save", { own: { ...kept, name: "rm -rf /" } })).status, 400);
        const fixed = await post("/api/app/own-save", { own: { ...kept, name: "Fable-5", ple: table, mtp: "custom", mtpFile: head, vision: eyes } });
        assert.deepStrictEqual([fixed.status, fixed.settings.own.map(o => [o.id, o.name, o.family])], [200, [["fable-q4-k-m", "Fable-5", "Qwen4-35B-A3B"]]]);
        await until(s => file(word).said?.ok && !s.app.starts[word].error, "the file looked at anew");
        // What it takes of this PC is reckoned from its header, as for a file of the list: UD-IQ4_XS's experts, and its other weights.
        const { fit } = file(word);
        assert.deepStrictEqual([fit, Object.hasOwn(state.app.fits.byFile, word)], [{ experts: 10240, slot: 1716224, mean: 1703936, vram: 5978 }, true]);
        // A start of it: its flags and the server's, the shed by its family; the facts.
        assert.strictEqual((await post("/api/app/settings", { set: { shed: 49152, ramGb: 9 } })).status, 200); // as much RAM as any PC may give
        assert.deepStrictEqual(await post("/api/app/start", { mode: word, context: 65536, folder: work }), { status: 200 });
        await until(s => s.app.phase === "ready" && s.status.ready, "the engine to answer");
        const [begun] = starts(), bare = args => args.map(a => (a.startsWith(home) ? a.slice(home.length).replaceAll("\\", "/") : a));
        assert.deepStrictEqual(bare(begun.args.slice(2)), ["--ctx", "65536", "--ram-gb", "9", "--ple", "/own files/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
            "--mtp", "/own files/mtp-Mine-Q4_0.gguf", "--vision", "/own files/mmproj-F16.gguf", "--name", "Fable-5", "--port", String(free), "--ctx", "65536", "--shed", "49152", "--shed-whole", "2"]);
        assert.deepStrictEqual([begun.args[0], begun.env.KEYHOLE_REJECT, begun.env.KEYHOLE_WARM, begun.env.KEYHOLE_MODELS, state.app.ran.own, state.app.ran.mode, state.app.ran.like, settings.get().mode, settings.get().ownId, state.app.chosen],
            [fable, "1", "card", models, { id: "fable-q4-k-m", name: "Fable-5" }, word, "qwen4-35b-iq4xs", "own", "fable-q4-k-m", word]);
        // It is not taken off the list while it runs. A context its family does not take, and a file that is not on the list, are refused.
        assert.strictEqual((await post("/api/app/own-delete", { id: "fable-q4-k-m" })).status, 409);
        await post("/api/app/stop");
        await until(s => s.app.phase === "idle", "the stop");
        assert.deepStrictEqual([(await post("/api/app/start", { mode: word, context: 524288, folder: work })).status, (await post("/api/app/start", { mode: "own:nobody", folder: work })).status], [400, 400]);

        // One of Muse Glimmer's: the same card, its own contexts and efforts, and its VRAM from its header. Its draft model and its vision file are the catalog's
        // parts that a start of it would lack, until they are in the models' folder, where the engine finds them.
        assert.deepStrictEqual(await add(muse), [200, "own:muse-tune"]);
        await until(() => file("own:muse-tune")?.said, "the other file on the list");
        const tune = file("own:muse-tune"), lacks = () => state.app.starts["own:muse-tune"];
        assert.deepStrictEqual([tune.family, tune.like, tune.quant, tune.fit.whole, tune.fit.blocks.length, state.app.contextsOf["own:muse-tune"].at(-1)], ["Muse-Glimmer-1.5-30B", "muse-glimmer-gsq-iq3xxs", "IQ3_XXS and Q4_K", 52 * 200e6 + 590e6 + 853e6, 52, 1048576]);
        const parts = MODELS.find(m => m.id === "muse-glimmer").extras;
        assert.deepStrictEqual([lacks().without, lacks().drafts], [parts.filter(x => x.kind === "head").map(x => x.id), false]); // the vision file beside it is taken
        const there = path.join(models, parts[0].folder);
        fs.mkdirSync(there);
        for (const x of parts.filter(x => x.kind === "head")) fs.writeFileSync(path.join(there, x.shards[0].name), "draft");
        assert.deepStrictEqual(await post("/api/app/start", { mode: "own:muse-tune", context: 65536, folder: work }), { status: 200 });
        await until(s => s.app.phase === "ready" && s.status.ready, "the other engine to answer");
        assert.deepStrictEqual(bare(starts()[1].args), ["/own files/Muse-Tune.gguf", "--ctx", "65536", "--mtp", "default", "--vision", "default", "--name", "Muse-Tune", "--port", String(free), "--ctx", "65536"]);
        assert.deepStrictEqual([lacks().without, lacks().drafts, starts()[1].env.KEYHOLE_RAM_GB], [[], true, undefined]);
        await post("/api/app/stop");
        await until(s => s.app.phase === "idle", "the second stop");
        // One that ended for want of memory: what would help a model without experts, as for a file of the list. Before, the app told its owner to set the RAM or the VRAM for
        // experts, which such a start does not have.
        Object.assign(process.env, { FAKE_END_MS: "300", FAKE_END_SAYS: "Error: 9.1 GB of this model and its context lie in RAM, and the PC has no room for them" });
        await post("/api/app/start", { mode: "own:muse-tune", context: 65536, folder: work });
        await until(s => s.app.phase === "ended", "its end for want of RAM");
        assert.match(state.app.advice, /^This PC did not give the engine the RAM for what the graphics card has no room for at a context of 65,536\. Choose a shorter context or a smaller file/);
        for (const name of ["FAKE_END_MS", "FAKE_END_SAYS"]) delete process.env[name];
        const small = advice("Not enough memory left", { pc: { ram: 32 * 2 ** 30, gpu: { bytes: 4 * 2 ** 30 } }, file: file("own:muse-tune"), context: 32768 }).says;
        assert.match(small, /^The GPU ran out of memory: Muse-Tune at a context of 32,768 takes \d+ GB of VRAM more than this PC's card has\./); // by its name, not by its word

        // A folder that the person names is looked through for files that are not in the list too: those of a model that Keyhole runs are told, with the model's
        // name, and not those added already, parts of a file after its first, the files that go beside a model, or what is too small to be one.
        const downloaded = path.join(home, "downloaded"), names = { "Muse-RP-00001-of-00002.gguf": "muse", "Muse-RP-00002-of-00002.gguf": "muse", "mmproj-RP.gguf": "eyes", "Other.gguf": "llama" };
        sparse(downloaded, Object.fromEntries(Object.keys(names).map(name => [name, 2e9])));
        for (const [name, text] of Object.entries(names)) { const f = fs.openSync(path.join(downloaded, name), "r+"); fs.writeSync(f, text); fs.closeSync(f); }
        fs.writeFileSync(path.join(downloaded, "small.gguf"), "muse");
        const seen = await post("/api/app/elsewhere", { folder: downloaded }), theirs = path.join(fs.realpathSync.native(downloaded), "Muse-RP-00001-of-00002.gguf");
        assert.deepStrictEqual([seen.ids, seen.others], [[], [{ file: theirs, name: "Muse-RP-00001-of-00002", family: "Muse-Glimmer-1.5-30B" }]]);
        // So is the folder of Keyhole's own models, where a person may keep such a file too: none was said to be there.
        sparse(models, { "mine/Muse-Here.gguf": 2e9 });
        const at = fs.realpathSync.native(path.join(models, "mine", "Muse-Here.gguf")), f = fs.openSync(at, "r+");
        fs.writeSync(f, "muse");
        fs.closeSync(f);
        assert.deepStrictEqual((await post("/api/app/elsewhere", { folder: models })).others, [{ file: at, name: "Muse-Here", family: "Muse-Glimmer-1.5-30B" }]);

        // What the engine said is kept beside the settings. Off the list, the one started last is not chosen any more, and its file stays.
        assert.deepStrictEqual(Object.keys(JSON.parse(fs.readFileSync(path.join(home, "settings", "own-files.json"), "utf8"))), ["fable-q4-k-m", "muse-tune"]);
        const deleted = await post("/api/app/own-delete", { id: "muse-tune" });
        assert.deepStrictEqual([deleted.settings.own.map(o => o.id), deleted.settings.ownId, deleted.settings.mode === "own", (await post("/api/app/own-delete", { id: "muse-tune" })).status, fs.existsSync(muse)], [["fable-q4-k-m"], "", false, 400, true]);
        // Another file of its name, added later, is another file: it has an id of its own, by which this PC's loads and measurements are kept. Before, it had the first one's
        // load as its own, so its RAM was reckoned from that, and "last measured" was that one's.
        const second = path.join(home, "another folder", "Muse-Tune.gguf");
        fs.mkdirSync(path.dirname(second));
        fs.writeFileSync(second, "muse");
        assert.deepStrictEqual([await add(second), settings.get().own.at(-1).name, state.app.loads["own:muse-tune 65536"]?.vram], [[200, "own:muse-tune-2"], "Muse-Tune", 3589]);
        assert.ok(!alive(begun.pid), "the engine's process is gone");
    } finally {
        stop.abort();
        host.quit();
        await host.ended;
    }

    // 5. The log's lines of a model's files, as the page shows them: the head chosen or why none, the table given apart,
    // the tensors repacked.
    const lines = path.join(home, "own.log");
    fs.writeFileSync(lines, "MTP: default, G:/m/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf (Q4_0)\n  the n-gram (engram, PLE) table from G:/m/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file (IQ4_NL, 1.23 GB), given with --ple\n"
        + "  repacked in Q8_0 as they load, 344 tensors the engine has no product for in their file's packing there: 10 attn_q.weight (Q4_K)\n");
    const r = reader(lines, "low");
    r.poll();
    assert.deepStrictEqual([r.view().rows.find(([name]) => name === "Files")[1], r.view().counts.mtp, r.view().note], ["drafting head mtp-Qwen4-35B-A3B-Q4_0.gguf (Q4_0, default); n-gram table Qwen4-35B-A3B-engram-IQ4_NL.gguf_file (IQ4_NL, 1.23 GB, given apart); 344 tensors repacked in Q8_0",
        { mode: "default", file: "G:/m/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf", type: "Q4_0" }, ""]);
    fs.appendFileSync(lines, "MTP: warning: the head of mtp-x.gguf does not fit: its token_embd.weight is [2560, 248320]; writing without a drafting head\nMTP: off: the model writes without a drafting head\n");
    r.poll();
    assert.deepStrictEqual([r.view().counts.mtp, r.view().note], [{ mode: "off" }, "No drafting head: the head of mtp-x.gguf does not fit: its token_embd.weight is [2560, 248320]; writing without a drafting head"]);

    // 6. chat.sh's word `own` gives the engine what the app's plan gives it (KEYHOLE_DRY: what would run, nothing runs),
    // with each head's choice; without KEYHOLE_OWN_MODEL it says what it needs.
    const bash = (more, args = ["own"]) => new Promise(resolve => execFile(gitBash(), [path.join(KEYHOLE, "chat.sh"), ...args], { encoding: "utf8", env: shellEnv(gitBash(), { KEYHOLE_DRY: "1", KEYHOLE_COMMAND: "serve", ...more }) },
        (error, stdout, stderr) => resolve([stdout.trim(), stderr.trim(), error ? 1 : 0])));
    for (const [mtp, vision, family] of [["default", "", "Qwen4-35B-A3B"], ["off", "off", "Qwen4-35B-A3B"], [head, eyes, "Qwen4-35B-A3B"], ["default", "", "Muse-Glimmer-1.5-30B"], ["default", "", "NemoChonk-Nano-95B-A7B"]]) {
        const [model, ple] = family === "Qwen4-35B-A3B" ? [whole, table] : [muse, ""];
        const more = { KEYHOLE_OWN_MODEL: model, KEYHOLE_OWN_PLE: ple, KEYHOLE_OWN_MTP: mtp, KEYHOLE_OWN_VISION: vision, KEYHOLE_OWN_FAMILY: family, KEYHOLE_CTX: "65536" };
        const app = plan({ own: { name: nameOf(model), model, ple, mtp: ["default", "off"].includes(mtp) ? mtp : "custom", mtpFile: mtp, vision, family } }, { KEYHOLE_CTX: "65536" }, KEYHOLE);
        assert.deepStrictEqual(await bash(more), [`./engine/target/release/keyhole-engine.exe serve ${app.args.join(" ")}`, "", 0], `${mtp}, ${family}`);
    }
    assert.deepStrictEqual(await bash({ KEYHOLE_OWN_MODEL: "" }), ["", "own needs KEYHOLE_OWN_MODEL, the model's GGUF file (its first part, where it is split)", 1]);
    assert.ok((await bash({}, ["models"]))[0].split("\n").some(line => line.startsWith("own\t")), "own is among chat.sh's words");
    console.log(`ok: settings, plans, the shed, the engine's check, the host's calls, a start refused and two starts, the log's lines, chat.sh's own; ${ran}`);
} finally {
    process.chdir(os.tmpdir());
    await removed(home); // a scripted engine's watcher may hold it for some seconds after its end
}
process.exit(0);
