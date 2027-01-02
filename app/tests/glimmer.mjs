// Muse Glimmer in the app, a model without experts that belongs whole in VRAM: `node app/tests/glimmer.mjs [DIR]`. First by the app's own modules: its files in
// the catalog, their starts' command lines word for word, the app's and chat.sh's, and that no flag, setting or variable of the other models reaches them, since
// their engine refuses those flags; what they take on cards of several sizes, of RAM and beside other programs (glimmer/fit.mjs); a measurement (glimmer/measured.mjs);
// its efforts; and what the app reads of its engine's log. Then on the page, in a browser without a window, with the scripted engine: the Start page, the Settings, the Benchmark tab, the Models
// screen, the chat and the running engine, none of which speaks of experts there; and the same on cards with less room. No model, no outside request. With DIR,
// pictures of those screens go there.
import "./pc32.mjs";
import assert from "node:assert";
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { shellEnv } from "../app.mjs";
import { APP, KEYHOLE } from "../common.mjs";
import { loadOf } from "../engine/load.mjs";
import { plan, served } from "../engine/modes.mjs";
import { start } from "../host/start.mjs";
import { reader } from "../host/status.mjs";
import { FILES, KNOWN, MODELS, bytes, longest } from "../models/catalog.mjs";
import { ADVANCED, SWITCHES, contexts, described, launch, store } from "../settings.mjs";
import { gitBash } from "../tools/run.mjs";
import { effortOf } from "../web/figures.js";
import { open } from "./browser.mjs";
import { fitted } from "./glimmer/fit.mjs";
import { measuredWhole } from "./glimmer/measured.mjs";
import { MODEL_FILES, removed, scratch, sparse } from "./scratch.mjs";

const WORD = "muse-glimmer-gsq-iq3xxs", SMALL = "muse-glimmer-gsq-iq2xs", model = MODELS.find(m => m.id === "muse-glimmer"), [file, small, ...larger] = FILES.filter(f => f.model === model.id), others_ = FILES.filter(f => f.model === "muse-glimmer-unc"), MUSE = [file, small, ...larger, ...others_], WORDS = MUSE.map(f => f.modes[0].word), [draft, eyes, ...more] = model.extras, GIB = 2 ** 30;
const DIR = "models/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", [GGUF, GGUF2, DRAFT, EYES] = [file, small, draft, eyes].map(x => `${DIR}/${x.shards[0].name}`);
const box = await scratch("keyhole-glimmer-"), LOADED = "loaded in 8.7 s: 52 blocks in VRAM, keys and values for 131072 positions; it writes with the draft model";
/** The same line of a context longer than the card holds; and of a card with less room than the model takes, which has a part of the context too. */
const LONG = `${LOADED.replace("131072", "262144")}; those of all but the last 155648 lie in RAM`, MOVED = `${LONG}; 5 of the blocks lie in RAM, 0.8 GB`;
const FASTER = "  long prompts are read in 16 bits, faster (KEYHOLE_READ16=1)";
delete process.env.KEYHOLE_NO_GPU; // for the engine's unit tests alone, set for every job on GitHub: the starts below are held to their variables, one by one
let host = null, page = null;
try {
    // 1. The catalog's entries: the original's files and those of its uncensored copies, of one part and one mode each; the first two with the draft model and the vision file from one
    // repository at one revision, which serve the others too. What each takes of VRAM is its blocks, its output matrix and what stands beside them.
    assert.deepStrictEqual(MUSE.map(f => [f.id.replace(/^Muse-Glimmer-1\.5-30B-/, ""), f.modes.map(m => `${m.word} ${m.name}`).join(), f.shards.length, f.kind]), [["GSQ-RCO-IQ3_XXS", WORD], ["GSQ-RCO-IQ2_XS", SMALL], ["INT4-Q4_K", "muse-glimmer-int4"], ["UD-Q5_K_M", "muse-glimmer-q5km"], ["Q8_0", "muse-glimmer-q8"],
        ["Uncensored-IQ3_XXS", "muse-glimmer-unc"], ["Uncensored-GSQ-RCO-IQ3_XXS", "muse-glimmer-unc-gsq"], ["Uncensored-IQ2_M", "muse-glimmer-unc-iq2m"], ["Uncensored-Q4_K_M", "muse-glimmer-unc-q4km"]].map(([id, word]) => [id, `${word} Exact`, 1, "muse"]));
    for (const f of MUSE) { const blocks = f.fit.blocks.reduce((n, b) => n + 1e6 * b, 0); assert.ok(f.fit.blocks.length === 52 && f.fit.whole - blocks > 1.1e9 && f.fit.whole - blocks < 2.3e9 && f.says.startsWith("For a card") || /^(Meta's own|For cards)/.test(f.says), f.id); }
    assert.deepStrictEqual([more, [file, small].map(f => [f.modes, f.shards.map(s => s.name), bytes(f)]), [draft, eyes].map(x => [x.kind, bytes(x)])],
        [[], [[[{ word: WORD, name: "Exact" }], [path.basename(GGUF)], 12627774976], [[{ word: SMALL, name: "Exact" }], [path.basename(GGUF2)], 10989277440]], [["head", 1883988992], ["vision", 2055298080]]]);
    assert.deepStrictEqual([path.basename(GGUF2), small.shards[0].sha256], ["Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf", "06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484"]);
    assert.deepStrictEqual([file, small, draft, eyes].map(x => [x.repo, x.revision, x.folder]), Array(4).fill(["ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "910b6e20c9764098ef08b708df2e2be98a3c8394", "Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"]));
    assert.deepStrictEqual([longest(file, file.modes[0]), contexts(WORD).slice(-3), contexts(SMALL).at(-1), contexts("qwen4-35b-iq4xs").at(-1)], [1048576, [262144, 524288, 1048576], 1048576, 524288]);

    // 2. Their command lines: the file, the context and, where they are and unless they are off, the draft model and the vision file; whatever else the caller's environment holds. Nothing
    // of them is in another start. Two conversations parked in RAM, as in every exact mode, or as many as the switch says.
    const words = p => p.args.map(a => a.replaceAll("\\", "/")).join(" "), its = MUSE.map(f => [f.modes[0].word, `models/${f.folder}/${f.shards[0].name}`]), loud = Object.fromEntries(["KV16", "KVRAM", "PARK", "SHED", "SPARE_GB", "RAM_GB", "READ16", "HALVES", "DEEP"].map(name => [`KEYHOLE_${name}`, "1"]));
    for (const [word, gguf] of its) {
        const plain = plan(word, {}, box.repo), all = plan(word, { ...loud, KEYHOLE_CTX: "131072" }, box.repo, [], () => true);
        assert.deepStrictEqual([words(plain), plain.env, plain.used, plain.without, plain.faster, plain.error], [`${gguf} --ctx 32768`, { KEYHOLE_SAMPLING: "model", KEYHOLE_PARK: "2" }, [], [draft.id, eyes.id], [], undefined]);
        assert.deepStrictEqual([words(all), all.env, all.used, all.without], [`${gguf} --ctx 131072 --head ${DRAFT} --vision ${EYES}`, { KEYHOLE_SAMPLING: "model", KEYHOLE_PARK: "1" }, [draft.id, eyes.id], []]);
        assert.deepStrictEqual([["HEAD", "VISION"].map(name => words(plan(word, { [`KEYHOLE_${name}`]: "0" }, box.repo, [], () => true))), served(all.args, loud, 8080).slice(-4).join(" ")],
            [[`${gguf} --ctx 32768 --vision ${EYES}`, `${gguf} --ctx 32768 --head ${DRAFT}`], "--port 8080 --ctx 131072"]);
    }
    assert.deepStrictEqual(its.slice(0, 2), [[WORD, GGUF], [SMALL, GGUF2]]);
    for (const s of KNOWN.filter(s => s.file.kind !== "muse")) assert.ok(!/glimmer/i.test(words(plan(s.word, {}, box.repo, [], () => true))), s.word);
    // chat.sh's words give the engine the same line and the same variables (its engine here a script that prints them): the room left free on the card only where the caller names it.
    const spy = path.join(box.home, "spy.sh"), there = path.join(box.home, "there").replaceAll("\\", "/"), at = line => line.replaceAll("models/", `${there}/`);
    const sh = (env, word) => new Promise(resolve => execFile(gitBash(), [path.join(KEYHOLE, "chat.sh"), word], { encoding: "utf8", env: shellEnv(gitBash(), { KEYHOLE_RIG_HELD: "1", KEYHOLE_MODELS: there, ...env, KEYHOLE_ENGINE: spy, KEYHOLE_COMMAND: "serve" }) }, (error, out, err) => resolve([out, err, error ? 1 : 0])));
    fs.writeFileSync(spy, "#!/usr/bin/env bash\necho \"$*\"\nenv | grep ^KEYHOLE_ | grep -vE '^KEYHOLE_(ENGINE|COMMAND|RIG_HELD|MODELS|ELSEWHERE)=' | sort\n", { mode: 0o755 });
    assert.deepStrictEqual(await sh({}, WORD), [`serve ${at(GGUF)} --ctx 32768\nKEYHOLE_PARK=2\nKEYHOLE_SAMPLING=model\n`, "", 0]);
    assert.match((await sh({ KEYHOLE_SPARE_GB: "1.2" }, WORD))[0], /\nKEYHOLE_SPARE_GB=1\.2\n/);
    sparse(path.join(there, draft.folder), { [draft.shards[0].name]: bytes(draft), [eyes.shards[0].name]: bytes(eyes) });
    for (const [i, [word]] of its.entries()) for (const env of [{}, { KEYHOLE_CTX: "262144" }, { KEYHOLE_HEAD: "0" }, { KEYHOLE_VISION: "0" }].slice(0, i < 2 ? 4 : 1)) assert.strictEqual((await sh(env, word))[0].split("\n")[0], `serve ${at(words(plan(word, env, box.repo, [], () => true)))}`);

    // 3. The settings, every one set away from its default: this start gets those that mean something to it, and no flag at all.
    const set = { saved: true, faster: true, savedGb: 30, shed: 8192, shedWhole: 3, ramGb: 20, vramGb: 9, spareGb: 2, think: 1536, presence: 1.5, repetition: 1.1, preserve: false, head: false, headNever: false, draft: 4, vision: false, waitHeaviest: 2, waitShare: 0.16, port: 8099, models: "M", lora: "F.gguf", lora35: "Q.gguf",
        switches: SWITCHES.map(sw => ({ name: sw.name, value: "1" })) };
    for (const [word] of its) assert.deepStrictEqual(launch(set, word), { env: { KEYHOLE_SAVED_GB: "30", KEYHOLE_SPARE_GB: "2", KEYHOLE_THINK: "1536", KEYHOLE_PRESENCE_PENALTY: "1.5", KEYHOLE_REPETITION_PENALTY: "1.1", KEYHOLE_READ16: "1", KEYHOLE_HEAD: "0", KEYHOLE_VISION: "0", KEYHOLE_PORT: "8099", KEYHOLE_MODELS: "M", KEYHOLE_PARK: "1", KEYHOLE_SAMPLING: "1" }, flags: [] });
    assert.deepStrictEqual([WORD, "nemochonk-gsq-iq3xxs"].map(word => launch({ spareGb: ADVANCED.spareGb.default }, word).env), [{}, { KEYHOLE_SPARE_GB: "0.6" }]); // not set: its engine's own two numbers
    const TAKEN = Object.entries(ADVANCED).filter(([, item]) => !item.only || item.only.words.includes(WORD)).map(([key]) => key);
    assert.deepStrictEqual(TAKEN, ["saved", "faster", "savedGb", "spareGb", "think", "presence", "repetition", "head", "showPreview", "pickSkills", "vision", "port", "lan", "models", "switches"]);
    // Faster reading, on unless it is switched off, needs no matrix units for this model: on a card without them the page has it for its starts alone, and for the others' where the card has them.
    const reading = gpu => { const { only, any, check, says, saysWhole } = described(gpu).find(item => item.key === "faster"); assert.deepStrictEqual([any, check], [undefined, undefined]); assert.ok([says, saysWhole].every(words => /No loss of quality in our tests/.test(words) && !/lossless|experiment|not exact/i.test(words))); return only.words; };
    assert.deepStrictEqual([ADVANCED.faster.default, reading({}), reading(null)], [true, WORDS, WORDS]);
    assert.ok([WORD, SMALL, "qwen4-35b-iq4xs", "nemochonk-gsq-iq3xxs"].every(word => reading({ fast: true }).includes(word)));

    // 4. What they take of this PC, and which of them is picked for it.
    fitted(file, small, WORD);

    // The Benchmark tab's measurement of them, by its modules; the tab itself is below.
    await measuredWhole(file, small, draft, box.home);

    // 5. Its efforts: four, high for whoever chose none, which the settings have as medium; medium where it was chosen for this model.
    assert.deepStrictEqual([["medium", ""], ["medium", "qwen"], ["medium", WORD], ["low", "qwen"], ["max", "qwen"]].map(([word, chosen]) => effortOf(WORD, word, chosen)), ["high", "high", "medium", "low", "xhigh"]);

    // 6. Its engine's log: the load's one line, with what lies in RAM of a context longer than the card holds and of the model, and what became of its draft model's guesses.
    const loaded = { seconds: 8.7, blocks: 52, positions: 262144, drafts: true, held: 155648 };
    assert.deepStrictEqual([loadOf(["the matrix units: ...", LOADED]), loadOf([LOADED.replace(/;.*/, "")]).drafts, loadOf(["serving"])], [{ seconds: 8.7, blocks: 52, positions: 131072, drafts: true }, false, null]);
    assert.deepStrictEqual([LONG, LONG.replace("; it writes with the draft model", ""), MOVED, `${LOADED}; 5 of the blocks lie in RAM, 0.8 GB`].map(line => loadOf([line])),
        [loaded, { ...loaded, drafts: false }, { ...loaded, moved: 5, movedGb: 0.8 }, { seconds: 8.7, blocks: 52, positions: 131072, drafts: true, moved: 5, movedGb: 0.8 }]);
    const LOG = [LOADED, "serving Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS on http://127.0.0.1:8080/v1, a context of 131072 tokens; whatever a request says (KEYHOLE_SAMPLING=model), temperature 1, top_p 0.95, top_k Some(64)",
        "msg_1: 5000 prompt tokens, 0 kept, 5000 run in 16.00 s = 312.5 tok/s; 400 written in 5.00 s = 80.0 tok/s; finish_reason end_turn", "  msg_1: written by kind: thinking 100 in 1.50 s, answers 300 in 3.50 s, calls 0 in 0.00 s",
        "msg_2: 5600 prompt tokens, 5400 kept, 200 run in 0.80 s = 250.0 tok/s; 300 written in 3.75 s = 80.0 tok/s; finish_reason end_turn", "  the 400 tokens written before this prompt: 100 passes, 500 drafts made, 300 kept", ""].join("\n");
    /** What the host reads of a log with this load. */
    const logged = (name, load) => { const log = path.join(box.home, name); fs.writeFileSync(log, LOG.replace(LOADED, load)); const read = reader(log, "high"); read.poll(); const view = read.view(); return { log, ...view, rows: Object.fromEntries(view.rows) }; };
    const plainly = logged("session.log", LOADED), long = logged("long.log", `${LONG}\n${FASTER}`), little = logged("little.log", MOVED);
    assert.deepStrictEqual([plainly.rows.Memory, plainly.rows.Mode, plainly.counts.fast, plainly.counts.perPass, plainly.counts.keptShare, plainly.counts.head, plainly.tiers, plainly.load.blocks], ["all 52 blocks in VRAM, keys and values for 131,072 positions", "Exact, draft model on, effort high", false, 4, 0.6, "on", null, 52]);
    assert.deepStrictEqual([long.rows.Memory, long.rows.Mode, long.counts.fast, long.counts.head], ["all 52 blocks in VRAM, keys and values for 262,144 positions, all but the last 155,648 in RAM", "Exact, faster reading, draft model on, effort high", true, "on"]);
    assert.strictEqual(little.rows.Memory, "47 of 52 blocks in VRAM, the other 5 in RAM (0.7 GB), keys and values for 262,144 positions, all but the last 155,648 in RAM");

    // 7. The page, on a PC whose other programs hold 1.2 GB of the card. The settings are those of a person who had another model before, some changed that this one does not take.
    Object.assign(process.env, { FAKE_LOAD_MS: "300", FAKE_LOG: plainly.log });
    const settings = store(box.settings), models = path.join(box.home, "models");
    sparse(models, { ...MODEL_FILES, ...Object.fromEntries([file, small, draft, eyes].map(x => [`${x.folder}/${x.shards[0].name}`, bytes(x)])) });
    settings.set({ models, ramGb: 20, vramGb: 9, shed: 8192, waitHeaviest: 2, context: 262144 });
    process.chdir(box.work);
    let others = 1.2e9;
    const opened = async home => {
        host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: true,
            claudeConfig: path.join(box.home, "claude.json"), app: { repo: box.repo, bash: gitBash(), settings, engine: box.engine, others: async () => others } });
        page = await open(host.url + "/", home, { width: 1240, height: 860, motion: "reduce" });
    };
    await opened(box.home);
    const out = process.argv[2] && path.resolve(APP, "..", process.argv[2]), field = name => `document.querySelector("[data-name='${name}']")`;
    const shot = async name => { if (!out) return; fs.mkdirSync(out, { recursive: true }); await new Promise(resolve => setTimeout(resolve, 400)); await page.shot(path.join(out, `${name}.png`)); };
    const go = name => page.run(`[...document.querySelectorAll(".place")].find(b => b.textContent.startsWith(${JSON.stringify(name)})).click()`);
    const pick = (name, value) => page.run(`(() => { const s = ${field(name)}; s.value = "${value}"; s.dispatchEvent(new Event("change", { bubbles: true })); })()`);
    /** What the part of the page at `at` says, in its titles too, of experts, of picks or of waiting for the drive. */
    const silent = async (what, at = ".screen") => assert.deepStrictEqual(await page.run(`(() => { const part = document.querySelector(${JSON.stringify(at)}), titles = [...part.querySelectorAll("[title], [aria-label]")].flatMap(e => [e.title, e.getAttribute("aria-label")]);
        return [part.innerText, ...titles].filter(Boolean).join("\\n").match(/.{0,60}(?:expert|\\bpicks\\b|never[- ]wait|from the drive).{0,60}/gi) ?? []; })()`), [], what);
    /** Where the start chosen lies, as the Start page says it: the parts under the bar, the line, and how many memories it has a bar of. */
    const lies = () => page.run(`[[...document.querySelectorAll(".spread-legend > span")].map(s => s.textContent), document.querySelector(".spread-source").textContent, document.querySelectorAll(".spread-bar").length]`);
    /** The Models screen's picks for the tab shown, each with its file's name in the model and its words; and the files' cells. */
    const picked = () => page.run(`[[...document.querySelectorAll(".model-pick")].map(p => [p.querySelector(".pick-kind").textContent, p.querySelector(".pick-name").textContent.replace("${model.name}-", ""), p.querySelector(".pick-says").textContent]), document.querySelector(".picks-note")?.textContent ?? "",
        [...document.querySelectorAll(".model tr.file")].map(r => [...r.children].map(c => c.textContent))]`);

    // The Start page: the model chosen from the list. Its one mode in its own words, where it lies, four efforts with high pressed, its contexts, its two switches, and nothing left out that would mean something.
    await page.until(`${field("file")}?.value`, "the Start page");
    await pick("file", file.id);
    // The context of the last start, another model's, is more than the card holds of this one: RAM takes all of it, and the line says from where on a chat slows down faster.
    await page.until(`document.querySelector(".sp-others") && document.querySelector(".sp-old") && ${field("context")}.value === "262144"`, "where it lies, with this PC's figures");
    assert.deepStrictEqual(await lies(), [["Model, draft model 12.2 GB", "Context in VRAM 1.7 GB", "Other programs 1.1 GB", "Context in RAM 3.3 GB"], "Fits this PC. A chat slows down faster past 128k tokens.", 2]);
    await silent("a long context", ".choose");
    await shot("glimmer-start-long");
    await pick("context", 0);
    await page.until(`${field("context")}.value === "0"`, "the context at auto");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".mode-one").textContent, document.querySelector(".modes-row .mode-says").textContent, document.querySelector(".spread-row > span").textContent,
        [...document.querySelectorAll("[data-name^=effort-]")].map(b => b.textContent + (b.getAttribute("aria-pressed") === "true" ? "*" : "")), [...${field("context")}.options].map(o => o.textContent + (o.disabled ? "!" : "")), [...document.querySelectorAll(".form .setting")].map(r => r.dataset.key), document.querySelector(".start-lacks")?.textContent ?? null]`),
        ["Exactthis file's one mode", "Every weight is computed for every token: nothing is left out.", "Memory", ["low", "medium", "high*", "xhigh"],
            ["Auto: 128k tokens", "32k tokens", "48k tokens", "64k tokens", "96k tokens", "128k tokens", ...["256k", "512k", "1024k"].map(k => `${k} tokens (partly in RAM)`)], ["vision"], null]);
    assert.deepStrictEqual(await lies(), [["Model, draft model 12.2 GB", "Context 1.6 GB", "Other programs 1.1 GB"], "Fits this card: all of it lies in VRAM. 0.6 GB of the card's 16 GB stay free.", 1]);
    assert.strictEqual(await page.run(`document.querySelector(".mode-left")?.textContent ?? ""`), "Left out for this mode: Stale steps leave from (Qwen3.8-Flash-Next and Qwen4-35B-A3B only).");
    await silent("the Start page", ".choose");
    await shot("glimmer-start");
    // The Settings: what it takes, with no fold of other models' settings, and its own switches alone.
    await go("Settings");
    await page.until(`document.querySelector(".settings-screen")`, "the Settings");
    assert.deepStrictEqual(await page.run(`[!!document.querySelector(".others"), [...document.querySelectorAll(".setting[data-key]")].map(r => r.dataset.key).filter(k => !["look", "asks", "updates", "mcp"].includes(k)).sort(), [...${field("switch-name")}.options].map(o => o.value)]`),
        [false, TAKEN.filter(key => key !== "savedGb").sort(), ["KEYHOLE_PARK", "KEYHOLE_SAMPLING"]]); // the room for kept chats shows once they are kept
    assert.strictEqual(await page.run(`${field("faster")}.checked`), true);
    assert.deepStrictEqual(await page.run(`["head", "faster", "vision"].map(key => document.getElementById("says-" + key).textContent.slice(0, 60))`), ["The model's draft model, a small one of its own, guesses the", "Long prompts are read up to 2.9 times as fast. On AMD's RX 7", "The model sees pictures through its vision file, which is re"]);
    assert.deepStrictEqual(await page.run(`[${field("spareGb")}.value, ${field("spareGb")}.placeholder, ${field("saved-note")}.textContent]`), ["", "auto", "100,000 tokens \u2248 1.5 GB on the drive."]);
    await silent("the Settings", ".settings-screen");
    await shot("glimmer-settings");
    // The Benchmark tab: the Start page's file, measured with the scripted engine; no map and no picks, and one sentence where the others have their tune.
    await go("Benchmark");
    await page.until(`${field("benchmark-file")}?.value === "${WORD}"`, "its file on the Benchmark tab");
    const tab = `[...document.querySelectorAll(".benchmark-map, .benchmark-tiers, .benchmark-tune .btn, .benchmark-tune .benchmark-rows")].filter(e => e.getClientRects().length).length, ${field("tune-words")}.textContent`;
    assert.deepStrictEqual(await page.run(`[${tab}, [...document.querySelectorAll(".benchmark-shares")].map(b => b.textContent)]`), [0, "Nothing to tune for this model: its kernels are the same on every card.", ["The model's blocksVRAM \u2013\u2003RAM \u2013", "Writing, ms a passmodel \u2013\u2003drafts \u2013\u2003sampling \u2013"]]);
    await silent("the Benchmark tab");
    await new Promise(resolve => setTimeout(resolve, 600)); // a click in the button's first half second is not taken
    await page.run(`${field("benchmark-go")}.click()`);
    await page.until(`${field("benchmark-doing")}.textContent === "done"`, "the measurement's end", 1200);
    assert.deepStrictEqual(await page.run(`[${tab}, [...document.querySelectorAll(".benchmark-shares")].map(b => b.textContent), [...document.querySelectorAll(".benchmark-figure b")].map(b => b.textContent), ${field("benchmark-note")}.innerText.split("\\n").filter(Boolean),
        [...document.querySelectorAll(".benchmark-runs tbody tr")].filter(r => !r.hidden).map(r => r.textContent), [...document.querySelectorAll(".benchmark-others tbody th")].map(h => h.textContent).filter(name => name !== "RX 7900 GRE")]`), [0, "Nothing to tune for this model: its kernels are the same on every card.",
        ["The model's blocksVRAM 52\u2003RAM 0", "Writing, ms a passmodel 29.8\u2003drafts 7.3\u2003sampling 0.0"], ["125.1", "380", "355", "4.64"], ["Limit: the GPU.", "647 passes of 37.1 ms."], ["ms a token8.02.62.8", "Load, s6.86.86.8"], ["RX 9070 XT", "RX 9070", "This PC", "RX 6900 XT", "RX 6800 XT", "Radeon 780M", "Vega Frontier Edition"]]); // beside the reference PC's card, unless this PC has its parts
    await silent("the Benchmark tab with a measurement");
    await shot("glimmer-benchmark");
    // The Models screen: its tab, which leads a card of 16 GB to the larger file, its draft model and its vision file, its files with the VRAM they take, and the panel, with how far each is from the 8-bit file.
    await go("Models");
    await page.until(`${field("family-muse-glimmer")}`, "the Models");
    await page.run(`${field("family-muse-glimmer")}.click()`);
    await page.until(`document.querySelector(".file-panel")?.dataset.panel === ${JSON.stringify(file.id)}`, "its panel");
    assert.deepStrictEqual(await picked(), [[["Best for this PC", "GSQ-RCO-IQ3_XXS", "13 GB · all of it in VRAM · on this PC"], ["Fastest here", "GSQ-RCO-IQ2_XS", "11 GB · all of it in VRAM · on this PC"],
        ["Larger, slower here", "INT4-Q4_K", "16 GB · 2.8 GB of it in RAM"]], "GSQ-RCO-IQ3_XXS: the largest file that lies whole in this card's VRAM beside a context of 131,072.",
        [["GSQ-RCO-IQ3_XXSbest hereFor a card of 16 GB, which holds all of it", "13 GB", "KL 0.0995", "13.9 of 16 GB+ 3.3 GB RAM", "here"], ["GSQ-RCO-IQ2_XSfastestFor cards of 12 and 8 GB: less of it lies in RAM", "11 GB", "KL 0.2307", "13.8 of 16 GB+ 3.3 GB RAM", "here"],
            ["INT4-Q4_KMeta's own in 4 bits, for a card of 20 or 24 GB", "16 GB", "KL 0.0430", "14.1 of 16 GB+ 6.1 GB RAM", "Download"], ["UD-Q5_K_MFor a card of 24 GB", "19 GB", "KL 0.0036", "14.1 of 16 GB+ 9.1 GB RAM", "Download"],
            ["Q8_0For a card of 32 GB: the nearest to the model as Meta released it", "30 GB", "the 8-bit file", "needs 1 GB more RAM", "Download"]]]);
    assert.deepStrictEqual(await page.run(`[document.querySelector(".family[aria-pressed=true]").firstChild.textContent, [...document.querySelectorAll(".part")].map(p => p.textContent), [...document.querySelectorAll(".mfiles th[scope=col]")].map(h => h.textContent),
        [...document.querySelectorAll(".panel-fit > *")].map(l => l.textContent).filter(Boolean), [...document.querySelectorAll(".panel-facts dt")].map(t => t.textContent)]`),
        ["Muse Glimmer 1.5", ["the draft model1.9 GBhere", "the vision file2.1 GBhere"], ["File", "Size", "From 8-bit", "VRAM on this PC", "State"],
            ["Fits this PC.", "A chat slows down faster past 128k tokens.", "VRAM at 262,144 tokens13.9 of 16 GB", "Of it for the context1.7 GB", "RAM for the context3.3 GB", "Longest context in VRAM131,072", "Longest, partly in RAM1,048,576"], ["Size on disk", "From the 8-bit file", "Packing", "Start word", "From"]]);
    assert.match(await page.run(`document.querySelector(".models-pc").textContent`), /, 1\.1 GB of it held by other programs;/); // as the Start page's bar has it
    await silent("its files", ".files-split");
    await shot("glimmer-models");
    // Started: the engine is given the command above and none of the settings left out.
    await go("Engine");
    await page.until(`${field("start")} && !${field("start")}.disabled && ${field("file")}.value === ${JSON.stringify(file.id)}`, "Start");
    await page.run(`${field("start")}.click()`);
    await page.until(`document.querySelector(".screen").hidden && document.querySelector(".top-state .state").textContent === "Ready"`, "the chat, the engine ready");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".run-model").textContent, document.querySelector(".run-file").textContent, document.querySelector(".run-mode").textContent, [...document.querySelectorAll(".run-pill")].map(p => p.textContent)]`),
        ["Muse Glimmer 1.5", "GSQ-RCO-IQ3_XXS", "Exact", ["high effort", "draft model", "vision"]]);
    assert.deepStrictEqual(await page.run(`(b => [b.classList.contains("off"), b.title])(document.querySelector("[aria-label='Add a picture']"))`), [false, "Add a picture (or paste one, or drop it on the window)"]);
    await silent("the side bar", ".side");
    await shot("glimmer-chat");
    const [begun] = box.starts(), given = begun.args.map(a => a.replaceAll("\\", "/")), here = x => path.join(models, x.folder, x.shards[0].name).replaceAll("\\", "/"), KEYS = ["KEYHOLE_CTX", "KEYHOLE_MODELS", "KEYHOLE_PARK", "KEYHOLE_PORT", "KEYHOLE_READ16", "KEYHOLE_SAMPLING", "KEYHOLE_SAVED", "KEYHOLE_SAVED_GB", "KEYHOLE_STOP", "KEYHOLE_TIMES", "KEYHOLE_TURNS"];
    assert.strictEqual(given.join(" "), `${here(file)} --ctx 131072 --head ${here(draft)} --vision ${here(eyes)} --port ${box.port} --ctx 131072`);
    assert.deepStrictEqual([Object.keys(begun.env).sort(), ["mode", "effort", "effortFor", "context"].map(key => settings.get()[key])], [KEYS, [WORD, "medium", "", 0]]);
    // The running engine: its figures, what it holds and the session's table, without a word of experts.
    await go("Engine");
    await page.until(`document.querySelector("[data-part=session] table")`, "the session's table");
    const fact = name => `[...document.querySelectorAll(".fact")].find(f => f.querySelector("dt").textContent === "${name}")?.querySelector("dd").textContent ?? null`;
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll("[data-part=session] th")].map(h => h.textContent), [...document.querySelectorAll("[data-part=session] tbody tr:first-child td")].length, [...document.querySelectorAll(".kpi")].map(k => [...k.children].map(c => c.textContent)).slice(2), ${fact("Memory")}, ${fact("Picks by tier")}]`),
        [["Context", "Requests", "Tokens", "tok/s"], 4, [["Tokens a pass", "4.00", "60% of drafts kept"], ["Context held", "5%", "5,900 of 131,072 tokens"]], "all 52 blocks in VRAM, the draft model with them, keys and values for 131,072 positions; loaded in 8.7 s", null]);
    await silent("the running engine");
    await shot("glimmer-engine");
    // Its own medium, chosen here, is medium at the next start, and stays so once the app is opened again. Other programs have taken so much of the card meanwhile that the model no longer lies there
    // whole: they are counted at the start itself, and auto is the shortest context.
    others = 3.5e9;
    await page.click("Restart with other choices");
    await page.run(`${field("effort-medium")}.click()`);
    await page.until(`${field("effort-medium")}.getAttribute("aria-pressed") === "true"`, "medium pressed");
    await page.run(`${field("start")}.click()`);
    await page.until(`document.querySelector(".top-state .state").textContent === "Ready" && /medium/.test(document.querySelector(".running-chip").textContent)`, "the start with medium");
    assert.deepStrictEqual([...["effort", "effortFor", "context"].map(key => store(box.settings).get()[key]), box.starts().at(-1).args.slice(1, 3)], ["medium", WORD, 0, ["--ctx", "32768"]]);
    // A start with a context longer than the card holds, and one with Faster reading switched off: both are given as chosen, and the running engine says what lies where, in its facts and beside its memory, and how it reads.
    process.env.FAKE_LOG = long.log;
    await go("Engine");
    await page.click("Restart with other choices");
    await pick("context", 262144);
    await page.run(`${field("start")}.click()`);
    await page.until(`document.querySelector(".top-state .state").textContent === "Ready" && /256k/.test(document.querySelector(".running-chip").textContent)`, "the start with a long context");
    assert.deepStrictEqual([box.starts().at(-1).args.slice(1, 3), box.starts().at(-1).env.KEYHOLE_READ16, begun.env.KEYHOLE_READ16], [["--ctx", "262144"], "1", "1"]);
    await go("Engine");
    await page.until(`document.querySelector("[data-part=session] table")`, "its session's table");
    assert.deepStrictEqual(await page.run(`[${fact("Memory")}, ${fact("Mode")}, /Exact/.test(document.querySelector(".running-chip").textContent)]`), ["all 52 blocks in VRAM, the draft model with them, keys and values for 262,144 positions, all but the last 155,648 in RAM; loaded in 8.7 s",
        `${file.id}, exact, faster reading (${WORD}), effort medium, a context of 262,144`, true]);
    // Beside Windows' counts of the engine's memory, which a scripted session has none of: what VRAM and RAM hold, on the Engine screen and in the side bar, of a load that the card holds whole, of a long context and of a card with less room.
    const beside = line => page.run(`import("/ui/memory.js").then(({ memoryRows, hardwareTiles }) => { const part = { engine: 13, others: 1, total: 16, live: true }, m = { experts: null, whole: ${JSON.stringify(loadOf([line]))}, vram: part, ram: part };
        return [memoryRows(m, true), hardwareTiles(m, null)].map(nodes => nodes.flatMap(n => [...n.querySelectorAll(".mem-under, .tile-under")].map(w => w.textContent))); })`);
    assert.deepStrictEqual(await Promise.all([LOADED, LONG, MOVED].map(beside)), [[["the whole model, its draft model and the keys of 131,072 positions", "next to nothing of the model"], ["the whole model", "none of the model"]],
        [["the whole model, its draft model and the keys of the last 155,648 positions", "the keys of all 262,144 positions"], ["the whole model", "the whole context"]],
        [["47 of 52 blocks, its draft model and the keys of the last 155,648 positions", "5 of 52 blocks and the keys of all 262,144 positions"], ["47 of 52 blocks", "5 of 52 blocks"]]]);
    await silent("the running engine with a long context");
    await shot("glimmer-engine-long");
    if (page.errors.length) throw new Error("the page's errors:\n" + [...new Set(page.errors)].join("\n"));

    // Cards with less room: how much of the model lies in RAM and that it costs speed is said before the start; the file with less of it there is named, and the Models screen leads to it.
    const card = async (gib, theirs) => {
        page.close();
        host.quit();
        await host.ended;
        process.env.FAKE_GPU = JSON.stringify({ name: "A card", bytes: gib * GIB, budget: gib * GIB, integrated: false, simd: "avx2" });
        settings.set({ mode: WORD, context: 0 });
        others = theirs;
        await opened(path.join(box.home, `card-${gib}`));
        await page.until(`document.querySelector(".sp-others") && document.querySelector(".spread-source .fit.warm")`, `the figures of a card of ${gib} GB`);
        return page.run(`[document.querySelector(".spread-source").textContent, ${field("context")}.selectedOptions[0].textContent, [...${field("context")}.options].filter(o => !o.disabled).length - 1, ${field("better")}?.textContent ?? ""]`);
    };
    const led = "GSQ-RCO-IQ2_XS is the file for this PC: less of it lies in RAM. See Models";
    assert.deepStrictEqual(await card(12, 1.2e9), ["Fits this PC with 2.4 GB of the model in RAM. Each GB there slows replies down.", "Auto: 32k tokens", 7, led]);
    await shot("glimmer-start-small-card-large-file");
    await pick("file", small.id);
    await page.until(`/1\\.0 GB of the model/.test(document.querySelector(".spread-source").textContent)`, "the smaller file");
    assert.deepStrictEqual([await lies(), await page.run(`!!${field("better")}`)], [[["Model in VRAM 9.7 GB", "Context 0.4 GB", "Other programs 1.1 GB", "Model in RAM 1.0 GB"], "Fits this PC with 1.0 GB of the model in RAM. Each GB there slows replies down.", 2], false]);
    await silent("a card with less room", ".choose");
    await shot("glimmer-start-small-card");
    await pick("context", 131072);
    await page.until(`document.querySelector(".sp-old")`, "the context's part in RAM too");
    assert.deepStrictEqual(await lies(), [["Model in VRAM 9.7 GB", "Context in VRAM 0.5 GB", "Other programs 1.1 GB", "Model in RAM 1.0 GB", "Context in RAM 1.6 GB"], "Fits this PC with 1.0 GB of the model in RAM. Each GB there slows replies down.", 2]);
    await pick("file", "Qwen4-35B-A3B-UD-IQ4_XS");
    await page.until(`!document.querySelector(".sp-old")`, "another model on that card");
    await go("Models");
    await page.run(`${field("family-muse-glimmer")}.click()`);
    await page.until(`document.querySelectorAll(".model-pick").length === 2 && /Muse/.test(document.querySelector(".pick-name").textContent)`, "its picks on that card");
    assert.deepStrictEqual(await picked(), [[["Best for this PC, fastest here", "GSQ-RCO-IQ2_XS", "11 GB · 1.0 GB of it in RAM · on this PC"], ["Larger, slower here", "GSQ-RCO-IQ3_XXS", "13 GB · 2.4 GB of it in RAM · on this PC"]], "GSQ-RCO-IQ2_XS: the least of it lies in RAM here, and each GB there slows replies down.",
        [["GSQ-RCO-IQ3_XXSFor a card of 16 GB, which holds all of it", "13 GB", "KL 0.0995", "10.1 of 12 GB+ 2.4 GB RAM", "here"], ["GSQ-RCO-IQ2_XSbest herefastestFor cards of 12 and 8 GB: less of it lies in RAM", "11 GB", "KL 0.2307", "10.1 of 12 GB+ 1.0 GB RAM", "here"],
            ["INT4-Q4_KMeta's own in 4 bits, for a card of 20 or 24 GB", "16 GB", "KL 0.0430", "10.0 of 12 GB+ 6.9 GB RAM", "Download"], ["UD-Q5_K_MFor a card of 24 GB", "19 GB", "KL 0.0036", "10.1 of 12 GB+ 9.8 GB RAM", "Download"],
            ["Q8_0For a card of 32 GB: the nearest to the model as Meta released it", "30 GB", "the 8-bit file", "needs 5 GB more RAM", "Download"]]]);
    await silent("its files on that card", ".files-split");
    await shot("glimmer-models-small-card");
    // A card with no room for it at all, and one whose room other programs hold.
    assert.deepStrictEqual(await card(4, 1.2e9), ["Too large for this card: it needs 2 GB more VRAM. ", "Auto: 32k tokens", 1, ""]);
    await go("Models");
    await page.run(`${field("family-muse-glimmer")}.click()`);
    await page.until(`${field("picks-none")}`, "that none loads");
    assert.deepStrictEqual((await picked()).slice(0, 2), [[], "No file of this model loads on this PC: the one that needs the least lacks 2 GB of VRAM."]);
    assert.deepStrictEqual((await card(16, 13e9)).slice(0, 2), ["Other programs hold 12.1 GB of the card now: close some first, or the start finds no room. ", "Auto: 32k tokens"]);
    await shot("glimmer-start-crowded-card");
    if (page.errors.length) throw new Error("the page's errors:\n" + [...new Set(page.errors)].join("\n"));
    console.log("ok: Muse Glimmer's files, their command lines in the app and in chat.sh without a flag or setting of the other models', their fit by card and RAM and beside other programs, the picks, its efforts, its log, and its screens without a word of experts");
} finally {
    page?.close();
    host?.quit();
    await host?.ended;
    process.chdir(path.dirname(box.home));
    await removed(box.home);
}
process.exit(0);
