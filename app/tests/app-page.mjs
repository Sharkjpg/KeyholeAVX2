// The check of the Keyhole app's screens (app/web/screens and the bars around them) in a real browser without a
// window: this PC's Edge or Chrome, headless (browser.mjs), with the real host in app mode over a scratch copy of the
// launch scripts and the scripted engine in the engine's place (app/tests/scratch.mjs). No model, no outside request.
//
//   node app/tests/app-page.mjs [--shots DIR]     with --shots, pictures of each screen in both looks go to DIR
import assert from "node:assert";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import "./pc32.mjs";
import { REFERENCE } from "../bench.mjs";
import { PASTE } from "../web/issue.js";
import { WINDOWS } from "../common.mjs";
import { ramMost } from "../fit.mjs";
import { start } from "../host/start.mjs";
import { LATEST } from "../host/updates.mjs";
import { ITEMS } from "../models/catalog.mjs";
import { store } from "../settings.mjs";
import { gitBash } from "../tools/run.mjs";
import { open } from "./browser.mjs";
import { MODEL_FILES, removed, scratch, sparse } from "./scratch.mjs";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const shots = process.argv.includes("--shots") ? path.resolve(process.argv[process.argv.indexOf("--shots") + 1]) : "";
const box = await scratch("keyhole-app-page-");
process.env.FAKE_LOAD_MS = "2500"; // long enough to see the shelf fill

/** In the page: each text's contrast with the ground it stands on (the nearest one that is not see-through), as WCAG counts it. */
const contrast = selectors => `(() => {
    const light = c => { const [r, g, b] = c.map(v => (v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const parts = s => { const n = s.match(/[\\d.]+/g).map(Number); return n.length > 3 ? n : [...n, 1]; };
    const ground = node => { for (; node; node = node.parentElement) { const c = parts(getComputedStyle(node).backgroundColor); if (c[3] > 0.99) return c; } return [255, 255, 255, 1]; };
    return ${JSON.stringify(selectors)}.flatMap(selector => [...document.querySelectorAll(selector)].filter(n => n.getClientRects().length).slice(0, 3).map(node => {
        const [a, b] = [light(parts(getComputedStyle(node).color)), light(ground(node))].sort((x, y) => y - x), ratio = (a + 0.05) / (b + 0.05);
        return ratio >= 4.5 ? "" : selector + ": " + ratio.toFixed(2);
    })).filter(Boolean);
})()`;
const START = [".screen h1", ".lede", ".screen h2", ".field-row > span", "[data-name=file]", ".file-facts .muted", ".fit", ".tag", ".mode-one > b", ".mode-one .faint", ".mode-says", ".segments button", ".hint-line",
    ".path", ".spread-legend", ".spread-legend b", ".spread-source", ".spread-source .fit", ".go-words", ".btn.primary", ".pc-sum", ".pc-sum .link", ".setting-name", ".unit", ".all-settings", ".all-settings .link", ".place", ".top-state .state"];
const NONE = [".screen h1", ".screen h2", ".card .muted", ".path", ".btn.primary", ".pc-sum", ".pc-sum .link", ".place", ".top-state .state"];
const SETTINGS = [".screen h1", ".lede", ".screen h2", ".setting-name", ".setting-label", ".setting-says", ".setting-about", ".setting-about .more", ".next-start", ".setting-was", ".setting-was .reset", ".setting select", ".setting .switch span", ".unit", ".setting .path",
    ".settings-count", ".settings-for", ".settings-for b", ".settings-find input", ".fold-name", ".fold-note", "mark", ".btn"];
const TAB = [".benchmark .lede", ".benchmark h2", ".benchmark .card-note", ".benchmark-pick select", "[data-name=benchmark-go]", ".benchmark-figure > span", ".benchmark-figure b", ".benchmark-figure b + span", ".benchmark-figure small", ".benchmark-scale span", ".benchmark-tiers span", ".benchmark-tiers b",
    ".benchmark-shares span:not(:empty)", ".benchmark-note p", ".benchmark-runs th", ".benchmark-runs td:not(:empty)", ".benchmark-share .btn:not([aria-disabled], :disabled)", ".benchmark-tune .btn:not([aria-disabled], :disabled)", ".benchmark-rows > div span", ".benchmark-words", ".benchmark-others th", ".benchmark-others td"];
const SIDE = [".side h2", ".side .panel-state", ".side .run-model", ".side .run-mode", ".side .run-file", ".side .stat b", ".side .stat span", ".side .run-pill", ".side .speed .big", ".side .legend", ".side .tile-head", ".side .tile-under", ".side .picks-words", ".side .pc-line"];
/** The Start card's experts' row: its legend's three counts, VRAM, RAM and the drive, each with its words. */
const SPREAD = `[...document.querySelectorAll("[data-name=spread] [data-tier]")].map(s => s.textContent)`;
const SPREAD_OK = t => [/^VRAM [\d,]+( · [\d,]+ at \d+k full)?$/, /^RAM [\d,]+( · \d+ GB (locked|not locked))?$/, /^Drive [\d,]+( · .+)?$/].map((rule, i) => rule.test(t[i]));
const PLACES = `[...document.querySelectorAll(".place")].map(b => b.querySelector(".place-name").textContent)`;
/** The Start page's list of the files on this PC: each model's name and its files there, in the list's order. */
const LISTED = `[...document.querySelectorAll("[data-name=file] optgroup")].map(g => [g.label, [...g.querySelectorAll("option")].map(o => o.value)])`;
/** The chosen file's modes as the Start page offers them: each one's name, whether it is chosen, and what it does. */
/** The chosen file's modes as the Start card offers them: each one's name, whether it is chosen, and whether the line
 *  under them says what the chosen one does; a file of one mode has its name alone, chosen. */
const MODES = `(() => { const pick = document.querySelector("[data-name=mode]"), says = pick.querySelector(".mode-says").textContent.length > 20, one = pick.querySelector(".mode-one > b");
    return one ? [[one.textContent, true, says]] : [...pick.querySelectorAll(".segments button")].map(b => [b.firstChild.textContent, b.getAttribute("aria-pressed") === "true", says]); })()`;
const field = name => `document.querySelector('[data-name=${name}]')`;
const clickText = (selector, words) => `[...document.querySelectorAll(${JSON.stringify(selector)})].find(b => b.textContent.startsWith(${JSON.stringify(words)})).click()`;
/** "look again" under the Start page's or the Models screen's summary of this PC, once a look under way (the link says
 *  "looking…" until it ends: a change of the models' folder or a click before starts one) has ended. */
const lookAgain = async () => {
    await page.until(`[...document.querySelectorAll(".pc-sum .link")].some(b => b.textContent.startsWith("look again"))`, "the link to look again");
    await page.run(clickText(".pc-sum .link", "look again"));
};

process.chdir(box.work);
// The SHA-256 the host keeps of files whose release it must know (app/models/download.mjs, beside the settings), seeded
// with the drafting head's earlier release for the head's file at its size and this time of writing: section 7 puts
// such a file in place.
const HEAD_TIME = 1764547200; // 2025-12-01, in seconds
fs.writeFileSync(path.join(path.dirname(box.settings), "sums.json"), JSON.stringify({ [path.join(box.home, "models", "Qwen4-35B-A3B-GGUF", "mtp-Qwen4-35B-A3B-Q8_0.gguf")]:
    { stamp: `2006805984 ${HEAD_TIME * 1000}`, sha256: "397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89" } }));
// GitHub, faked (host/updates.mjs): the launch's one question is answered late, when section 8b lets it; every question is kept.
const github = { asked: [] };
const answered = new Promise(resolve => (github.answer = resolve));
const fetch = async (url, init) => {
    github.asked.push([url, init?.headers]);
    await answered;
    const r = { tag_name: "v9.9.9", draft: false, prerelease: false, html_url: "https://github.com/iTroy0/Keyhole/releases/tag/v9.9.9",
        body: "## Faster replies\n\n- **Writing** is quicker.\n- See [the notes](https://github.com/iTroy0/Keyhole). <img src=x onerror=\"document.title='owned'\">\n\n```bash\nnpm test\n```",
        assets: [{ name: "Keyhole-9.9.9-linux-x64.tar.gz", browser_download_url: "https://github.com/iTroy0/Keyhole/releases/download/v9.9.9/Keyhole-9.9.9-linux-x64.tar.gz", size: 10 }] };
    return new Response(JSON.stringify(WINDOWS ? r : [r]), { status: 200 });
};
// This PC's network adapters as the app reads them (app/engine/lan.mjs), scratch ones: a home network's cable, Hyper-V's
// switch for WSL and a VPN's tunnel, so that the pictures show the addresses other devices are let in at, and not.
const nic = (address, mac) => ({ address, netmask: "255.255.255.0", family: "IPv4", mac, internal: false, cidr: `${address}/24` });
let wireless = false; // the cable pulled, and this PC in the network by its wireless card
const nics = () => ({ ...(wireless ? { "Wi-Fi": [nic("192.168.1.77", "9c:6b:00:01:02:04")] } : { Ethernet: [nic("192.168.1.23", "9c:6b:00:01:02:03")] }), "vEthernet (WSL (Hyper-V firewall))": [nic("172.24.32.1", "00:15:5d:01:02:03")],
    Tailscale: [nic("100.101.102.103", "00:00:00:00:00:00")] });
// The app's last run, as one that did not close leaves it (app/logs.mjs, `lastRun`): its log kept under results/cache/logs.
// What the page opens on this PC is noted here, in place of Explorer.
const crashLog = path.join(box.repo, "results", "cache", "logs", "app-2026-12-18-120000.log"), shownLogs = [];
fs.mkdirSync(path.dirname(crashLog), { recursive: true });
fs.writeFileSync(crashLog, "app: the host ends on a failure that nothing caught\n");
const host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: true,
    claudeConfig: path.join(box.home, "claude.json"), app: { repo: box.repo, bash: gitBash(), settings: store(box.settings), engine: box.engine, fetch, nics, others: async () => 840e6, every: { networks: 300, saved: 5000 },
        crashed: { since: Date.now() - 3600e3, log: crashLog }, shows: (target, file) => shownLogs.push([target, file]) } }); // no Claude Code configuration: no MCP server to choose
const page = await open(host.url + "/", box.home, { width: 1240, height: 900 });
const shot = async name => { if (shots) await page.shot(path.join(shots, name + ".png")); };
const look = async which => { await page.run(`document.documentElement.dataset.theme = "${which}"`); await sleep(350); };
const pick = (name, value) => page.run(`(() => { const b = document.querySelector('[data-name=${name}] [data-name="${name}-${value}"]'); if (b) return b.click(); const n = ${field(name)}; n.value = "${value}"; n.dispatchEvent(new Event("change")); })()`); // a card's choice (clicked, as by a person), a list's, or a number typed
const CHOSEN = `document.querySelector("[data-name=mode] [aria-pressed=true]")`, CHOSEN_WORD = `${CHOSEN}?.dataset.name.slice(5)`; // the mode chosen, of two or more
const asHost = (route, body) => page.run(`fetch(${JSON.stringify(route)}, { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: ${JSON.stringify(JSON.stringify(body))} }).then(r => r.status)`);
try {
    if (shots) fs.mkdirSync(shots, { recursive: true });

    // 1. No engine runs and no model file is on this PC: the Start page is what the window shows, its place in the left
    // bar marked, the right bar folded away and the top bar saying so; in place of the choices, "No models detected" and
    // a way to the Models screen, with the card of a model of one's own under it; this PC in one line; no opening
    // sentence and no Start of the catalog's. Of what is not fine, only the model files are checked: the rest (RAM, the GPU)
    // is this PC's own, and a CI runner's 16 GB of RAM is not fine where a PC of 32 GB is.
    await page.until(`document.querySelector(".screen:not([hidden]) h1")?.textContent === "Start the engine" && ${field("go-models")}`, "the Start page");
    await page.until(`/^This PC: \\d+ of \\d+ fine/.test(document.querySelector(".pc-sum")?.textContent ?? "")`, "the look at this PC");
    // 0. The app's last run ended without closing: the Start page says so at its top, with where its log is kept, Open the
    // log (which opens that file on this PC) and Dismiss, which puts the notice away.
    assert.match(await page.run(`${field("crashed")}.textContent`), /^Keyhole ended last time without closing \(it had started .+\)\. Its log is kept as results[\\/]cache[\\/]logs[\\/]app-2026-12-18-120000\.log\. Open the log Dismiss$/);
    assert.deepStrictEqual(await page.run(contrast(['[data-name="crashed"]', '[data-name="crashed"] .link', '[data-name="crashed"] code'])), []);
    await shot("0-start-crashed-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(['[data-name="crashed"]', '[data-name="crashed"] .link', '[data-name="crashed"] code'])), []);
    await shot("0b-start-crashed-light");
    await look("dark");
    await page.run(`${field("open-last-log")}.click()`);
    await page.until(`true`, "a moment");
    for (let i = 0; i < 40 && !shownLogs.length; i++) await sleep(50);
    assert.deepStrictEqual(shownLogs, [[crashLog, true]]);
    await page.run(`${field("crash-seen")}.click()`);
    await page.until(`!${field("crashed")}`, "the notice put away");
    assert.deepStrictEqual(await page.run(`[${PLACES}, document.querySelector(".place[aria-current=page]").textContent, document.querySelector(".top-state .state").textContent, document.querySelector(".top-state .lamp").className,
        document.body.classList.contains("no-side"), getComputedStyle(document.querySelector(".side")).display, [...document.querySelectorAll(".screen h2")].map(h => h.textContent), ${field("go-models")}.textContent,
        !!${field("start")}, !!${field("file")}, document.querySelectorAll(".screen-head .lede").length, document.querySelector(".pc-sum").textContent.replace(/\\d+ of \\d+/, "N of M").replace(/not fine: [^·]*·/, m => m.includes("the model files") ? "not fine: the model files ·" : m)]`),
        [["Chat", "Engine", "Models", "Benchmark", "Settings"], "Engine", "Not running", "lamp idle", true, "none", ["No models detected"], "Go to Models", false, false, 0, "This PC: N of M fine; not fine: the model files · look again"]);
    assert.deepStrictEqual(await page.run(contrast(NONE)), []);
    await shot("1-start-none-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(NONE)), []);
    await look("dark");
    await page.run(`${field("go-models")}.click()`);
    await page.until(`document.querySelector(".place[aria-current=page]")?.textContent === "Models" && document.querySelector(".screen h1")?.textContent === "Models"`, "the Models screen from the Start page");
    await page.run(clickText(".place", "Engine"));
    await page.until(`document.querySelector(".place[aria-current=page]")?.textContent === "Engine" && !!document.querySelector(".pc-sum .link")`, "the Start page again");

    // The model files put in place (sparse files of their real sizes: no disk is taken) and their folder named in the
    // settings: a second look finds nothing that is not fine, and the summary is one line. The Start page then lists the
    // files on this PC under their models' names, in the catalog's order; the chosen one (the default mode's file) with
    // its size and packing under it, and its modes, each with what it does; no speed estimate; the shelf in the records'
    // figures for the default mode at the default context; one sentence of what the engine does with the file on this
    // PC; and beside them what this start needs: the effort, the context, the RAM, the folder, a way to all the settings.
    const models = path.join(box.home, "models"), ud = path.join(models, "Qwen4-35B-A3B-UD-GGUF");
    sparse(models, MODEL_FILES);
    assert.strictEqual(await asHost("/api/app/settings", { set: { models } }), 200);
    await lookAgain();
    await page.until(`((t) => /^This PC: \\d+ of \\d+ fine(; not fine: [^·]*)? · look again$/.test(t) && !/the model('s file| files)/.test(t))(document.querySelector(".pc-sum")?.textContent ?? "")`, "a look with every file there");
    await page.until(`${field("file")} && ${field("start")}`, "the files on this PC");
    // The default mode is UD-IQ4_XS's (app/settings.mjs), its one mode said with no choice to make; the context "auto",
    // this file's longest exact one on this PC, until a context is chosen (app.mjs: nothing is settled before a start).
    assert.deepStrictEqual(await page.run(`[${LISTED}, ${field("file")}.value, ${MODES}, document.querySelectorAll("[data-name=mode] input").length, document.querySelector(".file-facts .muted").textContent, document.querySelector(".segments [aria-pressed=true]").textContent,
        /tok\\/s/.test(document.querySelector(".choose").textContent), /^Auto: \\d+k tokens$/.test(document.querySelector("[data-name=context]").selectedOptions[0]?.textContent ?? "")]`),
        [[["Qwen4-35B-A3B", ["Qwen4-35B-A3B-UD-IQ4_XS"]], ["Qwen3.8-Flash-Next", ["Qwen3.8-Flash-Next-IQ4_NL"]]], "Qwen4-35B-A3B-UD-IQ4_XS",
            [["Exact", true, true]], 0, "32 GB · experts IQ4_XS and Q4_K, the rest Q8_0, Q6_K and Q5_K", "high", false, true]);
    // The experts' row's word on the drive by this PC's defaults (app/fit.mjs), and the two tags of the records where it has them.
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".spread-source .fit")].every(m => /^(Fits this PC: no token reads the drive\\. |Reads up to \\d+ GB from the drive\\. |Needs \\d+ GB more RAM to load\\. )$/.test(m.textContent)), [...document.querySelectorAll(".file-facts .tag.good")].every(t => /^(fastest|nearest the 8-bit file)$/.test(t.textContent))]`), [true, true]);
    assert.deepStrictEqual(SPREAD_OK(await page.run(SPREAD)), [true, true, true]);
    // The experts' row and the Models screen's panel of the same file say the same count: one reckoning (app/fit.mjs).
    const atStart = /^VRAM ([\d,]+)/.exec((await page.run(SPREAD))[0])?.[1];
    await page.run(clickText(".place", "Models"));
    await page.until(`document.querySelector("[data-panel='Qwen4-35B-A3B-UD-IQ4_XS'] .panel-fit")`, "the file's panel");
    assert.strictEqual(await page.run(`[...document.querySelectorAll(".panel-fit .line")].find(l => l.firstChild.textContent === "Experts in VRAM").lastChild.textContent.split(" of ")[0]`), atStart);
    await page.run(clickText(".place", "Engine"));
    await page.until(`${field("start")}`, "the Start page again");
    // The RAM's row beside the list, its field showing this PC's figure for the file while it is "auto", then pictures and
    // the mode's LoRA adapter (Qwen4-35B-A3B's here); no other setting on the Start page, and a link to them all.
    // The figure comes once this PC is read (pc.mjs), which on Linux asks the engine for its GPU and can take 10 s.
    await page.until(`/^\\d+$/.test(${field("ramGb")}.value)`, "this PC's RAM in its field");
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".form .setting")].map(r => r.dataset.key), /^\\d+$/.test(${field("ramGb")}.value), ${field("ramGb")}.closest(".setting").querySelector(".setting-name").textContent,
        document.querySelectorAll(".screen .setting-group, .screen .settings-card").length, ${field("all-settings")}.textContent]`), [["ramGb", "vision", "lora35"], true, "RAM", 0, "All settings"]);
    // What the mode does. Faster reading is no choice of this page: the Settings have its switch.
    assert.deepStrictEqual(await page.run(`[document.querySelector(".modes-row").textContent, /Faster reading/.test(document.querySelector(".screen").textContent)]`), ["ModeExactthis file's one modeEvery expert a token picks is computed, and one on the drive is waited for: nothing is left out.", false]);
    // The RAM set by hand to less than holds the file: the row's words go by it as its counts do, and so does the RAM's note, which says nothing where the GB that this PC's own figure has to
    // spare alone is missing. The thinking is as long as its cap.
    const ownRam = +(await page.run(`${field("ramGb")}.value`)), byHand = [];
    for (const [ramGb, think] of [[8, 2048], [ownRam - 1, 0], [null, null]]) {
        assert.strictEqual(await asHost("/api/app/settings", { set: { ramGb, think } }), 200);
        await page.until(`${field("ramGb")}.value === "${ramGb ?? ownRam}"`, `${ramGb} GB of RAM`);
        byHand.push(await page.run(`[document.querySelector(".spread-source .fit").textContent.replace(/\\d+/, "N"), ${SPREAD}[2].replace(/[\\d,]+ at/, "N at"), !!${field("ram-short")}, document.querySelector(".hint-line").textContent.split(".")[0]]`));
    }
    assert.deepStrictEqual(byHand, [["Reads up to N GB from the drive. ", "Drive 0 · N at 128k full, 4 GB", true, "Thinking up to 2,048 tokens"],
        ["Fits this PC: no token reads the drive. ", "Drive 0", false, "Thinking up to 32,768 tokens"], ["Fits this PC: no token reads the drive. ", "Drive 0", false, "Thinking up to 16,384 tokens"]]);
    // OpenCode's settings are the host's to change once an engine runs: before, the card says so and looks for nothing.
    await page.run(`${field("connect-opencode")}.click()`);
    await sleep(300);
    assert.deepStrictEqual(await page.run(`[${field("opencode-later")}?.textContent, document.querySelectorAll(".connect-card .notice").length]`), ["The button for it and the lines are here once the engine runs.", 0]);
    await page.run(`${field("connect-vscode")}.click()`);
    // Before the first start (no load kept): one sentence of what the engine does with the chosen file on this PC.
    assert.match(await page.run(`[...document.querySelectorAll(".screen-head .lede")].map(l => l.textContent).join("|")`),
        /^Qwen4-35B-A3B-UD-IQ4_XS is 32 GB( and this PC's card holds \d+ GB)?: the engine keeps the experts it uses most in VRAM, (more in RAM, and reads the rest from the drive when a token picks them|the others in RAM, so no token reads the drive)\.$/);
    // Its start would go without the drafting head and the vision file, which this PC does not have: a line says what
    // that costs, with a button that downloads them; Start stays in view.
    assert.deepStrictEqual(await page.run(`[document.querySelector(".start-lacks").textContent, ${field("get-extras")}.textContent, ${field("start")}.getBoundingClientRect().bottom <= innerHeight]`),
        ["Starts without the drafting head (replies come slower) or the vision file (the model does not see pictures). Download them, 2.9 GB", "Download them, 2.9 GB", true]);
    // Start in view without scrolling, and every text readable, in both looks.
    assert.ok(await page.run(`${field("start")}.getBoundingClientRect().bottom <= innerHeight`), "Start is in view");
    assert.deepStrictEqual(await page.run(contrast(START)), []);
    assert.deepStrictEqual(await page.run(contrast([".start-lacks", ".start-lacks .link"])), []);
    await shot("1-start-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(START)), []);
    await shot("2-start-light");
    await look("dark");
    // Another file, Flash-Next's: its two modes, each with what it does; the mode of the same name as the one chosen is kept.
    await pick("file", "Qwen3.8-Flash-Next-IQ4_NL");
    await page.until(`${field("file")}.value === "Qwen3.8-Flash-Next-IQ4_NL" && ${CHOSEN}`, "Flash-Next chosen");
    assert.deepStrictEqual(await page.run(`[${MODES}, ${CHOSEN_WORD}, document.querySelector(".file-facts .muted").textContent]`),
        [[["Never waiting", false, true], ["Exact", true, true]], "qwen-exact", "102 GB · experts IQ4_NL, the rest Q8_0 and IQ4_NL"]);
    await shot("2b-start-flash-dark");

    // 2. Another mode and context: the experts' row is the file's at that context, whichever mode, and the
    // Settings screen shows that mode's settings, the groups most used in view and those few change folded under Advanced
    // (none of them changed), and folds the other modes' settings.
    await pick("mode", "qwen-exact");
    await pick("context", 131072);
    const exactAt = await page.run(SPREAD);
    assert.deepStrictEqual(SPREAD_OK(exactAt), [true, true, true]);
    await page.run(`${field("all-settings")}.click()`);
    await page.until(`document.querySelector(".settings-screen")`, "the Settings screen");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".place[aria-current=page]").textContent, [...document.querySelectorAll(".settings-screen > .setting-cards > .setting-group h2")].map(h => h.textContent),
        [...document.querySelectorAll(".settings-screen > details.advanced .setting-group h2")].map(h => h.textContent), document.querySelector("details.advanced").open,
        document.querySelector(".settings-for b").textContent, document.querySelector(".others").open, /^\\d+ settings for other modes$/.test(document.querySelector(".others summary").textContent), /^\\d+ settings$/.test(document.querySelector(".settings-count").textContent)]`),
        ["Settings", ["Chat", "Memory", "Files and port", "Replies", "Window", "Updates", "Benchmark"], ["Exact mode", "Making room", "Further switches"], false, "Qwen3.8-Flash-Next-IQ4_NL, exact", false, true, true]);
    // The tune and the measurement are on the Benchmark tab: here a line leads there, which only the filter shows and which is no setting that is counted.
    const FOUND = `[[...document.querySelectorAll(".setting:not([hidden])")].filter(r => r.getClientRects().length).map(r => r.querySelector(".setting-label").textContent), document.querySelector(".settings-count").textContent.replace(/\\d+ settings/, "N settings"), document.querySelector(".settings-none").hidden]`;
    const find = words => page.run(`(() => { const f = document.querySelector("[data-name=settings-filter]"); f.value = ${JSON.stringify(words)}; f.dispatchEvent(new Event("input")); })()`);
    assert.ok(!(await page.run(FOUND))[0].some(label => /tune/i.test(label)));
    for (const words of ["tune", "kernel shapes"]) { await find(words); assert.deepStrictEqual(await page.run(FOUND), [["Tune this card, measure this PC"], "0 of N settings", true], words); }
    await page.run(`document.querySelector("[data-name=to-benchmark]").click()`);
    await page.until(`document.querySelector(".place[aria-current=page]").textContent === "Benchmark" && document.activeElement?.dataset.name === "tune-go"`, "the Benchmark tab's tune from the Settings");
    await page.run(clickText(".place", "Settings"));
    await page.until(`document.querySelector(".settings-screen")`, "the Settings screen again");
    await find("");
    await page.run(clickText(".place", "Engine"));
    await page.until(`${field("start")}`, "the Start page again");
    await pick("context", 65536);
    assert.deepStrictEqual(SPREAD_OK(await page.run(SPREAD)), [true, true, true]);
    await pick("mode", "qwen");
    await pick("context", 131072);
    assert.deepStrictEqual(await page.run(SPREAD), exactAt); // the file's experts at this context, as for its exact mode
    await shot("3-start-131072-dark");
    // A context of 524,288 for the 35B file's exact mode: its option says where the old keys and values go, and the RAM's
    // figure and the shelf follow the context chosen here, before a start (app/fit.mjs, `fitsAt`).
    await pick("file", "Qwen4-35B-A3B-UD-IQ4_XS");
    await page.until(`${field("file")}.value === "Qwen4-35B-A3B-UD-IQ4_XS" && document.querySelector("[data-name=mode] .mode-one")`, "the 35B file, its one mode");
    const AUTO_RAM = `+(/Auto on this PC: (\\d+) GB/.exec(document.querySelector("#says-ramGb")?.textContent ?? "")?.[1] ?? NaN)`;
    await pick("context", 262144);
    const at262 = await page.run(AUTO_RAM);
    await pick("context", 524288);
    assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name=context]").selectedOptions[0]?.textContent, / GB of the RAM locked: the old positions' keys and values/.test(document.querySelector(".spread-source")?.textContent ?? ""), ${AUTO_RAM} >= ${at262}]`),
        ["512k tokens (16-bit keys, old ones in RAM)", true, true]);
    await pick("file", "Qwen3.8-Flash-Next-IQ4_NL");
    await page.until(`${field("file")}.value === "Qwen3.8-Flash-Next-IQ4_NL" && ${CHOSEN}`, "Flash-Next chosen again");

    // The Benchmark tab (screens/benchmark.js): the IQ4_XS file here, never measured, with other cards' numbers of it and this PC last among them. Measured by
    // the scripted engine's runs, which tell how far they are; each part of the tab stays where it is meanwhile and after, and the figures fill in run by run.
    const at = name => `document.querySelector("[data-name=${name}]")`, KPIS = `[...document.querySelectorAll(".benchmark-figure")].map(f => [...f.children].slice(0, 3).map(c => c.textContent))`;
    const RUNS = `[...document.querySelectorAll(".benchmark-runs tbody tr")].map(r => [...r.cells].map(c => c.textContent))`, NOTE = `[...${at("benchmark-note")}.children].map(p => p.textContent)`, RANKED = `[...document.querySelectorAll(".benchmark-others tbody tr")].map(r => [...r.cells].map(c => c.textContent))`;
    const PLACED = `JSON.stringify([...document.querySelectorAll(".benchmark-head, .benchmark-pick, [data-name=benchmark-go], .benchmark-figure, .benchmark .card, .benchmark-canvas, .benchmark-box, .benchmark-tiers, .benchmark-shares, .benchmark-share")].map(e => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, e.matches(".benchmark-cards") ? 0 : r.height].join(" "); }))`;
    // Without Faster reading first, whose own measurement has a run more (below).
    const switchFast = on => page.run(`fetch("/api/app/settings", { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: JSON.stringify({ set: { faster: ${on} } }) }).then(r => r.status)`);
    assert.strictEqual(await switchFast(false), 200);
    await page.run(clickText(".place", "Benchmark"));
    await page.until(`document.querySelector(".place[aria-current=page]").textContent === "Benchmark" && document.querySelector(".screen h1")?.textContent === "Benchmark"`, "the Benchmark tab");
    assert.deepStrictEqual(await page.run(`[${at("benchmark-file")}.selectedOptions[0].textContent, ${at("benchmark-go")}.textContent, ${at("benchmark-go")}.getBoundingClientRect().bottom < innerHeight, document.querySelector(".benchmark .lede").textContent, ${at("benchmark-doing")}.textContent, ${at("benchmark-when")}.textContent,
        ${KPIS}, ${NOTE}, ${at("benchmark-share")}.href, ${at("benchmark-copy")}.disabled, ${RANKED}.at(-1)]`),
        ["Qwen4-35B-A3B-UD-IQ4_XS", "Measure", true, "Exact, without Faster reading, at a context of 32,768", "not measuring", "not measured yet",
            [["Writing", "–tok/s", "3,000 tokens of code"], ["Reading a tool's result", "–tok/s", "1,200 tokens, 300 at a time"], ["Reading a long prompt", "–tok/s", "16,384 tokens"], ["Tokens a pass", "–", "no drafting head"]],
            ["Three runs: writing, a tool's result, a long prompt.", "About two minutes. The engine does not serve meanwhile."], "", true, ["This PC", "–", "–"]]);
    const placed = {};
    for (const width of [1240, 760, 480]) { await page.resize(width, 900); placed[width] = await page.run(PLACED); }
    await page.resize(1240, 900);
    process.env.FAKE_RUN_MS = "2400"; // each run's load 1.2 s, and as long again for the run itself
    // What the tab says as it goes: every other word of what the engine does, whether anything has moved, and the most that was read out.
    await page.run(`(() => { window.said = { doing: [], moved: [], spoken: [], text: "", lit: 0, top: "" }; const was = ${PLACED}, status = document.querySelector(".benchmark > [role=status]"), put = (list, words) => { if (list.at(-1) !== words) list.push(words); };
        const look = () => { put(said.doing, ${at("benchmark-doing")}.textContent); put(said.spoken, status.textContent); said.text ||= document.querySelector(".benchmark-newest").textContent; if (${PLACED} !== was) put(said.moved, said.doing.at(-1)); if (/tok/.test(document.querySelector(".top-state .rate").textContent)) said.top = document.querySelector(".top-state").textContent; };
        window.watching = new MutationObserver(look); watching.observe(document.querySelector(".benchmark"), { subtree: true, childList: true, characterData: true, attributes: true }); })()`);
    await page.run(`${at("benchmark-go")}.click(); ${at("benchmark-go")}.click()`); // a second click of a double one stops nothing
    // While it writes, the light goes through the map: the same experts, drawn otherwise a quarter of a second later.
    await page.until(`/^writing/.test(${at("benchmark-doing")}.textContent)`, "the first run writing");
    const [then, later] = await page.run(`(async () => { const map = document.querySelector(".benchmark-map"), seen = map.toDataURL(); await new Promise(done => setTimeout(done, 250)); return [seen, map.toDataURL()]; })()`);
    assert.ok(then.length > 1000 && then !== later, "no light in the map while the engine writes");
    await page.until(`/^run 2 of 3, loading, \\d+%$/.test(${at("benchmark-doing")}.textContent)`, "the second run's load");
    assert.deepStrictEqual(await page.run(`[${at("benchmark-go")}.textContent, ${at("benchmark-file")}.disabled, ${at("tune-go")}.disabled, ${at("benchmark-when")}.textContent, ${KPIS}.map(k => k[1]), ${RUNS}[0], document.querySelector(".benchmark-now > span").textContent]`),
        ["Stop", true, true, "measuring", ["250.0tok/s", "–tok/s", "–tok/s", "–"], ["GPU, ms a token", "3.0", "–", "–"], "Reading a tool's result"]);
    // On another tab meanwhile the top bar says that this PC is measured; back on this one it goes on.
    await page.run(clickText(".place", "Engine"));
    await page.until(`document.querySelector(".top-state .state").textContent === "Measuring" && !!${field("start")}`, "the Start page while this PC is measured");
    await page.run(clickText(".place", "Benchmark"));
    await page.until(`${at("benchmark-doing")}.textContent === "done"`, "the measurement's end");
    delete process.env.FAKE_RUN_MS;
    const { doing, moved, spoken, text, top: overhead } = await page.run(`(watching.disconnect(), said)`), heard = doing.join("\n");
    assert.deepStrictEqual(moved, [], "a part of the tab moved while it was measured");
    assert.match(heard, /run 1 of 3, loading, \d+%\n(?:.*\n)*reading, pieces 1 and 2 of 2\n(?:.*\n)*writing, token [\d,]+\n(?:.*\n)*run 2 of 3, loading, \d+%\n(?:.*\n)*reading, pieces? \d(?: and \d)? of 4\n(?:.*\n)*run 3 of 3, loading, \d+%\n(?:.*\n)*reading, pieces \d+ and \d+ of 16\n(?:.*\n)*done$/);
    assert.ok(text.length > 0 && /^Measuring[\d,]+ tok\/s$/.test(overhead), `${text}: ${overhead}`);
    assert.deepStrictEqual(spoken.filter(words => words), ["The measurement waits for the GPU.", "Run 1 of 3: writing.", "Run 2 of 3: reading a tool's result.", "Run 3 of 3: reading a long prompt.", "The measurement is done: writing 250.0 tokens a second."].filter(words => spoken.includes(words)));
    assert.ok(spoken.length <= 6, spoken.join("|")); // a screen reader hears the runs, not their numbers
    const DONE = [["Writing", "250.0tok/s", "3,000 tokens in 12.0 s"], ["Reading a tool's result", "857tok/s", "1,200 tokens, 300 at a time"], ["Reading a long prompt", "11,703tok/s", "16,384 tokens in 1.4 s"], ["Tokens a pass", "–", "no drafting head"]];
    assert.deepStrictEqual(await page.run(`[${KPIS}, ${RUNS}, ${NOTE}, ${at("benchmark-when")}.textContent.replace(/[\\d.]+$/, "V"), [...document.querySelectorAll(".benchmark-tiers b")].map(b => b.textContent), [...document.querySelectorAll(".benchmark-figures")].map(b => b.textContent.replaceAll("\\u2003", "  "))]`),
        [DONE, [["GPU, ms a token", "3.0", "0.7", "0.7"], ["CPU, ms a token", "0.6", "0.2", "0.2"], ["Drive, ms a token", "0.3", "0.2", "0.2"], ["Picks from VRAM", "96.1%", "96.3%", "96.3%"]], ["Limit: no drafting head.", "Download the drafting head on the Models page."],
            "just now, V", ["6,305", "3,935", "0"], ["GPU 3.0  CPU 0.6  drive 0.3", "VRAM 96.1%  RAM 3.8%  drive 0.1%"]]);
    // Nor does it at the other widths once it is done, and no text lies over another or past its box.
    const SPILT = `[...document.querySelectorAll(".benchmark *")].filter(e => e.getClientRects().length && e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).display !== "inline" && !e.matches("select, .sr-only, canvas")).map(e => e.className + ": " + e.textContent.slice(0, 60))`;
    for (const width of [480, 760, 1000, 1240, 1920]) {
        await page.resize(width, 900);
        if (placed[width]) assert.strictEqual(await page.run(PLACED), placed[width], `the tab at ${width} pixels before and after a measurement`);
        assert.deepStrictEqual(await page.run(SPILT), [], `at ${width} pixels`);
    }
    await page.resize(1240, 900);
    // This PC among the others by its writing, the row of a PC with its very parts (the reference PC's, where the check runs on it) giving way to it.
    const ranked = await page.run(RANKED), mine = ranked.findIndex(r => r[0] === "This PC");
    assert.ok(mine > 0 && ranked[mine - 1][1] >= 250 && ranked[mine + 1][1] < 250 && ranked[mine][1] === "250", JSON.stringify(ranked));
    // Share opens GitHub's form, filled in with the whole report; Copy report gives it too.
    const ref = REFERENCE.words["qwen4-35b-iq4xs"], as = (n, places = 1) => n.toLocaleString("en-US", { minimumFractionDigits: places, maximumFractionDigits: places });
    const share = new URL(await page.run(`${at("benchmark-share")}.href`)), report = share.searchParams.get("body");
    assert.deepStrictEqual([share.origin + share.pathname, share.searchParams.get("template"), /^Benchmark: .+, IQ4_XS, Keyhole \d+\.\d+\.\d+$/.test(share.searchParams.get("title")), report.includes(`| **250.0** | ${as(ref.writing)} |`), report.includes("**Where the time goes**")],
        ["https://github.com/iTroy0/Keyhole/issues/new", "benchmark.md", true, true, true]);
    assert.strictEqual(await page.run(`(async () => { let put = ""; navigator.clipboard.writeText = text => { put = text; return Promise.resolve(); }; ${at("benchmark-copy")}.click(); await new Promise(done => setTimeout(done, 50)); return [put, document.querySelector(".benchmark-details .benchmark-said").textContent].join("|"); })()`),
        `# ${share.searchParams.get("title")}\n\n${report}|Report copied`);
    for (const colours of ["dark", "light"]) {
        await look(colours);
        assert.deepStrictEqual(await page.run(contrast(TAB)), [], colours);
        await shot(`2c-benchmark-${colours}`);
    }
    // The map is drawn again as the look changes: its first cell, one of VRAM's, in the look's own colour.
    const CELL = `(() => { const c = document.querySelector(".benchmark-map"); return [...c.getContext("2d").getImageData(3, c.height - 4, 1, 1).data].slice(0, 3).join(); })()`;
    const lit = await page.run(CELL);
    await look("dark");
    await page.until(`${CELL} !== "${lit}"`, "the map in the dark look's colours");
    // Measured again: when, and what changed since, the last measurement in words behind it. Then stopped: the last one's figures are back, and the tab says so until it is left.
    await sleep(600); // the button takes no click for half a second after its word changed
    await page.run(`${at("benchmark-go")}.click()`);
    await page.until(`/^just now, [\\d.]+; as on \\d+ \\w+$/.test(${at("benchmark-when")}.textContent)`, "the second measurement");
    assert.match(await page.run(`${at("benchmark-when")}.title`), /^Last time, .+: writing 250\.0 tok\/s \(Keyhole [\d.]+.*\)\. About the same now\.$/);
    assert.ok(fs.existsSync(path.join(path.dirname(box.settings), "benchmarks.json")), "the results kept beside the settings");
    process.env.FAKE_RUN_MS = "60000";
    await sleep(600);
    await page.run(`${at("benchmark-go")}.click()`);
    await page.until(`/^run 1 of 3, loading/.test(${at("benchmark-doing")}.textContent)`, "a measurement to stop");
    await sleep(600);
    await page.run(`${at("benchmark-go")}.click()`);
    await page.until(`${at("benchmark-doing")}.textContent === "stopped"`, "the measurement stopped");
    delete process.env.FAKE_RUN_MS;
    assert.deepStrictEqual(await page.run(`[${KPIS}, ${NOTE}[0]]`), [DONE, "Stopped: nothing of it was kept."]);
    await page.run(clickText(".place", "Models"));
    await page.run(clickText(".place", "Benchmark"));
    assert.deepStrictEqual(await page.run(`[${at("benchmark-doing")}.textContent, ${NOTE}[0]]`), ["not measuring", "Limit: no drafting head."]);

    // With Faster reading switched on the tab says so, shows the other cards' prompts read with it, and no result without it for one of it.
    assert.strictEqual(await switchFast(true), 200);
    await page.until(`document.querySelector(".benchmark .lede").textContent === "Exact, with Faster reading, at a context of 32,768"`, "the tab with Faster reading switched on");
    assert.deepStrictEqual(await page.run(`[${KPIS}.map(k => k[1]), document.querySelector(".benchmark-cards .card-note").textContent, ${at("benchmark-when")}.textContent]`), [["–tok/s", "–tok/s", "–tok/s", "–"], "tok/s, the same file; * without Faster reading", "not measured yet"]);
    await switchFast(false);
    await page.until(`/^Exact, without /.test(document.querySelector(".benchmark .lede").textContent) && ${KPIS}[0][1] === "250.0tok/s"`, "the tab with it switched off");

    // Tune this card (screens/benchmark-tune.js), the card a scripted one of no known family, never tuned (fake.mjs, `tuneFile`): the Start page's line under the
    // IQ4_XS file leads to the tab's card, its Tune with the focus; a tune from there with its progress, its end and Share; the line then says tuned; then the
    // state from the tune file's entry, Forget asked first, a tune that failed, a refusal on the battery.
    const tuneFile = path.join(box.home, "tune.json"), TUNE_LINE = `(document.querySelector("[data-name=tune-line]")?.textContent ?? "")`, WORDS = `${at("tune-words")}.textContent`, SHAPES = `[...document.querySelectorAll(".benchmark-rows > div")].map(r => [...r.children].map(c => c.textContent))`;
    const press = name => page.run(`(button => { button.focus(); button.click(); })(${at(name)})`); // as a person's click, which leaves the focus on the button
    fs.writeFileSync(tuneFile, JSON.stringify({ untuned: "none", driver: "D2" }));
    Object.assign(process.env, { FAKE_TUNE: tuneFile, FAKE_TUNE_MS: "2500", FAKE_TUNE_SHAPES: "200", KEYHOLE_TEST_BATTERY: "0" });
    await page.run(clickText(".place", "Engine"));
    await page.until(`${field("start")}`, "the Start page again");
    await pick("file", "Qwen4-35B-A3B-UD-IQ4_XS");
    await lookAgain();
    await page.until(`${TUNE_LINE} === "Tune for this card \u00b7 not tuned yet: a few minutes may make it faster."`, "the Start page's tune line");
    await shot("2d-tune-offer");
    await page.run(`document.querySelector("[data-name=tune-line] [data-name=tune-card]").click()`);
    await page.until(`document.activeElement?.closest("[data-name=benchmark-tune].benchmark-called") && document.activeElement.dataset.name === "tune-go"`, "the tab's card, its Tune with the focus");
    assert.deepStrictEqual(await page.run(`[${SHAPES}, ${WORDS}, ${at("tune-recheck")}.disabled, ${at("tune-forget")}.disabled]`), [[["Kernel shapes", "as built"], ["Writing", "–"], ["Reading", "–"]], "Not tuned yet: a tune of a few minutes may make it faster.", true, true]);
    await press("tune-go");
    await page.until(`/^kernel \\d+ of 106$/.test(${at("tune-count")}.textContent) && document.activeElement?.dataset.name === "tune-stop"`, "the search's progress, Stop with the focus");
    assert.deepStrictEqual(await page.run(`[${WORDS}, ${at("benchmark-go")}.disabled, document.querySelector(".top-state .state").textContent]`), ["Tune: searching for this card's fastest kernel shapes.", true, "Tuning"]);
    await page.run(clickText(".place", "Engine"));
    await page.until(`/^Tune for this card \u00b7 tuning, (kernel|token) [\\d,]+ of [\\d,]+\\.$/.test(${TUNE_LINE})`, "the progress on the Start page's line");
    await page.run(clickText(".place", "Benchmark"));
    await page.until(`/^token [\\d,]+ of 14,070$/.test(${at("tune-count")}.textContent) && ${WORDS} === "Tune: deciding, in a session."`, "the verdict's progress");
    await shot("2d-tune-run");
    await page.until(`!!${at("tune-share")}.href && !${at("tune-forget")}.disabled`, "the tune's end");
    const tuneShare = new URL(await page.run(`${at("tune-share")}.href`));
    assert.deepStrictEqual([await page.run(`[${WORDS}, ${at("tune-words")}.title, ${SHAPES}]`), tuneShare.searchParams.get("template"), /^Tune result: AMD Radeon RX 7900 GRE, IQ4_XS, Keyhole /.test(tuneShare.searchParams.get("title"))],
        [["Kept: this card's own shapes run from the engine's next start.", "Kept: writing +3.1% (noise 0.3%), reading +0.6% (noise 0.4%) of the GPU's time saved.", [["Kernel shapes", "this card's own"], ["Writing", "+3.1%"], ["Reading", "+0.6%, left as built"]]], "tune.md", true]); // the engine's sentence whole, as it gave it, on the title
    // Its 200 shapes do not fit a link: Share says so on its title, and puts what the link lacks on the clipboard as it opens the form.
    const pasted = await page.run(`(async () => { let put = null; navigator.clipboard.writeText = text => { put = text; return Promise.resolve(); }; document.addEventListener("click", e => e.preventDefault(), { once: true });
        ${at("tune-share")}.click(); await new Promise(done => setTimeout(done, 50)); return [put, /It is too long for one link/.test(${at("tune-share")}.title), ${WORDS}]; })()`);
    assert.deepStrictEqual([pasted[0].startsWith("**Kept:** `q5k@2048=1x1x16g128`"), pasted[0].endsWith("</details>"), tuneShare.searchParams.get("body").endsWith(PASTE), pasted[1], pasted[2]], [true, true, true, true, "The rest of the report is on the clipboard: paste it where the form asks for it."]);
    await shot("2d-tune-verdict");
    // Come back to later, the card says the file's state.
    const today = `new Date(new Date().toISOString().slice(0, 10) + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "long" })`;
    await page.run(clickText(".place", "Engine"));
    await page.until(`${TUNE_LINE} === "Tune for this card \u00b7 tuned on " + ${today} + "."`, "the line: this card is tuned");
    await page.run(clickText(".place", "Benchmark"));
    assert.deepStrictEqual(await page.run(`[${WORDS} === "Tuned on " + ${today} + " with D2.", ...["tune-go", "tune-recheck", "tune-forget"].map(n => document.querySelector("[data-name=" + n + "]").disabled)]`), [true, false, false, false]);
    const ASKED = `["tune-yes", "tune-cancel", "tune-go", "tune-forget"].map(n => { const b = document.querySelector("[data-name=" + n + "]"); return b.hidden ? "" : b.textContent; }).join("|")`;
    await press("tune-forget");
    assert.deepStrictEqual(await page.run(`[${WORDS}, ${ASKED}, document.activeElement.dataset.name]`), ["Forget this card's tune of this file? The defaults run from the engine's next start.", "Forget it|Cancel||", "tune-yes"]);
    await press("tune-cancel");
    assert.deepStrictEqual(await page.run(`[${ASKED}, document.activeElement.dataset.name]`), ["||Tune|Forget", "tune-go"]);
    await press("tune-forget");
    await press("tune-yes");
    await page.until(`${WORDS} === "This card's tune of Qwen4-35B-A3B-UD-IQ4_XS is forgotten: the defaults run." && ${SHAPES}[0][1] === "as built"`, "the tune forgotten");
    assert.deepStrictEqual(await page.run(`["tune-recheck", "tune-forget"].map(n => document.querySelector("[data-name=" + n + "]").disabled)`), [true, true]); // nothing saved to judge or take out
    // A tune that failed: its words, a long one among them, stay inside their box, in a narrow window too.
    const TUNE_FAIL = `the verdict ended with exit code: 1; what it printed is in ${"a_folder_with_a_long_name_".repeat(8)}`;
    Object.assign(process.env, { FAKE_TUNE_FAIL: TUNE_FAIL, FAKE_TUNE_MS: "200" });
    await press("tune-go");
    await page.until(`${at("tune-words")}.classList.contains("bad")`, "the failed tune's words");
    const failedIn = async width => { await page.resize(width, 900); return page.run(`[${WORDS}, ${at("tune-words")}.scrollWidth <= ${at("tune-words")}.clientWidth, ${at("tune-go")}.disabled]`); };
    assert.deepStrictEqual([await failedIn(480), await failedIn(1240)], [[`The tune failed: ${TUNE_FAIL}.`, true, false], [`The tune failed: ${TUNE_FAIL}.`, true, false]]);
    delete process.env.FAKE_TUNE_FAIL;
    process.env.KEYHOLE_TEST_BATTERY = "1";
    await press("tune-go");
    await page.until(`${WORDS} === "Not tuned: this PC runs on its battery: plug it in first, then tune (on the battery the GPU's clocks are not those it runs at plugged in)."`, "the refusal on the battery");
    process.env.KEYHOLE_TEST_BATTERY = "0";
    await page.run(clickText(".place", "Engine"));
    await page.until(`${field("start")}`, "the Start page after the tune");
    await pick("file", "Qwen3.8-Flash-Next-IQ4_NL");
    await page.until(`${field("file")}.value === "Qwen3.8-Flash-Next-IQ4_NL" && ${CHOSEN}`, "Flash-Next chosen again after the tune");

    // 3. Start: the scripts run, the shelf fills while the model loads, and the load's own line ends it. In the chat
    // meanwhile the top bar and the right bar say so; when the engine answers, the chat is ready.
    await pick("mode", "qwen");
    await pick("context", 32768);
    await page.run(`${field("effort-low")}.click()`);
    process.env.FAKE_DRIVE = "3.08"; // the load says the drive gave it 3.08 GB/s: the side's line of this PC and the look's line then say so
    await page.run(`${field("start")}.click()`);
    await page.until(`document.querySelector(".spread.filling") && /^Loading the model: \\d+ s; about 25 s/.test(document.querySelector(".screen-head .lede")?.textContent ?? "")`, "the shelf to fill"); // no load kept yet: the records' time
    await shot("4-start-loading-dark");
    await page.run(clickText(".place", "Chat"));
    await page.until(`document.querySelector(".top-state .state").textContent === "Loading the model" && /^loading, \\d+ s$/.test(document.querySelector(".side .panel-state").textContent)`, "the bars of a load");
    assert.deepStrictEqual(await page.run(`[document.body.classList.contains("no-side"), document.querySelector(".running-chip").textContent]`), [false, "Qwen3.8-Flash-Next-IQ4_NL·Never waiting·low·32k"]);
    assert.strictEqual(await page.run(`document.querySelector(".empty h1").textContent`), "The model is being loaded"); // and the empty conversation no longer that nothing runs
    await shot("5a-chat-loading-dark");
    await page.until(`document.querySelector(".screen").hidden && document.querySelector(".top-state .state").textContent === "Ready"`, "the chat, ready");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".place[aria-current=page]").textContent, document.querySelector(".folder-chip").textContent]`), ["Chat", path.basename(fs.realpathSync(box.work))]);
    // The speeds' graphs, table and counts are there from the load on, dashes until a request has ended, so that the bar does not move then.
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".side .speed-table td.num")].map(td => td.textContent).join(""), document.querySelectorAll(".side .speed-plot").length,
        [...document.querySelectorAll(".side .now .stat")].map(s => [...s.children].map(c => c.textContent).join(" "))]`), ["\u2013".repeat(15), 2, ["\u2013 tokens a pass", "\u2013 drafts kept", "0 requests", "0 written"]]); // this start has a drafting head
    await page.run(`(() => { const box = document.querySelector(".box"); box.value = "Hello"; box.dispatchEvent(new Event("input")); document.querySelector(".send").click(); })()`);
    await page.until(`document.querySelector(".reply")?.textContent.includes("(the script is over)") && document.querySelector(".send")`, "the reply");
    // The effort beside Send: the model's own, and another from the next message on, said under the box until it is taken back.
    const think = word => page.run(`(() => { const e = document.querySelector(".composer .effort"); e.value = "${word}"; e.dispatchEvent(new Event("change")); })()`), under = `document.querySelector(".composer .under").textContent`;
    assert.deepStrictEqual(await page.run(`[...document.querySelectorAll(".composer .effort option")].map(o => o.textContent + (o.selected ? " *" : ""))`), ["low effort *", "medium effort", "xhigh effort"]);
    await think("medium");
    await page.until(`${under}.startsWith("Medium effort from your next message on.")`, "the other effort said");
    await think("low");
    await page.until(`${under}.startsWith("Enter sends") && document.querySelector(".side .run-pill").textContent === "low effort"`, "the first effort again");
    // The right bar: what runs; the context window held; the memory, with where the load put the experts (the scripted
    // engine's figures: 3,589 in VRAM and room for 8,642 in RAM, of Flash-Next's 24,576); this PC's parts, the drive's
    // figure in its hover text, as a plain figure; none of its values cut, none of it a control. The scripted engine's
    // `watch` gives the loads twice a second, so the tiles are headed by the GPU's and the CPU's loads by then.
    await page.until(`!!document.querySelector(".side .pc-line")?.title.includes("Drive:") && document.querySelectorAll(".side .tile-head > b.num").length === 2`, "the load's figures");
    assert.deepStrictEqual(await page.run(`[[document.querySelector(".side .run-mode").textContent, ...[...document.querySelectorAll(".side .run-pill")].map(d => d.textContent).filter(t => t.endsWith("effort"))], [...document.querySelectorAll(".side .tile-head > b:first-child")].map(b => b.textContent),
        [...document.querySelectorAll(".side .tile-under")].map(d => d.textContent), document.querySelector(".side .pc-line").title.split("\\n").find(l => l.startsWith("Drive:")),
        /^[\\d,]+ of 32,768 tokens[\\d,]+ left$/.test(document.querySelector(".side .meter + .legend").textContent), document.querySelectorAll(".side-engine :is(a, button, input, select, [tabindex])").length]`),
        [["Never waiting", "low effort"], ["GPU", "CPU"], ["3,589 experts", "8,642 experts; 12,345 on the drive"], "Drive: 3.08 GB/s at this load", true, 0]);
    assert.deepStrictEqual(await page.run(`[...document.querySelectorAll(".side .pc-line, .side .tile-head span, .side .tile-mem span, .side .run-model, .side .run-file, .side .stat span, .side .legend span")].filter(d => d.scrollWidth > d.clientWidth + 1).map(d => d.textContent)`), []);
    assert.deepStrictEqual(await page.run(contrast(SIDE)), []);
    await shot("5-chat-ready-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(SIDE)), []);
    await shot("5b-chat-ready-light");
    await look("dark");

    // 4. The Engine screen while it runs: its facts, what can be done, the log's last lines. Esc goes back. Restart with
    // other choices offers the Start page with this load's own figures; Stop stops it.
    await page.run(clickText(".place", "Engine"));
    await page.until(`document.querySelector(".log-tail")?.textContent.includes("serving Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002") && [...document.querySelectorAll(".facts dt")].some(d => d.textContent === "Running for")`, "the engine's screen");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".screen h1").textContent, [...document.querySelectorAll(".facts dt")].map(d => d.textContent).slice(0, 6), [...document.querySelectorAll(".screen-head .btn")].map(b => b.textContent)]`),
        ["Engine", ["Mode", "Experts", "Running for", "Context held", "Picks by tier", "Made room"], ["Restart with other choices", "Stop"]]);
    // Each fact a row of the list as wide as the list: no rule of another screen lays them out as its own.
    assert.strictEqual(await page.run(`[...document.querySelectorAll(".facts .fact")].every(f => Math.abs(f.getBoundingClientRect().width - f.parentElement.getBoundingClientRect().width) < 1)`), true);
    assert.match(await page.run(`[...document.querySelectorAll(".facts dd")][1].textContent`), /^3,589 in VRAM, 8,642 in RAM \(locked\), 12,345 on the drive, of 24,576; loaded in [\d.]+ s$/);
    // Its hardware (the loads twice a second, by the scripted engine's `watch`, with the memory) and this PC's parts, as
    // in the side bar.
    assert.deepStrictEqual(await page.run(`[...document.querySelectorAll(".screen .card h2")].map(h => h.textContent).filter(t => /^(Memory|Hardware|This PC)$/.test(t))`), ["Hardware", "This PC"]);
    // A card's name and the note at its other end stand on one line: an empty box put in each lies on its text's line.
    assert.deepStrictEqual(await page.run(`[...document.querySelectorAll(".screen .card-head")].filter(h => h.children[1]).map(h => { const [a, b] = [...h.children].map(part => { const i = document.createElement("i"); i.style.display = "inline-block"; part.append(i); const y = i.getBoundingClientRect().bottom; i.remove(); return y; }); return Math.abs(a - b) < 0.6 ? "" : h.textContent + " " + (a - b); }).join("")`), "");
    // The engine's figures are in one face and of four sizes, whichever card they are in.
    assert.deepStrictEqual(await page.run(`(figures => [new Set(figures.map(s => s.fontFamily)).size, [...new Set(figures.map(s => s.fontSize))].filter(size => !["26px", "15px", "12px", "11px"].includes(size))])([...document.querySelectorAll(".screen .num")].filter(e => e.getClientRects().length && e.textContent).map(e => getComputedStyle(e)))`), [1, []]);
    const ENGINE = [".screen h1", ".lede", ".kpi span", ".kpi b", ".kpi small", ".screen h2", ".fact dt", ".fact dd", ".screen .mem-head", ".screen .mem-under", ".screen .parts dd", ".log-tail", ".card-note", ".btn"];
    assert.deepStrictEqual(await page.run(contrast(ENGINE)), []);
    await shot("6-engine-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(ENGINE)), []);
    await shot("6b-engine-light");
    await look("dark");
    // Nothing on it is wider than its card, down to the narrowest window with two stacks. (The scripted engine's session
    // has no table yet: one of its form, a long session's, stands in for it.)
    await page.resize(985, 860);
    assert.deepStrictEqual(await page.run(`(() => {
        const stack = [...document.querySelectorAll(".screen .stack")].at(-1), card = document.createElement("section");
        card.className = "card";
        card.innerHTML = '<table class="table"><thead><tr>' + ["Context", "Requests", "Tokens", "tok/s", "From VRAM", "Stood in"].map(t => "<th>" + t + "</th>").join("") + '</tr></thead><tbody><tr>' + ["240k to 256k", "105", "104,967", "118.4", "55.9%", "4.6%"].map(t => "<td>" + t + "</td>").join("") + "</tr></tbody></table>";
        stack.append(card);
        const wide = [...document.querySelectorAll(".screen .card")].filter(c => c.scrollWidth > c.clientWidth).map(c => c.textContent.slice(0, 40));
        card.remove();
        return wide;
    })()`), []);
    // Its cards in two stacks, and in a wide window in three, each row of the last two beginning on one line.
    const TOPS = `["speed", "hardware", "pc", "running", "session"].map(part => document.querySelector("[data-part=" + part + "]")?.getBoundingClientRect()).map(r => r && [Math.round(r.left), Math.round(r.top)])`;
    const two = await page.run(TOPS);
    await page.resize(1920, 1040);
    const three = await page.run(TOPS);
    await page.resize(1240, 900);
    const lefts = tops => new Set(tops.filter(Boolean).map(t => t[0])).size;
    assert.deepStrictEqual([lefts(two), lefts(three), new Set([three[0], three[1], three[3]].map(t => t[1])).size], [2, 3, 1], JSON.stringify([two, three]));
    // In a narrow window the right bar can be brought over this screen, and its figures go on: the loads come twice a second.
    await page.resize(900, 860);
    await page.run(`document.querySelector(".side-toggle").click()`);
    const LOADS = `[...document.querySelectorAll(".side .tile-head > b.num")].map(b => b.textContent).join(" ")`, loads = await page.run(LOADS);
    await page.until(`${LOADS} !== ${JSON.stringify(loads)}`, "the figures of the bar over the screen to go on");
    await page.run(`document.querySelector(".side-toggle").click()`);
    await page.resize(1240, 900);
    // Use it from other programs: open until folded; the engine's address, its model and context, and a program's settings,
    // which the engine's figures, drawn again meanwhile, leave open and as chosen. Aider's file is JSON.
    const CONNECT = `document.querySelector('[data-name="connect"]')`, told = () => page.run(`(() => { const c = ${CONNECT};
        return [c.open, [...c.querySelectorAll(".fact dd")].map(d => d.textContent), [...c.querySelectorAll("figure.code code")].map(n => n.textContent)]; })()`);
    assert.strictEqual(await page.run(`${CONNECT}.open`), true);
    await page.run(`document.querySelector('[data-name="connect-continue"]').click()`);
    await sleep(1200);
    const [opened, dds, [yaml]] = await told(), ctx = Number(dds[3].match(/^([\d,]+) tokens/)[1].replace(/,/g, "")), out = Math.floor(ctx / 4), url = dds[1];
    assert.deepStrictEqual([opened, dds[0], dds[2], dds[3]], [true, `${url}/v1`, "scripted", `${ctx.toLocaleString("en-US")} tokens; replies up to ${out.toLocaleString("en-US")}`]);
    assert.match(url, /^http:\/\/127\.0\.0\.1:\d+$/);
    assert.ok(yaml.includes(`    model: scripted\n    apiBase: ${url}/v1\n`) && yaml.endsWith(`contextLength: ${ctx}\n      maxTokens: ${out}`), yaml);
    // Settings changed since the start, each with its value then and now, a fraction as it is.
    assert.strictEqual(await asHost("/api/app/settings", { set: { spareGb: 1.2, presence: 1.5 } }), 200);
    await page.until(`document.querySelector('[data-name="changed"]')`, "the notice of changed settings");
    assert.strictEqual(await page.run(`document.querySelector('[data-name="changed"]').textContent`), "Changed since this engine started: Room left on the GPU for other programs: 0.6 GB → 1.2 GB; Presence penalty: 0 → 1.5. Restart now to take them.");
    assert.strictEqual(await asHost("/api/app/settings", { set: { spareGb: null, presence: null } }), 200);
    await page.until(`!document.querySelector('[data-name="changed"]')`, "the notice to go");
    // Drawn again twice a second, the screen stays where the person has scrolled it, and every button keeps the focus, one out of view too.
    for (const [name, top] of [["connect-continue", 0], ["connect-fold", 0], ["Copy Model", 0], ["restart-choices", 200]]) {
        await page.run(`document.querySelector('[data-name="${name}"]').focus(); document.querySelector(".screen").scrollTop = ${top}`);
        await sleep(1000);
        assert.deepStrictEqual(await page.run(`[document.querySelector(".screen").scrollTop, document.activeElement.dataset.name]`), [top, name]);
    }
    await page.run(`document.querySelector('[data-name="connect-aider"]').click()`);
    const [, , [shell, metadata]] = await told();
    assert.deepStrictEqual([shell.split("\n")[2], JSON.parse(metadata)], [`aider --model openai/scripted`,
        { "openai/scripted": { max_input_tokens: ctx - out, max_output_tokens: out, max_tokens: out, litellm_provider: "openai", mode: "chat" } }]);
    // OpenCode, with its settings in the scratch folder ($XDG_CONFIG_HOME, which the host reads at each call): set up from
    // the card, its file as OpenCode reads it and the lines shown alike, then taken out by Undo.
    const xdg = process.env.XDG_CONFIG_HOME, settings = path.join(box.home, "xdg", "opencode", "opencode.json");
    process.env.XDG_CONFIG_HOME = path.join(box.home, "xdg");
    await page.run(`document.querySelector('[data-name="connect-opencode"]').click()`);
    await page.until(`!!document.querySelector('[data-name="opencode-set"]')`, "OpenCode's button");
    await page.run(`document.querySelector('[data-name="opencode-set"]').click()`);
    await page.until(`!!document.querySelector('[data-name="opencode-undo"]')`, "OpenCode set up");
    const written = JSON.parse(fs.readFileSync(settings, "utf8")), [, , [lines]] = await told();
    assert.deepStrictEqual([written.model, written.provider.keyhole.options.baseURL, written.provider.keyhole.models.scripted.limit],
        ["keyhole/scripted", `${url}/v1`, { context: ctx, output: out }]);
    assert.deepStrictEqual(JSON.parse(lines), { provider: written.provider, model: written.model });
    await page.run(`document.querySelector('[data-name="opencode-undo"]').click()`);
    await page.until(`!!document.querySelector('[data-name="opencode-set"]')`, "OpenCode's set-up taken out");
    assert.strictEqual(fs.existsSync(settings), false);
    if (xdg === undefined) delete process.env.XDG_CONFIG_HOME;
    else process.env.XDG_CONFIG_HOME = xdg;
    // The network's other devices, let in from the card: its switch is the setting `lan`, off at this start, so the card
    // offers no other device; turned on, the setting is kept and the engine that runs lets them in at once (app.mjs,
    // `switchLan`; the scripted engine answers POST /keyhole/lan as the engine does): no restart, no word of one, and the
    // card has its two places.
    const LAN = `document.querySelector('[data-name="connect-lan"]')`, RESTART = `document.querySelector('[data-name="connect-lan-restart"]')`;
    assert.deepStrictEqual(await page.run(`[${LAN}.checked, !!document.querySelector('[data-name="connect-there"]'), !!${RESTART}, document.querySelector("#connect-lan-says").textContent]`),
        [false, false, false, "Programs on your network's other devices may use the model, with the key shown here."]);
    await page.run(`document.querySelector('[data-name="connect"]').scrollIntoView()`);
    await shot("6c-engine-connect-off-dark");
    await look("light");
    await shot("6c-engine-connect-off-light");
    await look("dark");
    await page.run(`${LAN}.click()`);
    await page.until(`!!document.querySelector('[data-name="connect-there"]')`, "the card for the network's other devices, at once");
    assert.deepStrictEqual([JSON.parse(fs.readFileSync(box.settings, "utf8")).lan, await page.run(`[${LAN}.checked, !!${RESTART}, !!document.querySelector('[data-name="changed"]')]`)],
        [true, [true, false, false]]);
    // Under the switch, this PC's addresses other devices are let in at, and those left closed to them, with why.
    assert.strictEqual(await page.run(`document.querySelector('[data-name="connect-lan-at"]').textContent`),
        "Let in at 192.168.1.23 (Ethernet); not at 172.24.32.1 (a virtual machine's network), or 100.101.102.103 (a VPN's).");
    assert.deepStrictEqual(await page.run(contrast([".connect-lan .switch span", ".connect-lan .small", ".connect-lan-at"])), []);
    await page.run(`document.querySelector('[data-name="connect"]').scrollIntoView()`);
    await shot("6d-engine-connect-on-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast([".connect-lan .switch span", ".connect-lan .small", ".connect-lan-at"])), []);
    await shot("6d-engine-connect-on-light");
    await look("dark");
    assert.deepStrictEqual(await page.run(`[${CONNECT}.open, ${LAN}.checked, !!${RESTART}]`), [true, true, false]);
    // The same for a program on another device: this PC's address in the network, and the key in every program's settings;
    // then this PC's again.
    await page.run(`document.querySelector('[data-name="connect-there"]').click()`);
    await page.until(`/apiKey/.test(document.querySelector('[data-name="connect"] figure.code code')?.textContent ?? "")`, "OpenCode's lines for another device");
    const [, away, [theirs]] = await told(), key = away[4];
    assert.deepStrictEqual([away[0], away[2], away[3], JSON.parse(theirs).provider.keyhole.options], [`${away[1]}/v1`, "scripted", dds[3], { baseURL: `${away[1]}/v1`, apiKey: key }]);
    assert.deepStrictEqual([away[1], /^[A-Za-z0-9_-]{32}$/.test(key), await page.run(`!!document.querySelector('[data-name="opencode-set"]')`)], [`http://192.168.1.23:${box.port}`, true, false]);
    for (const [name, has] of [["cline", `Base URL: ${away[1]}/v1\nAPI Key: ${key}\n`], ["continue", `    apiBase: ${away[1]}/v1\n    apiKey: ${key}\n`], ["aider", `$env:OPENAI_API_KEY = "${key}"`], ["claude", `$env:ANTHROPIC_API_KEY = "${key}"`]]) {
        await page.run(`document.querySelector('[data-name="connect-${name}"]').click()`);
        assert.ok((await told())[2][0].includes(has), name);
    }
    assert.deepStrictEqual(await page.run(contrast([".connect-card .segments button", ".connect-card .small", ".connect-card .fact dd"])), []);
    await page.run(`document.querySelector('[data-name="connect"]').scrollIntoView()`);
    await shot("6e-engine-other-device-dark");
    await look("light");
    await shot("6f-engine-other-device-light");
    await look("dark");
    await page.run(`document.querySelector('[data-name="connect-here"]').click()`);
    await page.until(`document.querySelector('[data-name="connect-here"]').getAttribute("aria-pressed") === "true"`, "the card for this PC again");
    assert.deepStrictEqual((await told())[1], dds);
    // Text selected on the Engine screen holds its drawing (ui/hold.js): the selection stays while the engine's figures
    // move, and the screen is drawn again once it is let go.
    await page.run(`(() => { const n = window.held = document.querySelector('[data-name="connect"] .fact dd span'), r = document.createRange();
        r.selectNodeContents(n); getSelection().removeAllRanges(); getSelection().addRange(r); })()`);
    await sleep(1500);
    assert.deepStrictEqual(await page.run(`[window.held.isConnected, getSelection().toString() === window.held.textContent]`), [true, true]);
    await page.run(`getSelection().removeAllRanges()`);
    await page.until(`!window.held.isConnected`, "the Engine screen drawn again once the selection is let go");
    await page.key("Escape");
    assert.strictEqual(await page.run(`document.querySelector(".screen").hidden`), true);
    await think("xhigh"); // beside Send, since the engine's start
    await page.until(`document.querySelector(".running-chip").textContent.includes("xhigh")`, "another effort in the chat");
    await page.run(clickText(".place", "Engine"));
    await page.click("Restart with other choices");
    await page.until(`${field("start")}?.textContent === "Restart with these"`, "the restart's choices");
    assert.strictEqual(await page.run(`${field("effort-xhigh")}.getAttribute("aria-pressed")`), "true"); // the chat's effort now, not the last start's
    // Auto is a choice, not the lack of one: picked after a start at 32,768, it stays through the drawings that follow.
    await pick("context", 0);
    await page.run(`${field("effort-medium")}.click()`);
    assert.match(await page.run(`document.querySelector("[data-name=context]").selectedOptions[0].textContent`), /^Auto: \d+k tokens$/);
    await pick("context", 32768);
    await page.run(`${field("effort-low")}.click()`);
    // The top bar while the engine runs, at widths where the places' words and the running chip both want the room
    // (1,001 to 1,286 pixels drew the chip over Settings): no part over another, and the chip's file name cut with an
    // ellipsis where it must be.
    const OVER = `(() => { const kids = [...document.querySelector(".top").children].filter(e => e.getClientRects().length && e.getBoundingClientRect().width).map(e => e.getBoundingClientRect());
        return kids.some((r, i) => i && r.left < kids[i - 1].right - 0.5); })()`;
    for (const width of [1240, 1201, 1150, 1100, 1081, 1050, 1000]) { await page.resize(width, 900); assert.strictEqual(await page.run(OVER), false, `the top bar at ${width} pixels`); }
    await page.resize(1240, 900);
    assert.deepStrictEqual((await page.run(SPREAD)).map((t, i) => [/^VRAM 3,589( · [\d,]+ at 32k full)?$/, /^RAM 8,642 · \d+ GB locked$/, /^Drive 12,345( · .+)?$/][i].test(t)), [true, true, true]); // this load's own line
    // On the Engine screen the right bar folds away while the engine runs, so the middle of the window is about 1,000
    // pixels wide: the files and the choices beside them are two columns, the choices pinned in view while the page
    // scrolls, and the effort's last choice is in view and takes a click.
    assert.deepStrictEqual(await page.run(`(() => {
        const max = ${field("effort-xhigh")};
        max.scrollIntoView({ block: "center" });
        const r = max.getBoundingClientRect(), there = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2), form = document.querySelector(".choose > .form");
        return [getComputedStyle(document.querySelector(".choose")).gridTemplateColumns.split(" ").length, getComputedStyle(form).position, max.contains(there), r.right <= max.closest(".card").getBoundingClientRect().right];
    })()`), [2, "sticky", true, true]);
    // A field being typed in, or a list the person has open, is not drawn away while the engine's figures change.
    await page.run(`(() => { const f = ${field("folder")}; f.focus(); f.value = "D:\\\\half typed"; })()`);
    await sleep(1500);
    assert.deepStrictEqual(await page.run(`[document.activeElement === ${field("folder")}, ${field("folder")}.value]`), [true, "D:\\half typed"]);
    await page.run(`(() => { const f = ${field("folder")}; f.value = f.title; f.blur(); })()`);
    await page.click("Cancel");
    // "Start…" of a file on the Models screen (own.js) leads to these choices too while an engine runs, with the file chosen.
    await page.run(`import("/ui/page.js").then(({ redraw }) => redraw.start("qwen-exact"))`);
    await page.until(`${field("start")}?.textContent === "Restart with these" && ${CHOSEN_WORD} === "qwen-exact"`, "the restart's choices from another screen");
    await pick("mode", "qwen");
    await page.click("Cancel");
    // With the engine serving, the Benchmark tab says that it stops first; while it writes a reply, that the reply goes with it, and Tune asks before it does so.
    await page.run(clickText(".place", "Benchmark"));
    await pick("benchmark-file", "qwen4-35b-iq4xs");
    const writing = busy => page.run(`import("/ui/page.js").then(({ page, redraw }) => { page.state.busy = ${busy}; redraw.screens(); })`);
    await writing(true);
    assert.deepStrictEqual(await page.run(`[${at("benchmark-go")}.textContent, ${NOTE}[1]]`), ["Stop the engine and measure", "A reply is being written: it stops with the engine."]);
    await press("tune-go");
    assert.deepStrictEqual(await page.run(`[${WORDS}, ${ASKED}, document.activeElement.dataset.name]`), ["A reply is being written: the engine stops for the tune, and the reply with it.", "Stop it and go on|Cancel||", "tune-yes"]);
    await press("tune-cancel");
    await writing(false);
    assert.deepStrictEqual(await page.run(`[${WORDS}, ${NOTE}[1]]`), ["Not tuned yet: a tune of a few minutes may make it faster. The engine stops for a tune and starts again after.", "Download the drafting head on the Models page."]);
    await page.run(clickText(".place", "Engine"));
    await page.click("Stop");
    await page.until(`document.querySelector(".top-state .state").textContent === "Not running" && ${field("start")}?.textContent === "Start"`, "the stop");
    // The load is kept for this PC: the next Start page shows it for the same choices. The drive's slow figure is not
    // called a fault: the model's file and the model files stay fine (RAM and the GPU are this PC's own).
    assert.match(await page.run(`document.querySelector(".spread-source").textContent`), /Of [\d,]+: this PC's last start of this file, /);
    assert.deepStrictEqual(Object.keys(JSON.parse(fs.readFileSync(path.join(path.dirname(box.settings), "loads.json"), "utf8"))), ["qwen 32768"]);
    await page.until(`((t) => /^This PC: \\d+ of \\d+ fine(; not fine: [^·]*)? · look again$/.test(t) && !/the model('s file| files)/.test(t))(document.querySelector(".pc-sum")?.textContent ?? "")`, "this PC's lines after the load");
    assert.deepStrictEqual(await page.run(`[document.querySelectorAll(".screen-head .lede").length, ${field("start")}.getBoundingClientRect().bottom <= innerHeight]`), [0, true]); // no opening sentence for a returning person; Start in view
    // Before a start, with the switch on, the card says where the network's other devices will reach the engine (app.mjs,
    // `lanNear`): this PC's address in its network and the key, with a word that they may use them once the engine runs.
    await page.until(`!!document.querySelector('[data-name="connect-there"]')`, "the other devices' place before a start");
    assert.strictEqual(await page.run(`document.querySelector('[data-name="connect-lan-at"]').textContent`),
        "Let in at 192.168.1.23 (Ethernet) once the engine runs; not at 172.24.32.1 (a virtual machine's network), or 100.101.102.103 (a VPN's).");
    await page.run(`document.querySelector('[data-name="connect-there"]').click()`);
    await page.until(`!!document.querySelector('[data-name="connect-away-note"]')`, "the other devices' place, chosen");
    const planned = `http://192.168.1.23:${JSON.parse(fs.readFileSync(box.settings, "utf8")).port ?? 8080}`, [, before] = await told();
    assert.deepStrictEqual([before[0], before[1], before[4] === JSON.parse(fs.readFileSync(box.settings, "utf8")).lanKey,
        await page.run(`document.querySelector('[data-name="connect-away-note"]').textContent.startsWith("Other devices can use these once the engine runs. Whoever has the key")`)],
        [`${planned}/v1`, planned, true, true]);
    assert.deepStrictEqual(await page.run(contrast([".connect-card .segments button", ".connect-card .small", ".connect-card .fact dd"])), []);
    await shot("6g-start-other-device-dark");
    wireless = true;
    await page.until(`document.querySelector('[data-name="connect-lan-at"]').textContent.startsWith("Let in at 192.168.1.77 (Wi-Fi) once the engine runs")`, "this PC's new address");
    wireless = false;
    await page.until(`document.querySelector('[data-name="connect-lan-at"]').textContent.startsWith("Let in at 192.168.1.23 (Ethernet)")`, "the first one again");
    await page.run(`document.querySelector('[data-name="connect-here"]').click()`);
    // Swift's IQ4_XS here too, its second part one file with UD-IQ4_XS's (a hard link, as a download of either makes it
    // where the other is here).
    const swift = path.join(models, "Swift-Qwen4-35B-A3B-GGUF"), SWIFT = `document.querySelector("[data-file='Swift-Qwen4-35B-A3B-IQ4_XS']")`;
    sparse(swift, { "Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf": 20516282336 });
    fs.linkSync(path.join(ud, "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"), path.join(swift, "Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf"));
    await page.run(clickText(".place", "Models"));
    await lookAgain();
    // The models' screen: no word of the drive over the models; a tab a family of models in the catalog's order, and under it its kinds (the model itself,
    // and those that use its extras, by what sets each apart), with a mark on the tab of each that has a file here.
    const looked = `[...document.querySelectorAll(".pc-sum .link")].some(b => b.textContent.startsWith("look again"))`;
    // One model is shown at a time, and one file or extra of it in the panel: a tab, then a row or an extra's button.
    const tab = async name => { await page.run(`document.querySelector("[data-name='${name}']").click()`); await page.until(`document.querySelector("[data-name='${name}']").getAttribute("aria-pressed") === "true"`, name); };
    const family = async id => { await tab(`family-${id.replace(/^(qwen4-35b|muse-glimmer|nemochonk)-.+/, "$1")}`); if (await page.run(`!!document.querySelector("[data-name='kind-${id}']")`)) await tab(`kind-${id}`); };
    const shown = async id => { await page.run(`(document.querySelector("[data-name='file-${id}']") ?? document.querySelector("[data-name='part-${id}']")).click()`); await page.until(`document.querySelector("[data-panel='${id}']")`, `the panel of ${id}`); };
    const SHOWN = `[document.querySelectorAll(".model tr.file").length, [...document.querySelectorAll(".model tr.file.here b")].map(b => b.textContent), [...document.querySelectorAll(".part.here b")].map(b => b.textContent)]`;
    await page.until(`document.querySelectorAll(".family").length === 4 && document.querySelector("[data-name='kind-qwen4-35b-swift'] .check-sign") && ${looked}`, "the models' screen");
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".screen .notice")].filter(n => !n.closest(".model")).length, ...[".family", ".kind"].map(tabs => [...document.querySelectorAll(tabs)].map(b => [b.title.split(":")[0], b.firstChild.textContent, !!b.querySelector(".check-sign")]))]`),
        [0, [["Qwen4-35B-A3B", "Qwen4", true], ["Muse-Glimmer-1.5-30B", "Muse Glimmer 1.5", false], ["NemoChonk-Nano-95B-A7B-Preview", "NemoChonk-Nano", false], ["Qwen3.8-Flash-Next", "Qwen3.8-Flash-Next", true]],
            [["Qwen4-35B-A3B", "Original", true], ["Qwen4-35B-A3B-GSQ-RCO", "GSQ-RCO", false], ["Qwen4-35B-A3B-Uncensored", "Uncensored", false], ["Swift-Qwen4-35B-A3B", "Swift", true]]]);
    // The model shown is the first with a file here: a row a file, under its name within the model, and its file here in
    // the panel under its whole name, with what can be done to it. The picks are files that fit this PC.
    assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name='family-qwen4-35b']").getAttribute("aria-pressed"), ${SHOWN}, document.querySelector(".file-panel h2").textContent, [...document.querySelectorAll(".file-panel .file-tools .btn")].map(b => b.textContent),
        [...document.querySelectorAll(".model-pick .pick-kind")].map(k => k.textContent), document.querySelector("[data-name=pick-smallest] .pick-name").textContent, document.querySelector(".models-pc").textContent.startsWith("This PC: ")]`),
        ["true", [13, ["UD-IQ4_XS"], []], "Qwen4-35B-A3B-UD-IQ4_XS", ["Check", "Delete"], ["Fastest here", "Nearest the 8-bit file", "Smallest that fits"], "Qwen4-35B-A3B-UD-IQ2_XXS", true]);
    assert.ok(await page.run(`document.querySelector(".mfiles").getBoundingClientRect().top < innerHeight / 2`), "the table begins in the window's upper half, everything over it in view");
    // In the panel: what an extra gives; for a file made on this PC from another, how it is made, and in its row what it
    // is made from while that is not here; for a file here that shares a part with another file here, which part, with
    // which, and what a delete frees (Delete's title too), and the folder's total counts that part once (155 GB, not
    // 166). A model with a file here says which extras its starts would go without, with a button that downloads them;
    // the uncensored copy's, the GSQ-RCO builds' and Swift's name the stock model's.
    const more = async id => { await shown(id); return page.run(`(() => { const m = document.querySelector(".file-panel .file-more"); return m && [m.querySelector("p").textContent.split(" ").slice(0, 4).join(" "), m.querySelectorAll("p").length]; })()`); };
    const mores = [];
    for (const id of ["mtp-Qwen4-35B-A3B-Q4_0", "mmproj-F16", "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL", "Qwen4-35B-A3B-UD-IQ4_XS"]) mores.push(await more(id));
    await family("flash-next");
    assert.deepStrictEqual(await page.run(SHOWN), [2, ["IQ4_NL"], ["the drafting head", "the vision file"]]);
    mores.push(await more("Qwen3.8-Flash-Next-IQ4_NL"));
    assert.deepStrictEqual(mores, [["A smaller copy of", 2], ["Lets the model see", 1], ["Not downloaded: Keyhole makes", 1], ["Its second part (12", 1], null]);
    const shared = async id => { await shown(id); return page.run(`[document.querySelector(".file-panel .file-shared").textContent, document.querySelector("[data-name='delete-${id}']").title]`); };
    await family("qwen4-35b");
    const ours = await shared("Qwen4-35B-A3B-UD-IQ4_XS");
    await family("qwen4-35b-swift");
    assert.deepStrictEqual(await page.run(SHOWN), [7, ["IQ4_XS"], []]);
    assert.deepStrictEqual([ours, await shared("Swift-Qwen4-35B-A3B-IQ4_XS"), await page.run(`document.querySelector(".models-folder span:last-child").textContent`)],
        [["Its second part (12 GB) is shared with Swift-Qwen4-35B-A3B-IQ4_XS: Delete frees 21 GB, and that file keeps it.", "Delete the file's shards from this PC: frees 21 GB; the part it shares stays for the other file"],
            ["Its second part (12 GB) is shared with Qwen4-35B-A3B-UD-IQ4_XS: Delete frees 21 GB, and that file keeps it.", "Delete the file's shards from this PC: frees 21 GB; the part it shares stays for the other file"],
            "· 3 files here, 155 GB"]);
    // Swift's table names its publisher's own distances, from the BF16 parent; the stock model's, the 8-bit file's.
    assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name='sort-near']").textContent, document.querySelector("[data-file='Swift-Qwen4-35B-A3B-IQ4_XS'] .file-near").textContent]`), ["From BF16", "KLD 0.0668"]);
    // The extras stand on the tab of every kind, for each uses the original's; where a file of the kind is here, a line says what its starts lack without them.
    const without = "Without the drafting head, replies come slower; without the vision file, the model does not see pictures. Download them, 2.9 GB", extrasLines = [], strips = [];
    for (const id of ["qwen4-35b", "qwen4-35b-gsq", "qwen4-35b-unc", "qwen4-35b-swift", "flash-next", "nemochonk", "nemochonk-unc", "muse-glimmer", "muse-glimmer-unc"]) {
        await family(id);
        extrasLines.push(await page.run(`document.querySelector(".model-extras")?.textContent ?? null`));
        strips.push(await page.run(`[...document.querySelectorAll(".parts-strip .part b")].map(b => b.textContent).join(", ")`));
    }
    assert.deepStrictEqual(extrasLines, [without, null, null, without, null, null, null, null, null]);
    const [ofQwen, ofNemo] = ["the drafting head, the drafting head's 4-bit copy, the vision file", "the drafting head, the vision file"];
    assert.deepStrictEqual(strips, [ofQwen, ofQwen, ofQwen, ofQwen, strips[4], ofNemo, ofNemo, "the draft model, the vision file", "the draft model, the vision file"]);
    // One of them shows in the panel, as the original's, and the tab stays.
    await family("qwen4-35b-swift");
    await page.run(`document.querySelector("[data-name='part-mmproj-F16']").click()`);
    await page.until(`document.querySelector("[data-panel='mmproj-F16']")`, "the vision file's panel");
    assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name='kind-qwen4-35b-swift']").getAttribute("aria-pressed"), document.querySelector(".file-panel .panel-kind").textContent, document.querySelectorAll(".model tr.file").length]`), ["true", "Qwen4-35B-A3B, a part of it", 7]);
    // Files that another program has here already (app/models/elsewhere.mjs; here Hugging Face's cache, of a home of the
    // check's own): a line names them, with Use it, and so do the file's row or its panel; what a download would fetch does
    // not count them. One whose bytes are others is read, not used, and said so. Import from a folder looks through a folder
    // the person names, and says where it has nothing.
    {
        const were = { USERPROFILE: process.env.USERPROFILE, HOME: process.env.HOME, KEYHOLE_ELSEWHERE: process.env.KEYHOLE_ELSEWHERE }, hub = path.join(box.home, ".cache", "huggingface", "hub"), empty = path.join(box.home, "empty");
        Object.assign(process.env, { USERPROFILE: box.home, HOME: box.home, KEYHOLE_ELSEWHERE: "" });
        fs.mkdirSync(empty);
        sparse(hub, { "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/1/mmproj-F16.gguf": 899283200, "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/1/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": ITEMS.find(i => i.id === "Qwen4-35B-A3B-UD-Q4_K_M").shards[0].size });
        const FOUND = `document.querySelector("[data-name=models-found]")`, words = q => page.run(`document.querySelector(${JSON.stringify(q)})?.textContent ?? null`);
        await family("qwen4-35b");
        await lookAgain();
        await page.until(FOUND, "the files another program has");
        // The file whose second part is UD-IQ4_XS's, here, and its first in the cache: whole on this PC, as the vision file is.
        assert.deepStrictEqual([await words("[data-name=models-found]"), await words("[data-name='get-Qwen4-35B-A3B-UD-Q4_K_M']"), await words(".model-extras")],
            ["Already on this PC, in the Hugging Face cache: Qwen4-35B-A3B-UD-Q4_K_M and the vision file of Qwen4-35B-A3B. No download needed. Use them", "Use it",
                "Without the drafting head, replies come slower; without the vision file, the model does not see pictures. Download them, 2.0 GB"]);
        await page.run(`document.querySelector("[data-name='found-mmproj-F16']").click()`);
        await page.until(`document.querySelector("[data-panel='mmproj-F16']")`, "the panel of the vision file");
        assert.deepStrictEqual([await words(".file-panel .file-state"), await page.run(`[...document.querySelectorAll(".panel-facts dd")][1].textContent`)], ["already on this PCUse it", "nothing: it is in the Hugging Face cache, already here"]);
        // A file whose parts are in two places says so of each.
        await shown("Qwen4-35B-A3B-UD-Q4_K_M");
        assert.strictEqual(await page.run(`[...document.querySelectorAll(".panel-facts dd")][1].textContent`), "nothing: its first part is in the Hugging Face cache and its second part is Qwen4-35B-A3B-UD-IQ4_XS's, already here");
        await shown("mmproj-F16");
        await shot("7d-models-found-dark");
        await page.run(`document.querySelector("[data-name='use-it-mmproj-F16']").click()`);
        await page.until(`document.querySelector(".file-panel .file-said")`, "the check of its bytes");
        assert.ok((await words(".file-panel .file-said")).endsWith("mmproj-F16.gguf is not the mmproj-F16.gguf expected (its SHA-256 differs), so it was not used: start the download to fetch it"), await words(".file-panel .file-said"));
        assert.strictEqual(await words("[data-name=models-found]"), "Already on this PC, in the Hugging Face cache: Qwen4-35B-A3B-UD-Q4_K_M. No download needed. Use it");
        await page.run(`(() => { const real = window.fetch; window.fetch = (at, o) => String(at).endsWith("/api/app/pick") ? Promise.resolve(new Response(${JSON.stringify(JSON.stringify({ folder: empty }))}, { status: 200 })) : real(at, o); document.querySelector("[data-name=import-models]").click(); setTimeout(() => (window.fetch = real), 500); })()`);
        await page.until(`/^No file/.test(document.querySelector("[data-name=import-told]")?.textContent)`, "what the folder has");
        assert.strictEqual(await words("[data-name=import-told]"), `No file of a model that Keyhole runs is in ${fs.realpathSync.native(empty)}.`);
        // A file there of a model that Keyhole runs and that is not in the list is offered; added, it has a tab beside the families, and its panel leads to the Start
        // page with it chosen: the same card, with what it would be started with. Taken off the list there, it is gone from both, and the file stays.
        const theirs = path.join(empty, "Muse-Glimmer-1.5-30B-RP-Q4_K_M.gguf");
        sparse(empty, { "Muse-Glimmer-1.5-30B-RP-Q4_K_M.gguf": 11.14e9 });
        { const f = fs.openSync(theirs, "r+"); fs.writeSync(f, "muse"); fs.closeSync(f); }
        await page.run(`(() => { const real = window.fetch; window.fetch = (at, o) => String(at).endsWith("/api/app/pick") ? Promise.resolve(new Response(${JSON.stringify(JSON.stringify({ folder: empty }))}, { status: 200 })) : real(at, o); document.querySelector("[data-name=import-models]").click(); setTimeout(() => (window.fetch = real), 500); })()`);
        await page.until(`document.querySelector("[data-name=add-offered]")`, "the file offered");
        assert.strictEqual(await words("[data-name=models-offered]"), `In ${fs.realpathSync.native(empty)}, and not in the list: Muse-Glimmer-1.5-30B-RP-Q4_K_M. Add itNot now`);
        await page.run(`document.querySelector("[data-name=add-offered]").click()`);
        await page.until(`document.querySelector(".file-panel [data-name=own-start]") && !document.querySelector("[data-name=models-offered]")`, "the file added, and shown");
        assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name=family-own]").getAttribute("aria-pressed"), [...document.querySelectorAll(".mfiles tbody tr")].map(r => [...r.children].map(c => c.textContent)), document.querySelector(".file-panel h2").textContent, document.querySelectorAll(".parts-strip, .model-pick, .kind").length]`),
            ["true", [["Muse-Glimmer-1.5-30B-RP-Q4_K_MMuse-Glimmer-1.5-30B", "11 GB", await page.run(`document.querySelector(".mfiles .file-fit").textContent`), "here"]], "Muse-Glimmer-1.5-30B-RP-Q4_K_M", 0]);
        // One that the host does not take off the list, since it is the one that runs, stays in the panel with why; no other file's panel says it.
        const second = path.join(empty, "Muse-Glimmer-1.5-30B-Tales-Q4_K_M.gguf"), SAID = `[document.querySelector(".file-panel h2").textContent, document.querySelector(".file-panel .file-said")?.textContent ?? ""]`;
        fs.writeFileSync(second, "muse");
        assert.strictEqual(await asHost("/api/app/own-add", { file: second }), 200);
        await page.until(`document.querySelectorAll(".mfiles tbody tr").length === 2`, "a second file of one's own");
        await page.run(`document.querySelectorAll(".mfiles tbody .file-pick")[1].click()`);
        await page.run(`(() => { const real = window.fetch; window.fetch = (at, o) => String(at).endsWith("/api/app/own-delete") ? Promise.resolve(new Response('{"error":"it is the model that runs now: stop it first"}', { status: 409 })) : real(at, o); document.querySelector("[data-name=own-remove]").click(); setTimeout(() => (window.fetch = real), 200); })()`);
        await page.until(`document.querySelector(".file-panel .file-said")`, "the refusal");
        assert.deepStrictEqual(await page.run(SAID), ["Muse-Glimmer-1.5-30B-Tales-Q4_K_M", "it is the model that runs now: stop it first."]);
        await sleep(300);
        await page.run(`document.querySelectorAll(".mfiles tbody .file-pick")[0].click()`);
        assert.deepStrictEqual(await page.run(SAID), ["Muse-Glimmer-1.5-30B-RP-Q4_K_M", ""]);
        await page.run(`document.querySelectorAll(".mfiles tbody .file-pick")[1].click()`);
        await page.run(`document.querySelector("[data-name=own-remove]").click()`);
        await page.until(`document.querySelectorAll(".mfiles tbody tr").length === 1`, "the second file off the list");
        await page.run(`document.querySelector(".file-panel [data-name=own-start]").click()`);
        await page.until(`document.querySelector("[data-name=own-change]")`, "the Start page with it");
        assert.deepStrictEqual(await page.run(`[document.querySelector("[data-name=file]").selectedOptions[0].textContent, document.querySelector("[data-name=file]").selectedOptions[0].parentElement.label, [[...document.querySelector("[data-name=file]").options].at(-1).textContent, document.querySelector(".file-choice [data-name=own-add]").textContent].join(", "),
            document.querySelector(".file-facts").textContent, document.querySelector(".own-beside").textContent, document.querySelectorAll(".spread").length, document.querySelector("[data-name=start]").disabled, [...document.querySelectorAll("[data-name^=effort-]")].map(b => b.textContent)]`),
            ["Muse-Glimmer-1.5-30B-RP-Q4_K_M", "Your own files", "Muse-Glimmer-1.5-30B-RP-Q4_K_M, Add a file…", "11 GB · Muse-Glimmer-1.5-30B · IQ3_XXS and Q4_K", "draft model none found · vision file none found · Change…", 1, false, ["low", "medium", "high", "xhigh"]]);
        await page.run(clickText(".place", "Settings"));
        await page.until(`document.querySelector(".settings-screen")`, "the Settings for it");
        assert.strictEqual(await page.run(`document.querySelector(".settings-for b")?.textContent`), "Muse-Glimmer-1.5-30B-RP-Q4_K_M, exact");
        await page.run(clickText(".place", "Engine"));
        await page.until(`document.querySelector("[data-name=own-change]")`, "the Start page with it again");
        await page.run(`document.querySelector("[data-name=own-change]").click()`);
        await page.until(`document.querySelector("[data-name=own-delete]")`, "the fold of its files");
        assert.deepStrictEqual(await page.run(contrast([".own-beside", ".own .field-row > span", ".own-at", ".own button"])), []);
        await page.run(`document.querySelector("[data-name=own-delete]").click()`);
        await page.until(`![...document.querySelector("[data-name=file]").options].some(o => o.value.startsWith("own:"))`, "the list without it");
        assert.ok(fs.existsSync(theirs));
        fs.rmSync(theirs);
        await pick("file", "Qwen3.8-Flash-Next-IQ4_NL"); // the start that was chosen before, for what follows
        await page.until(CHOSEN, "its modes");
        await pick("mode", "qwen");
        await page.run(clickText(".place", "Models"));
        await page.until(`document.querySelector(".family") && !document.querySelector("[data-name=family-own]")`, "the Models screen without the tab");
        await family("qwen4-35b");
        await page.run(`document.querySelector("[data-name=cancel-mmproj-F16]")?.click()`);
        fs.rmSync(hub, { recursive: true });
        for (const [name, was] of Object.entries(were)) if (was === undefined) delete process.env[name]; else process.env[name] = was;
        await lookAgain();
        await page.until(`!${FOUND}`, "the line to go");
        await family("nemochonk");
    }
    // NemoChonk-Nano's ten files: a row each with the score that its makers give it, where they do, and a panel with a Download.
    await shown("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL");
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".model tr.file")].map(r => [r.className, r.querySelector(".file-pick b").textContent, r.querySelector(".file-size").textContent, r.querySelector(".file-near").textContent, r.querySelector(".file-do").textContent]),
        document.querySelectorAll(".model tr.file .btn, .file-panel .btn").length, document.querySelector(".file-panel .file-state").textContent, [...document.querySelectorAll(".panel-facts dt")].map(t => t.textContent), document.querySelector(".model-about").textContent.startsWith("A preview by Mistral and NVIDIA: 95 billion weights")]`),
        [[["file chosen", "UD-Q4_K_XL", "53 GB", "as released", "Download"], ["file", "GSQ-RCO-IQ3_XXS", "37 GB", "99.8%", "Download"], ["file", "GSQ-RCO-IQ3_S", "40 GB", "99.9%", "Download"], ["file", "GSQ-RCO-IQ2_S", "34 GB", "98.7%", "Download"], ["file", "GSQ-RCO-IQ2_XS", "31 GB", "95.0%", "Download"], ["file", "GSQ-RCO-IQ2_XXS", "28 GB", "95.8%", "Download"],
            ["file", "UD-Q3_K_XL", "50 GB", "none given", "Download"], ["file", "UD-IQ3_XXS", "41 GB", "none given", "Download"], ["file", "UD-Q2_K_XL", "38 GB", "none given", "Download"], ["file", "UD-IQ2_XXS", "27 GB", "none given", "Download"]], 11, "Download", ["Size on disk", "To download", "Score kept", "Speed", "Packing", "Start word", "From"], true]);
    await family("qwen4-35b");
    const stateOf = async id => { await shown(id); return page.run(`document.querySelector(".file-panel .file-state").textContent`); };
    assert.deepStrictEqual([await stateOf("mtp-Qwen4-35B-A3B-Q4_0"), await stateOf("Qwen4-35B-A3B-Q8_0-experts-IQ4_NL"), await page.run(`[document.querySelector("[data-name='sort-near']").textContent, ...["Qwen4-35B-A3B-Q8_0-experts-IQ4_NL", "Qwen4-35B-A3B-Q8_0", "Qwen4-35B-A3B-UD-IQ4_XS"].map(id => document.querySelector("[data-file='" + id + "'] .file-do").textContent)]`)],
        ["needs the drafting head first", "needs Qwen4-35B-A3B-Q8_0 first", ["From 8-bit", "needs Q8_0", "Download", "here"]]);
    // The table narrowed to the files here, and sorted by size: the smallest first, then the largest.
    await page.run(`${field("only-here")}.click()`);
    await page.until(`document.querySelectorAll(".model tr.file").length === 1`, "the files here alone");
    assert.strictEqual(await page.run(`document.querySelector(".files-count").textContent`), "1 of 13 files");
    await page.run(`${field("only-all")}.click()`);
    await page.until(`document.querySelectorAll(".model tr.file").length === 13`, "every file again");
    const firstRow = `document.querySelector(".model tr.file").dataset.file`;
    await page.run(`${field("sort-size")}.click()`);
    await page.until(`${firstRow} === "Qwen4-35B-A3B-UD-IQ2_XXS"`, "the smallest file first");
    await page.run(`${field("sort-size")}.click()`);
    await page.until(`${firstRow} === "Qwen4-35B-A3B-Q8_0"`, "the largest file first");
    await page.run(`${field("sort-size")}.click()`);
    // A download that came in part (a part of its first shard here): how much came, Resume and Cancel; Cancel deletes it.
    const part = path.join(ud, "Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf.part");
    sparse(ud, { [path.basename(part)]: 5e9 });
    await lookAgain();
    const Q5 = `document.querySelector("[data-file='Qwen4-35B-A3B-UD-Q5_K_M']")`;
    await shown("Qwen4-35B-A3B-UD-Q5_K_M");
    await page.until(`document.querySelector(".file-panel .file-state")?.textContent.startsWith("paused at")`, "the part of a download");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".file-panel .file-state .muted").textContent, [...document.querySelectorAll(".file-panel .file-state .btn")].map(b => b.textContent), ${Q5}.querySelector(".check-sign").className, ${Q5}.querySelector(".file-do").textContent]`),
        ["paused at 5.0 GB of 42 GB", ["Resume", "Cancel"], "check-sign some", "paused"]);
    assert.strictEqual(await page.run(`[...document.querySelectorAll(".panel-facts dt")].find(t => t.textContent === "To download").nextSibling.textContent`), "37 GB"); // less the part that came
    await page.run(`${field("cancel-Qwen4-35B-A3B-UD-Q5_K_M")}.click()`);
    await page.until(`${field("download-Qwen4-35B-A3B-UD-Q5_K_M")}`, "the download cancelled");
    assert.strictEqual(fs.existsSync(part), false);
    // A file whole here in its earlier release, whose second part the newer one kept: no download stopped there, so the row says what it is and the panel offers the
    // newer release, not to go on.
    const XL = "Qwen4-35B-A3B-UD-Q4_K_XL", releasedBefore = ITEMS.find(i => i.id === XL).shards.map(s => [s.name, s.older?.[0].size ?? s.size]);
    sparse(ud, Object.fromEntries(releasedBefore));
    await lookAgain();
    await shown(XL);
    await page.until(`document.querySelector(".file-panel .file-state")?.textContent.startsWith("an earlier release")`, "the earlier release said");
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".file-panel .file-state .btn")].map(b => b.textContent), document.querySelector("[data-file='${XL}'] .file-do").textContent]`), [["Update"], "an earlier release"]);
    await page.run(`${field("check-" + XL)}.click()`);
    await page.until(`/^checking: \\d+%/.test(document.querySelector(".file-panel .file-state").textContent)`, "its check");
    assert.deepStrictEqual(await page.run(`[...document.querySelectorAll(".file-panel .file-state .btn")].map(b => b.textContent)`), ["Stop"]); // no download to pause or to cancel
    await page.run(`${field("stop-" + XL)}.click()`);
    await page.until(`document.querySelector(".file-panel .file-state").textContent.startsWith("an earlier release")`, "the check stopped");
    // A file whose check found other bytes, and extras whose download failed or stopped: the row and the extras' buttons say it, as the panel does.
    assert.deepStrictEqual(await page.run(`import("/ui/page.js").then(({ page, redraw }) => {
        const was = page.state.app, app = page.state.app = structuredClone(was), item = id => app.models.find(i => i.id === id), says = s => document.querySelector(s).textContent;
        item("Qwen4-35B-A3B-UD-IQ4_XS").job = { state: "error", bad: ["a part"], error: "a part differs" };
        Object.assign(item("mtp-Qwen4-35B-A3B-Q8_0"), { here: true, older: true, got: 9, part: 9 });
        item("mmproj-F16").job = { state: "error", error: "no answer" };
        redraw.screens();
        const all = ["[data-file='Qwen4-35B-A3B-UD-IQ4_XS'] .file-do", "[data-name='part-mtp-Qwen4-35B-A3B-Q8_0'] > :last-child", "[data-name='part-mmproj-F16'] > :last-child"].map(says);
        page.state.app = was;
        redraw.screens();
        return all; })`), ["damaged", "paused", "failed"]);
    for (const [name] of releasedBefore) fs.rmSync(path.join(ud, name));
    await lookAgain();
    // Every part of the screen drawn, a file that reads the drive in the panel: each text against its ground, in both looks.
    const MODELS = [".screen h1", ".lede", ".models-folder", ".models-folder .path", ".models-pc", ".pick-kind", ".pick-name", ".pick-says", ".family", ".family .count", ".kind", ".kind .count", ".model-about", ".only", ".files-count", ".mfiles thead th", ".col-sort",
        ".file-pick b", ".file-size", ".near .num", ".near-words", ".ram-words span", ".file-brief", ".model .btn", ".fit", ".tag", ".panel-kind", ".file-panel h2", ".file-state", ".panel-fit .line", ".panel-fit .line .num", ".panel-fit .note",
        ".panel-facts dt", ".panel-facts dd", ".file-quant code", ".model-extras", ".model-extras .btn", ".part", ".part .num", ".screen h2", ".check b", ".check .says"];
    await shown("Qwen4-35B-A3B-Q8_0");
    assert.deepStrictEqual(await page.run(`[/^Uses \\d+ GB of RAM and reads \\d+ GB from the drive$/.test(document.querySelector(".panel-fit .fit").textContent), [...document.querySelectorAll(".panel-fit .line")].map(l => l.firstChild.textContent),
        /^\\d+ GB RAM\\+ \\d+ GB drive$/.test(document.querySelector("[data-file='Qwen4-35B-A3B-Q8_0'] .ram-words").textContent)]`),
        [true, ["Experts in VRAM", "RAM locked for experts", "Drive"], true]);
    assert.deepStrictEqual(await page.run(contrast(MODELS)), []);
    await shot("7-models-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(MODELS)), []);
    await shot("7b-models-light");
    // Where the table and the panel cannot sit side by side, the panel is over the table, and a file shown is in view.
    await page.resize(900, 900);
    await page.run(`document.querySelector(".screen").scrollTop = 0`);
    await page.run(`document.querySelector("[data-name='file-Qwen4-35B-A3B-UD-Q4_K_M']").click()`);
    await page.until(`(() => { const p = document.querySelector("[data-panel='Qwen4-35B-A3B-UD-Q4_K_M']"), r = p?.getBoundingClientRect(); return !!r && r.top >= 0 && r.top < innerHeight; })()`, "the panel in view at 900 pixels");
    assert.strictEqual(await page.run(`document.querySelector(".file-panel").getBoundingClientRect().bottom <= document.querySelector(".files-wrap").getBoundingClientRect().top`), true);
    await page.resize(1240, 900);
    await look("dark");
    await family("qwen4-35b-swift");
    await shown("Swift-Qwen4-35B-A3B-IQ4_XS");
    await shot("7c-models-shared-dark");
    // Swift's file gone again: UD-IQ4_XS keeps its second part, and no longer says it shares it.
    fs.rmSync(swift, { recursive: true });
    await lookAgain();
    await page.until(`!${SWIFT}.classList.contains("here") && ${looked}`, "Swift's file gone");
    await family("qwen4-35b");
    await shown("Qwen4-35B-A3B-UD-IQ4_XS");
    assert.strictEqual(await page.run(`!!document.querySelector(".file-shared")`), false);
    assert.ok(fs.existsSync(path.join(ud, "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")));
    await page.run(clickText(".place", "Engine"));

    // 5. The engine ends by itself: the top bar says so with the stop's lamp, and the Start page in the log's words. (A
    // start made from the Engine screen shows the chat once the engine answers; this one ends 0.3 s after it answers, so
    // the window may or may not have gone to the chat by then.)
    // First a start that cannot begin, for another program has its port: no engine ran, so the reason is the app's, and no log is offered.
    const taken = net.createServer(s => s.on("error", () => {}).end("HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}", () => s.destroy()));
    await new Promise(resolve => taken.listen(box.port, "127.0.0.1", resolve));
    await page.run(`${field("start")}.click()`);
    await page.until(`document.querySelector(".notice.bad")`, "the start refused");
    assert.strictEqual(await page.run(`document.querySelector(".notice.bad").textContent`), `The engine was not started: port ${box.port} already answers: another server runs there (this engine in another window, or another program). Close it and start again.`);
    taken.close();
    process.env.FAKE_END_MS = "300";
    await page.run(`${field("start")}.click()`);
    await page.until(`document.querySelector(".top-state .state").textContent !== "Stopped by itself"`, "the next start");
    await page.until(`document.querySelector(".top-state .state").textContent === "Stopped by itself"`, "the engine's own end");
    delete process.env.FAKE_END_MS;
    if (await page.run(`document.querySelector(".screen").hidden`)) await page.run(clickText(".place", "Engine"));
    await page.until(`document.querySelector(".notice.bad")`, "the Start page's word of the end");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".top-state .lamp").className, document.querySelector(".notice.bad").textContent]`), ["lamp stop", "The engine stopped by itself. The GPU's driver reset the GPU while the engine ran, and the engine lost it: nothing is wrong with the model's files. "
        + "Start again. If it happens again at the same point, update the GPU's driver, and close what else uses the GPU. Its log's last word: the device was lost. Open the log"]);
    assert.deepStrictEqual(await page.run(contrast([".notice.bad", ".notice.bad .said-words", ".top-state .state"])), []);
    await shot("8-start-ended-dark");

    // 6. The settings: a change is kept at once, one its rule refuses is said under its row (the RAM's, on the Start
    // page); the Settings screen finds a setting by its words (/ and Ctrl+F put the focus in its filter, Enter goes to
    // the first one found, Esc empties it and a second Esc goes back to the chat); the look follows its setting; what a
    // setting does is its title, and two lines under it, all of it while it holds the focus; all back to defaults takes
    // a second click.
    const most = ramMost(os.totalmem()), kept = 20; // all of the PC's RAM but 4 GB, 28 of 32 (pc32.mjs); and a figure under it that is not the file's own
    await pick("ramGb", kept);
    await page.until(`${field("ramGb")}?.value === "${kept}" && ${field("reset-ramGb")}`, `RAM kept at ${kept}`);
    assert.strictEqual(JSON.parse(fs.readFileSync(box.settings, "utf8")).ramGb, kept);
    await pick("ramGb", most + 2);
    await page.until(`document.querySelector(".setting-wrong")`, "the refusal");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".setting-wrong").textContent, ${field("ramGb")}.value, !!${field("ramGb")}.closest(".form")]`), [`Not changed: the RAM is a whole number from 8 to ${most}.`, String(kept), true]);
    await page.run(clickText(".place", "Settings"));
    await page.until(`document.querySelector(".settings-screen") && document.activeElement === document.querySelector(".screen")`, "the Settings screen");
    await page.key("/", "/");
    assert.strictEqual(await page.run(`document.activeElement.dataset.name`), "settings-filter");
    await page.run(`(() => { const f = ${field("settings-filter")}; f.value = "vram"; f.dispatchEvent(new Event("input")); })()`);
    assert.deepStrictEqual(await page.run(`[/^\\d+ of \\d+ settings$/.test(document.querySelector(".settings-count").textContent), [...document.querySelectorAll(".settings-screen .setting:not([hidden])")].map(r => r.dataset.key).includes("vramGb"),
        [...document.querySelectorAll(".settings-screen .setting:not([hidden])")].every(r => r.dataset.find.includes("vram")), document.querySelector("[data-key=vramGb] .setting-label mark")?.textContent, document.querySelectorAll(".setting-group:not([hidden])").length < 5]`),
        [true, true, true, "VRAM", true]);
    await shot("8b-settings-found-dark");
    await page.key("Enter", "\r");
    assert.strictEqual(await page.run(`document.activeElement.closest(".setting:not([hidden])")?.dataset.find.includes("vram")`), true);
    // A setting under Advanced is found too, its fold opened while the filter holds it, and closed again once it is emptied.
    await page.run(`${field("settings-filter")}.focus()`);
    await page.run(`(() => { const f = ${field("settings-filter")}; f.value = "shed"; f.dispatchEvent(new Event("input")); })()`);
    assert.deepStrictEqual(await page.run(`[document.querySelector("details.advanced").open, [...document.querySelectorAll(".settings-screen .setting:not([hidden])")].map(r => r.dataset.key)]`), [true, ["shed", "shedWhole"]]);
    await page.key("Escape");
    assert.strictEqual(await page.run(`document.querySelector("details.advanced").open`), false);
    await page.run(`(() => { const f = ${field("settings-filter")}; f.value = "vram"; f.dispatchEvent(new Event("input")); })()`);
    await page.key("Escape");
    assert.deepStrictEqual(await page.run(`[${field("settings-filter")}.value, document.querySelector(".screen").hidden, document.querySelectorAll(".settings-screen .setting[hidden]:not([data-elsewhere])").length, document.querySelectorAll(".settings-screen mark").length]`), ["", false, 0, 0]);
    await page.run(`(() => { ${field("settings-filter")}.blur(); document.dispatchEvent(new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true, cancelable: true })); })()`);
    assert.strictEqual(await page.run(`document.activeElement.dataset.name`), "settings-filter");
    await page.run(`(() => { const f = ${field("settings-filter")}; f.value = "no setting has these"; f.dispatchEvent(new Event("input")); })()`);
    assert.deepStrictEqual(await page.run(`[document.querySelector(".settings-none").hidden, document.querySelector(".settings-count").textContent.startsWith("0 of ")]`), [false, true]);
    await page.key("Escape");
    await page.key("Escape");
    assert.strictEqual(await page.run(`document.querySelector(".screen").hidden`), true);
    await page.run(clickText(".place", "Settings"));
    await page.until(`document.querySelector(".settings-screen")`, "the Settings screen again");
    // The RAM changed above: its row has the mark, its default and its own reset; a setting that waits for the engine's
    // next start has the tag, one taken at the next message has none.
    assert.deepStrictEqual(await page.run(`[(r => [r.classList.contains("changed"), /^default \\d+ GB$/.test(r.querySelector(".setting-was > span").textContent), r.querySelector(".setting-was .reset").textContent, r.querySelector(".next-start")?.textContent])(document.querySelector(".settings-screen [data-key=ramGb]")),
        (r => [r.classList.contains("changed"), !!r.querySelector(".next-start, .reset")])(document.querySelector(".settings-screen [data-key=showPreview]"))]`), [[true, true, "reset", "next start"], [false, false]]);
    assert.deepStrictEqual(await page.run(contrast(SETTINGS)), []);
    await shot("8c-settings-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(SETTINGS)), []);
    await shot("8d-settings-light");
    await look("dark");
    await pick("look", "light");
    await page.until(`document.documentElement.dataset.theme === "light"`, "the light look");
    await pick("look", "system");
    await page.until(`!document.documentElement.dataset.theme`, "the system's look");
    await pick("look", "dark");
    await page.until(`document.documentElement.dataset.theme === "dark"`, "the dark look");
    const SAYS = `document.querySelector("#says-vramGb")`, MORE = field("more-vramGb"), REST = `getComputedStyle(document.querySelector("[data-key=vramGb] .says-rest")).display`;
    // This PC's own values (app/fit.mjs): a number in the RAM's field, the VRAM's shown in its field and said in what the
    // setting says, where this PC has a GPU the app reads (pc.mjs); where it has none, as GitHub's runners, the VRAM's
    // default is none and its field empty. What a setting does shows its first sentence; the rest opens on "more", by
    // the keyboard too, and closes again.
    // This PC's GPU as the app read it (app.mjs, `pc`, in the first line of its stream of events), not read again here: a
    // second look can answer otherwise (on Linux the engine's look at the GPU can outlast its 10 s on a busy runner).
    const card = await page.run(`(async () => {
        const r = await fetch("/api/events", { headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole") } }), reader = r.body.getReader(), words = new TextDecoder();
        let text = "";
        while (!text.includes("\\n")) { const { value, done } = await reader.read(); if (done) break; text += words.decode(value, { stream: true }); }
        reader.cancel();
        return JSON.parse(text.slice(0, text.indexOf("\\n"))).app?.pc?.gpu?.bytes > 0;
    })()`);
    assert.deepStrictEqual(await page.run(`[${SAYS}.textContent.replace(/Auto on this PC: [\\d.]+ GB/, "Auto on this PC: N GB"), ${field("vramGb")}.getAttribute("aria-describedby"), ${field("vramGb")}.closest(".setting").title === ${SAYS}.textContent,
        /^\\d+$/.test(${field("ramGb")}.value) && (${card} ? /^[\\d.]+$/.test(${field("vramGb")}.value) && ${field("vramGb")}.classList.contains("is-default")
            : ${field("vramGb")}.value === "" && ${field("vramGb")}.placeholder === "none (all the driver gives)"),
        document.querySelector("[data-key=vramGb] .says-first").textContent, ${REST}, ${MORE}.getAttribute("aria-expanded")]`),
        [`A cap on the VRAM the experts may take (--vram-gb): 9 GB hold 3,255. Fewer experts in VRAM is slower; it leaves VRAM to another program. ${card ? "Auto on this PC: N GB" : "Default none (all the driver gives)"}; 1 to 16.`, "says-vramGb", true, true,
            "A cap on the VRAM the experts may take (--vram-gb): 9 GB hold 3,255.", "none", "false"]);
    await page.run(`${MORE}.focus()`);
    await page.key(" ", " ");
    assert.deepStrictEqual(await page.run(`[${REST}, ${MORE}.getAttribute("aria-expanded"), ${MORE}.textContent, document.activeElement === ${MORE}]`), ["inline", "true", "less", true]);
    await page.key(" ", " ");
    assert.deepStrictEqual(await page.run(`[${REST}, ${MORE}.textContent]`), ["none", "more"]);
    await page.run(`${MORE}.blur()`);
    // The app's state moves while the person uses the screen: an engine gets ready, a chat is kept, a file is looked at; here another setting changes. Scrolled meanwhile, the screen is drawn
    // after it, whole, and what the filter found stays found.
    const WHOLE = `[document.querySelector(".screen > *").classList.contains("settings-screen"), document.querySelector(".settings-count").textContent, [...document.querySelectorAll(".setting:not([hidden])")].map(r => r.dataset.key).join()]`;
    const moves = async pickSkills => { await page.run(`window.old = document.querySelector(".screen > *")`); assert.strictEqual(await asHost("/api/app/settings", { set: { pickSkills } }), 200); };
    await find("the");
    const whole = await page.run(WHOLE);
    await page.run(`document.querySelector(".screen").scrollTop += 60`);
    await sleep(50);
    await moves(true);
    await page.until(`!window.old.isConnected`, "the screen drawn again");
    assert.deepStrictEqual(await page.run(WHOLE), whole);
    await find("");
    // A number half typed stays as it is, and is given whole at Enter: the first figure alone would be refused, and the second then go behind the old number.
    await page.run(`(() => { const f = ${field("ramGb")}; f.focus(); f.select(); })()`);
    await page.key("1", "1");
    await moves(false);
    await sleep(500);
    await page.key("9", "9");
    assert.strictEqual(await page.run(`${field("ramGb")}.value`), "19");
    await page.key("Enter", "\r");
    await page.until(`!window.old.isConnected && !${field("reset-pickSkills")} && ${field("ramGb")}.value === "19"`, "the number given, and what waited for it drawn");
    assert.strictEqual(JSON.parse(fs.readFileSync(box.settings, "utf8")).ramGb, 19);
    await page.run(`document.activeElement.blur()`);
    // A further switch keeps its name and its value while it is being added, and after a refusal.
    const SWITCH = `[${field("switch-name")}.value, ${field("switch-value")}.value]`;
    await page.run(`(() => { const n = ${field("switch-name")}, v = ${field("switch-value")}; n.value = "KEYHOLE_PARK"; n.dispatchEvent(new Event("change")); v.value = "3 4"; v.dispatchEvent(new Event("input")); })()`);
    await moves(true);
    await page.until(`!window.old.isConnected`, "the screen drawn again around the switch");
    assert.deepStrictEqual(await page.run(SWITCH), ["KEYHOLE_PARK", "3 4"]);
    await page.run(`${field("switch-add")}.click()`);
    await page.until(`document.querySelector("[data-key=switches] .setting-wrong") && ${SWITCH}.join("=") === "KEYHOLE_PARK=3 4"`, "the value refused, and kept to be mended");
    await page.run(`(() => { const v = ${field("switch-value")}; v.value = "3"; v.dispatchEvent(new Event("input")); ${field("switch-add")}.click(); })()`);
    await page.until(`document.querySelector(".switch-line code")?.textContent === "KEYHOLE_PARK=3" && ${SWITCH}.join("=") === "KEYHOLE_KV16="`, "the switch added");
    await page.run(`document.querySelector(".switch-line .link").click()`);
    await page.until(`!document.querySelector(".switch-line code")`, "the switch removed");
    // Another screen opens at once and at its top, though this one is scrolled and has words selected.
    for (const [place, title] of [["Models", "Models"], ["Settings", "Settings"], ["Benchmark", "Benchmark"], ["Settings", "Settings"]]) {
        await page.run(`(() => { const r = document.createRange(), s = document.querySelector(".screen"); s.scrollTop = 200; r.selectNodeContents(s.querySelector("h2")); getSelection().removeAllRanges(); getSelection().addRange(r); })()`);
        await sleep(400);
        await page.run(clickText(".place", place));
        await page.until(`document.querySelector(".screen h1").textContent === ${JSON.stringify(title)}`, `the ${title} screen over a selection`, 40);
        assert.strictEqual(await page.run(`document.querySelector(".screen").scrollTop`), 0, title);
    }
    assert.deepStrictEqual(await page.run(`[...document.querySelector(".switch-line select").options].map(o => o.value)`), ["KEYHOLE_KV16", "KEYHOLE_KVRAM", "KEYHOLE_HEAD_ROOM", "KEYHOLE_HEAD_SEEN", "KEYHOLE_KQ_SHAPE", "KEYHOLE_MMA_FLOATS", "KEYHOLE_TURN", "KEYHOLE_SHARED", "KEYHOLE_ATTEND16", "KEYHOLE_RAW_RUNS", "KEYHOLE_WRITTEN", "KEYHOLE_SHED_PIN", "KEYHOLE_PARK", "KEYHOLE_SAMPLING", "KEYHOLE_SSD_LOG"]);
    await page.run(`${field("reset-all")}.click()`);
    await page.until(`/^all \\d+ to their defaults\\?$/.test(${field("reset-all")}.textContent)`, "the second click's question");
    await page.run(`${field("reset-all")}.click()`);
    await page.until(`!${field("reset-all")}`, "the defaults");
    assert.deepStrictEqual((({ ramGb, port, models }) => [ramGb ?? null, port, models])(JSON.parse(fs.readFileSync(box.settings, "utf8"))), [null, 8080, ""]);

    // 6b. The MCP servers (screens/mcp.js): a card over the settings' groups, folded where none is switched on, its line
    // saying how many there are. Claude Code's configuration (a scratch one) names a scripted server and one on the web;
    // switched on, the first starts at once and its row says its tools, which Tools lists. A server added by the form, and
    // one by a snippet pasted from a README, join the list as the app's own; the form shows no value of a variable, and a
    // value left empty keeps the one kept. The card's words keep their contrast in both looks.
    const fakeMcp = path.join(path.dirname(fileURLToPath(import.meta.url)), "fake-mcp.mjs"), ownFile = path.join(path.dirname(box.settings), "mcp-servers.json");
    fs.writeFileSync(path.join(box.home, "claude.json"), JSON.stringify({ mcpServers: { fake: { command: process.execPath, args: [fakeMcp, "small"] }, web: { type: "http", url: "https://example.com/mcp" } } }));
    assert.strictEqual(await asHost("/api/app/settings", { set: { mcp: [] } }), 200); // the page is told the servers anew
    await page.until(`document.querySelectorAll(".mcp-server").length === 2`, "the MCP card's servers");
    const ROWS = `[...document.querySelectorAll(".mcp-server")].map(r => [r.dataset.server, r.querySelector(".mcp-where").textContent, r.querySelector(".mcp-state").textContent])`;
    assert.deepStrictEqual(await page.run(`[document.querySelector(".mcp-card").open, document.querySelector(".mcp-card .card-note").textContent, ${ROWS}]`),
        [false, "0 of 2 on", [["fake", "Claude Code · program", "off"], ["web", "Claude Code · web", "off"]]]);
    await page.run(`document.querySelector(".mcp-card > summary").click()`);
    await page.run(`${field("mcp-on-fake")}.click()`);
    await page.until(`document.querySelector('.mcp-server[data-server="fake"]')?.classList.contains("ready")`, "the server switched on, ready");
    assert.strictEqual(await page.run(`document.querySelector(".mcp-card .card-note").textContent`), "1 of 2 on, 1 ready");
    assert.match(await page.run(`document.querySelector('.mcp-server[data-server="fake"] .mcp-state').textContent`), /^10 tools, [\d,]+ characters · offered as they are$/);
    await page.run(`${field("mcp-tools-fake")}.click()`);
    await page.until(`document.querySelectorAll(".mcp-tool-list li").length === 10`, "its tools listed");
    assert.match(await page.run(`document.querySelector(".mcp-tool-list li").textContent`), /^echo Give the text back\.$/);
    // Added by the form: a program with a variable whose value the page keeps only while it is typed.
    const type = (name, value) => page.run(`(() => { const f = ${field(name)}; f.value = ${JSON.stringify(value)}; f.dispatchEvent(new Event("input")); })()`);
    await page.run(`${field("mcp-add")}.click()`);
    await page.until(`${field("mcp-form")}`, "the form");
    await type("mcp-name", "mine");
    await type("mcp-command", process.execPath);
    await type("mcp-args", `${fakeMcp}\nsmall`);
    await page.run(`${field("mcp-env-add")}.click()`);
    await type("mcp-env-name-0", "FAKE_MCP_SECRET");
    await type("mcp-env-value-0", "typed-secret");
    await page.run(`${field("mcp-save")}.click()`);
    await page.until(`document.querySelector('.mcp-server[data-server="mine"]')`, "the server added");
    assert.deepStrictEqual([JSON.parse(fs.readFileSync(ownFile, "utf8")).mcpServers.mine, await page.run(`document.querySelector(".mcp-said").textContent`)],
        [{ type: "stdio", command: process.execPath, args: [fakeMcp, "small"], env: { FAKE_MCP_SECRET: "typed-secret" } }, "mine added: switch it on to use it."]);
    await page.run(`${field("mcp-edit-mine")}.click()`);
    await page.until(`${field("mcp-env-value-0")}`, "the form of a server of the app's own");
    assert.deepStrictEqual(await page.run(`[${field("mcp-env-name-0")}.value, ${field("mcp-env-value-0")}.value, ${field("mcp-env-value-0")}.placeholder, ${field("mcp-env-value-0")}.type, document.body.innerHTML.includes("typed-secret")]`),
        ["FAKE_MCP_SECRET", "", "kept; type to change", "password", false]);
    await type("mcp-name", "mine2");
    await page.run(`${field("mcp-save")}.click()`);
    await page.until(`document.querySelector('.mcp-server[data-server="mine2"]')`, "the server renamed");
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(ownFile, "utf8")).mcpServers.mine2.env, { FAKE_MCP_SECRET: "typed-secret" });
    // Pasted from a README: the servers taken, and the one refused with why.
    await page.run(`${field("mcp-paste-open")}.click()`);
    await page.until(`${field("mcp-paste")}`, "the box to paste in");
    await type("mcp-paste", '{"mcpServers": {"fetch": {"command": "uvx", "args": ["mcp-server-fetch"]}, "keyhole": {"command": "x"}}}');
    await page.run(`${field("mcp-paste-add")}.click()`);
    await page.until(`document.querySelector('.mcp-server[data-server="fetch"]')`, "the pasted server");
    assert.strictEqual(await page.run(`document.querySelector(".mcp-said").textContent`), "Added fetch: switch it on to use it. Not added: keyhole (the name keyhole is the app's own: name the server otherwise).");
    const MCP = [".mcp-card h2", ".mcp-card .card-note", ".mcp-card .setting-says", ".mcp-name", ".mcp-where", ".mcp-state", ".mcp-state .muted", ".mcp-acts .link", ".mcp-acts .danger-link", ".mcp-tool-list li", ".mcp-said", ".mcp-add .btn"];
    for (const which of ["dark", "light"]) {
        await look(which);
        assert.deepStrictEqual(await page.run(contrast(MCP)), [], which);
        await shot(`8e-settings-mcp-${which}`);
    }
    await look("dark");
    await page.run(`${field("mcp-on-fake")}.click()`);
    await page.until(`document.querySelector('.mcp-server[data-server="fake"]')?.classList.contains("off")`, "the server switched off");
    // A name that is switched on and whose entry is gone does not count as a server that is on, and can be switched off.
    assert.strictEqual(await asHost("/api/app/settings", { set: { mcp: ["gone"] } }), 200);
    await page.until(`${field("mcp-off-gone")}`, "the server whose entry is gone");
    assert.strictEqual(await page.run(`document.querySelector(".mcp-card .card-note").textContent`), "0 of 4 on");
    await page.run(`${field("mcp-off-gone")}.click()`);
    await page.until(`!${field("mcp-off-gone")}`, "it switched off");
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(box.settings, "utf8")).mcp, []);
    await page.run(`${field("mcp-edit-mine2")}.click()`); // removed while its form is open: the form goes too, and another server can be added
    for (const name of ["mine2", "fetch"]) {
        await page.run(`${field("mcp-remove-" + name)}.click()`);
        await page.until(`${field("mcp-remove-" + name)}.textContent === "Remove?"`, "the second click's question");
        await page.run(`${field("mcp-remove-" + name)}.click()`);
        await page.until(`!document.querySelector('.mcp-server[data-server="${name}"]') && !!${field("mcp-add")}`, "the server removed");
    }
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(ownFile, "utf8")).mcpServers, {});
    await page.run(clickText(".place", "Engine"));

    // 7. A setting the chosen mode's engine does not take is said under the mode; Qwen4-35B-A3B's figures are the records'.
    // Its 8-bit file put in place, the list has it; chosen, the mode of the same name comes with it.
    sparse(models, { "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf": 38232743776, "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf": 21760487616 });
    assert.strictEqual(await asHost("/api/app/settings", { set: { draft: 5, models } }), 200); // the folder again: all settings went back to their defaults above
    await page.until(`${field("file")}?.querySelector("option[value='Qwen4-35B-A3B-Q8_0']")`, "the 8-bit file in the list");
    await pick("file", "Qwen4-35B-A3B-Q8_0");
    await page.until(`document.querySelector(".mode-left")`, "the line of what is left out");
    assert.deepStrictEqual(await page.run(`[${LISTED}, document.querySelector(".mode-left").textContent, ${CHOSEN_WORD}, ${CHOSEN}.firstChild.textContent, !!document.querySelector(".expect")]`),
        [[["Qwen4-35B-A3B", ["Qwen4-35B-A3B-UD-IQ4_XS", "Qwen4-35B-A3B-Q8_0"]], ["Qwen3.8-Flash-Next", ["Qwen3.8-Flash-Next-IQ4_NL"]]], "Left out for this mode: Drafts a pass (The exact modes of Qwen3.8-Flash-Next and Qwen4-35B-A3B only).", "qwen4-35b", "Never waiting", false]);
    assert.deepStrictEqual(SPREAD_OK(await page.run(SPREAD)), [true, true, true]); // reckoned for this PC
    assert.ok(await page.run(`${field("start")}.getBoundingClientRect().bottom <= innerHeight`), "Start in view with qwen4-35b chosen");
    await shot("9-start-35b-dark");
    // An extra that is an earlier release (catalog.mjs, `older`): the drafting head and the vision file put in place, the
    // head's release known from the SHA-256 kept beside the settings. The line under the mode offers the newer head, with
    // Start in view; the Models screen says it in the head's row, with Update, and its 4-bit copy waits for it. Nothing
    // is downloaded; both files are taken away after.
    const q35 = path.join(models, "Qwen4-35B-A3B-GGUF"), headFile = path.join(q35, "mtp-Qwen4-35B-A3B-Q8_0.gguf"), visionFile = path.join(q35, "mmproj-F16.gguf");
    sparse(models, { "Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf": 2006805984, "Qwen4-35B-A3B-GGUF/mmproj-F16.gguf": 899283200 });
    fs.utimesSync(headFile, HEAD_TIME, HEAD_TIME);
    await page.until(`[...document.querySelectorAll(".pc-sum .link")].some(b => b.textContent.startsWith("look again"))`, "the look before done");
    await lookAgain();
    await page.until(`document.querySelector("[data-name=update-extra]")`, "the newer head offered");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".start-lacks").textContent, ${field("start")}.getBoundingClientRect().bottom <= innerHeight]`),
        ["A newer drafting head is out (unsloth's, of 7 December): replies come 7 to 14% faster. Update it, 2.0 GB", true]);
    assert.deepStrictEqual(await page.run(contrast([".start-lacks", ".start-lacks .link"])), []);
    await shot("9a-start-35b-update-dark");
    await page.run(clickText(".place", "Models"));
    // The Models screen says it of the head, and of its 4-bit copy, made from it: each in the panel, by its button under the table.
    const partState = async id => {
        await page.run(`document.querySelector("[data-name='family-qwen4-35b']").click()`);
        await page.until(`document.querySelector("[data-name='part-${id}']")`, "the stock model's extras");
        await page.run(`document.querySelector("[data-name='part-${id}']").click()`);
        await page.until(`document.querySelector("[data-panel='${id}'] .file-state")`, `the panel of ${id}`);
        return page.run(`document.querySelector(".file-panel .file-state").textContent`);
    };
    await page.until(`document.querySelector(".family")`, "the Models screen");
    assert.deepStrictEqual([await partState("mtp-Qwen4-35B-A3B-Q8_0"), await partState("mtp-Qwen4-35B-A3B-Q4_0"), await page.run(`document.querySelector("[data-file='mtp-Qwen4-35B-A3B-Q8_0']").textContent.includes("an earlier release")`)],
        ["an earlier releaseUpdate", "update the drafting head first", true]);
    await shot("9b-models-update-dark");
    await page.run(clickText(".place", "Engine"));
    for (const f of [headFile, visionFile]) fs.rmSync(f);
    await pick("mode", "qwen4-35b-exact");
    await page.until(`!document.querySelector(".mode-left")`, "no line for a mode that takes it");
    assert.strictEqual(await asHost("/api/app/settings", { set: { draft: null } }), 200);
    await page.until(`!document.querySelector("[data-name=update-extra]")`, "the head taken away");
    await pick("file", "Qwen3.8-Flash-Next-IQ4_NL");
    await page.until(`${CHOSEN_WORD} === "qwen-exact"`, "Flash-Next again");
    await pick("mode", "qwen");

    // 8. A narrow window: the left bar folds away and the middle takes the window's whole width (it had taken the left
    // bar's column of 236 pixels while no engine ran), the page is one column, the shelf still reads, and the top bar
    // keeps the engine's state, no link.
    await page.resize(640, 808);
    await sleep(300);
    assert.deepStrictEqual(await page.run(`[getComputedStyle(document.querySelector(".rail")).display, document.querySelector(".main").getBoundingClientRect().width, document.querySelector("[data-name=spread]").getBoundingClientRect().right <= 640, document.querySelector(".top-state").textContent,
        document.querySelector(".top-state .lamp").className, document.querySelector(".top-state").closest("a, button")]`), ["none", 640, true, "Stopped by itself", "lamp stop", null]);
    await shot("10-start-narrow-dark");
    // The right bar brought back by its button: its card's button keeps the focus while the page is drawn again each second.
    await page.run(`document.querySelector(".side-toggle").click()`);
    await page.run(`document.querySelector(".side .btn.primary").focus()`);
    await sleep(1500);
    assert.deepStrictEqual(await page.run(`[getComputedStyle(document.querySelector(".side")).display, document.activeElement.textContent]`), ["flex", "Start again"]);
    await page.run(`document.querySelector(".side-toggle").click()`);
    await page.resize(1240, 900);

    // 8b. A newer release (host/updates.mjs): asked for once, at the launch; GitHub, faked, answers now. A notice on the Start
    // page and a sign in the top bar that leads to it; What's new draws the release's notes as a reply is, as text;
    // a small line under it leads to the release's page, opened as every link away from the app is (in a git checkout the
    // only way, with no Update); dismissed, the notice goes, also for later.
    assert.deepStrictEqual([github.asked.length >= 1, github.asked[0][0], github.asked[0][1], await page.run(`[!!document.querySelector(".notice.update"), document.querySelector(".update-pill").hidden]`)],
        [true, LATEST, { "user-agent": "Keyhole", accept: "application/vnd.github+json" }, [false, true]]);
    github.answer();
    await page.until(`document.querySelector(".notice.update")`, "the notice of a newer release");
    await page.run(`document.querySelector(".place").click()`); // to the chat: the top bar's sign leads back to the notice
    await page.run(`document.querySelector(".update-pill").click()`);
    await page.until(`document.querySelector(".screen:not([hidden]) .notice.update")`, "the Start page again");
    assert.deepStrictEqual(await page.run(`[document.querySelector(".notice.update b").textContent, document.querySelector(".update-pill").textContent, document.querySelector(".update-notes").hidden,
        document.querySelector(".update-get").textContent, [...document.querySelectorAll(".notice.update a:not(.update-notes a)")].map(a => [a.dataset.name, a.href, a.target, a.rel])]`),
        ["Keyhole 9.9.9 is out", "9.9.9 is out", true, "Download it from its release page on GitHub.", [["update-download", "https://github.com/iTroy0/Keyhole/releases/tag/v9.9.9", "_blank", "noopener noreferrer"]]]);
    assert.strictEqual(await page.run(`document.querySelector("[data-name=update-install]")`), null); // a git checkout: the link alone, never Update
    await page.run(`document.querySelector("[data-name=update-notes]").click()`);
    assert.deepStrictEqual(await page.run(`[document.querySelector(".update-notes").hidden, document.querySelector(".update-notes h4").textContent, document.querySelectorAll(".update-notes li").length,
        document.querySelectorAll(".update-notes img, .update-notes script").length, document.title.includes("owned"), document.querySelector(".update-notes .code-lang").textContent, document.querySelector("[data-name=update-notes]").getAttribute("aria-expanded")]`),
        [false, "Faster replies", 2, 0, false, "bash", "true"]);
    const UPDATE = [".notice.update b", ".notice.update .link", ".notice.update .btn", ".update-get", ".update-get a", ".update-notes p", ".update-notes li", ".update-notes h4", ".update-pill"];
    assert.deepStrictEqual(await page.run(contrast(UPDATE)), []);
    await shot("11-update-dark");
    await look("light");
    assert.deepStrictEqual(await page.run(contrast(UPDATE)), []);
    await shot("11-update-light");
    await look("dark");
    await page.run(`document.querySelector("[data-name=update-dismiss]").click()`);
    await page.until(`!document.querySelector(".notice.update") && document.querySelector(".update-pill").hidden`, "the notice to go");
    assert.strictEqual(github.asked.length, 1); // one question a launch, never another while the app stays open
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(path.join(path.dirname(box.settings), "updates.json"), "utf8")), { v: 1, dismissed: "9.9.9" });

    // 9. Nothing was refused by the page's own rules, and when the window is gone the host ends, its engine stopped.
    assert.deepStrictEqual(page.errors.filter(e => !/403|claim/.test(e) && !/status of 400.*\/api\/app\/settings/.test(e) && !/status of 409.*\/api\/app\/tune$/.test(e)), []); // the RAM of 30 GB above, and the tune on the battery, refused on purpose
    page.close();
    assert.strictEqual(await Promise.race([host.ended.then(() => "ended"), sleep(12000).then(() => "still there")]), "ended");
    // No engine of the scratch copy's is left (asked by its command line: a process id alone may by now be another
    // program's), and the rig is free.
    const port = `--port ${box.port} `; // the scratch copy's engines are started on its own port
    const left = WINDOWS
        ? spawnSync("powershell", ["-NoProfile", "-NonInteractive", "-Command", "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine.Contains('keyhole-engine.exe') -and $_.CommandLine.Contains($env:CHECK_PORT) } | ForEach-Object { $_.ProcessId }"],
            { encoding: "utf8", env: { ...process.env, CHECK_PORT: port } }).stdout.trim()
        : fs.readdirSync("/proc").filter(pid => /^\d+$/.test(pid) && (() => { // Linux: each process's command line, its words split by NULs
            try { const line = fs.readFileSync(`/proc/${pid}/cmdline`, "utf8").split("\0").join(" ") + " "; return line.includes("keyhole-engine") && line.includes(port); } catch { return false; }
        })()).join(" ");
    assert.deepStrictEqual([left, fs.existsSync(box.lock)], ["", false], "no engine is left, and the rig is free");
    console.log("ok" + (shots ? `: pictures in ${shots}` : ""));
} finally {
    page.close();
    host.quit();
    await Promise.race([page.exited, sleep(5000)]);
    process.chdir(os.tmpdir());
    await removed(box.home); // a failed removal is said, and does not undo a check that passed
}
