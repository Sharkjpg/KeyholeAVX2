// Pictures of the app's screens, as a person sees them: the real host in app mode over a scratch copy of the launch
// scripts, the scripted engine in its demo mode (a session's history in its log, and one task that reads, edits and
// runs a command), and a headless Edge. No model, no outside request.
//
//   node app/tests/preview.mjs DIR [--benchmark | --glimmer | --own | --lists] [--native app/native/target/release/Keyhole.exe]
//                                          the pictures go to DIR: each screen (engine-start, chat, engine,
//                                          restart-choices, models, models-file, models-found, settings, settings-filter: its filter in use) in both
//                                          looks at six sizes, as NAME-LOOK-WIDTH.png:
//                                          the window's first size (1240 by 860, app/host/window.mjs), a narrow window
//                                          (760 by 860, where the left bar folds away), the narrowest the page is made
//                                          for (480 by 560, the least Keyhole.exe allows), and three a laptop's window
//                                          can have between them (1100, 1000 and 900 by 860: the right bar folded, the
//                                          places by their signs, the Models panel over its table); chat-rail and chat-side (the
//                                          bars brought back over the chat at 480); the preview pane (files-WIDTH-LOOK: the
//                                          side bar's Files; pane-code, pane-edit, pane-conflict, pane-changes and the live
//                                          preview-desktop at the three sizes, pane-split, preview-tablet, preview-phone and
//                                          preview-console at 1240; setting-show-preview-1240); then zoom-chat and zoom-restart (the
//                                          window at a zoom of 125%); engine-start-tune (the Start page's line for a card
//                                          with no tuned shapes) and settings-tune (what the filter finds of it); glimmer-models, glimmer-start,
//                                          glimmer-settings, glimmer-chat and glimmer-engine (the same screens of a model without experts), and glimmer-long-start,
//                                          glimmer-long-engine and glimmer-long-models (with a context longer than the card holds),
//                                          glimmer-small-start, glimmer-small-engine and glimmer-small-models (with a card that has not the
//                                          room for the whole model); list-MODEL (the Models screen of each model and each of its kinds); and the Benchmark tab in each of its states (preview-benchmark.mjs). Under each picture's name, what it may hide: a text
//                                          under WCAG AA's contrast, a text cut with no sign, a control past the edge.
//
// --benchmark, --glimmer, --own, --lists: the Benchmark tab's pictures alone, the screens of a model without experts, the Start page with files of one's own, or the lists of every model.
// --native: in Keyhole.exe's own window (WebView2) at the size it opens with, in place of the headless Edge.
import fs from "node:fs";
import path from "node:path";
import { start } from "../host/start.mjs";
import { ITEMS } from "../models/catalog.mjs";
import { store } from "../settings.mjs";
import { gitBash } from "../tools/run.mjs";
import { open } from "./browser.mjs";
import { pdfOf } from "./fake.mjs";
import { benchmark } from "./preview-benchmark.mjs";
import { own } from "./preview-own.mjs";
import { MODEL_FILES, removed, scratch, sparse } from "./scratch.mjs";

const out = path.resolve(process.argv[2] ?? "preview"), at = process.argv.indexOf("--native"), native = at > 0 ? path.resolve(process.argv[at + 1]) : "";
fs.mkdirSync(out, { recursive: true });
Object.assign(process.env, { FAKE_DEMO: "1", FAKE_DRIVE: "6.26" });
const box = await scratch("keyhole-preview-");
// The card is one of no known family, never tuned (app/tests/fake.mjs, `tuneFile`): the Start page offers a tune of
// Qwen4-35B-A3B's file, and its run takes long enough to be drawn.
const tuneFile = path.join(box.home, "tune.json");
fs.writeFileSync(tuneFile, JSON.stringify({ untuned: "none", card: { name: "Intel Arc A770 Graphics", vendor: 32902, device: 22176, subgroups: 0 }, driver: "Intel Corporation 32.0.101.6979" }));
Object.assign(process.env, { FAKE_TUNE: tuneFile, FAKE_TUNE_MS: "8000", KEYHOLE_TEST_BATTERY: "0" });
process.env.FAKE_LOAD_MS = "1500";
// The working folder's files that the demo's task reads and edits. The page, shown in the live preview, has one bug (a
// script that looks for a button it does not have), so that its console counts an error.
fs.writeFileSync(path.join(box.work, "settings.html"), ["<!doctype html>", "<html lang=\"en\">", "<head>", "<meta charset=\"utf-8\">", "<title>Settings</title>", "<link rel=\"stylesheet\" href=\"app.css\">", "<style>",
    "  body { margin: 0; font: 15px/1.5 system-ui, sans-serif; background: var(--bg); color: var(--text, #16181d); }",
    "  header { padding: 16px 28px; border-bottom: 1px solid #e3e5ea; font-weight: 600; }", "  main { max-width: 560px; padding: 22px 28px; }",
    "  h2 { margin: 0 0 10px; font-size: 12px; letter-spacing: 0.06em; text-transform: uppercase; color: #5f656e; }",
    "  .choices { display: flex; flex-wrap: wrap; gap: 8px; }", "  .choices label { flex: 1 1 120px; padding: 10px 12px; border: 1px solid #d4d6dc; border-radius: 8px; }", "</style>", "</head>", "<body>",
    "<header>Shop settings</header>", "<main>", "<section id=\"appearance\">", "  <h2>Appearance</h2>", "  <div class=\"choices\">",
    "    <label><input type=\"radio\" name=\"theme\" value=\"system\" checked> System</label>", "    <label><input type=\"radio\" name=\"theme\" value=\"light\"> Light</label>",
    "    <label><input type=\"radio\" name=\"theme\" value=\"dark\"> Dark</label>", "  </div>", "</section>", "</main>",
    "<script>document.querySelector(\"#save\").addEventListener(\"click\", () => {});</script>", "</body>", "</html>", ""].join("\n"));
fs.writeFileSync(path.join(box.work, "app.css"), ":root {\n  --bg: #fff;\n}\n");
// The shop's data, which the demo's last task shows as what it is: a table, JSON, a PDF.
fs.writeFileSync(path.join(box.work, "orders.csv"), ["order,customer,item,quantity,total", "1041,\"Ines, Porto\",Teal mug,2,24.00", "1042,Mara Lind,Plate set,1,38.50", "1043,Okafor & Sons,Teal mug,6,72.00",
    "1044,\"Chen, Wei\",Bowl,3,27.75", "1045,Ruiz Ltd,Plate set,2,77.00", ""].join("\n"));
fs.writeFileSync(path.join(box.work, "stock.json"), JSON.stringify({ updated: "2026-12-05", items: [{ sku: "MUG-T", name: "Teal mug", left: 14, price: 12 }, { sku: "PLT-S", name: "Plate set", left: 3, price: 38.5 },
    { sku: "BWL", name: "Bowl", left: 0, price: 9.25 }], warehouse: { city: "Porto", open: true } }));
fs.writeFileSync(path.join(box.work, "invoice.pdf"), pdfOf("Invoice 1041: 2 teal mugs, 24.00"));
// The model files the Start page lists (sparse: no disk is taken), in a models' folder the settings name.
const settings = store(box.settings), models = path.join(box.home, "models");
sparse(models, MODEL_FILES);
settings.set({ models });
process.chdir(box.work);
const picks = { file: "", folder: "" }; // what the file's and the folder's dialogs give, so that no real one opens
let others = 0.86e9; // what other programs hold of the card: the same in every run, so that two runs' pictures can be compared
const host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: true,
    claudeConfig: path.join(box.home, "claude.json"), app: { repo: box.repo, bash: gitBash(), settings, engine: box.engine, others: async () => others, dialog: async (from, file) => (file ? picks.file : picks.folder) } });
const page = await open(host.url + "/", box.home, { width: 1240, height: 860, motion: "reduce", native });
const shot = async name => { await new Promise(resolve => setTimeout(resolve, 400)); await page.shot(path.join(out, name + ".png")); console.log("  " + name); };
const SIZES = [[1240, 860], [760, 860], [480, 560], [1100, 860], [1000, 860], [900, 860]];
/** What a picture may hide, said under its name: a text under WCAG AA's contrast with the ground it stands on (4.5:1,
 *  3:1 for large type; a control that is off is not counted), a text cut with no sign of it, and a control that lies
 *  past the window's edge (one inside a box that scrolls sideways, as code does, is not). */
const FAULTS = `(() => {
    const light = c => { const [r, g, b] = c.map(v => (v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const parts = s => { const n = s.replace("srgb", "").match(/[\\d.]+/g).map(Number), c = n.length > 3 ? n : [...n, 1]; return s.startsWith("color(") ? c.map((v, i) => (i < 3 ? 255 * v : v)) : c; }; // a mixed colour's parts go from 0 to 1
    const ground = node => { for (; node; node = node.parentElement) { const c = parts(getComputedStyle(node).backgroundColor); if (c[3] > 0.99) return c; } return [255, 255, 255, 1]; };
    // A colour with some of the ground through it, as the eye gets it; then the two as WCAG counts them.
    const ratioOf = (color, node) => { const f = parts(color), g = ground(node), [a, b] = [light(f.slice(0, 3).map((v, i) => v * f[3] + g[i] * (1 - f[3]))), light(g)].sort((x, y) => y - x); return (a + 0.05) / (b + 0.05); };
    const named = n => n.tagName.toLowerCase() + (n.className && typeof n.className === "string" ? "." + n.className.trim().split(/\\s+/).join(".") : "");
    const out = new Set();
    for (const node of document.querySelectorAll("body *")) {
        const text = [...node.childNodes].filter(t => t.nodeType === 3).map(t => t.textContent).join("").trim();
        if (!text || !node.getClientRects().length || node.closest("[hidden], :disabled, .off, option, svg")) continue;
        const style = getComputedStyle(node), size = parseFloat(style.fontSize), ratio = ratioOf(style.color, node);
        if (style.visibility === "hidden" || node.getBoundingClientRect().width <= 1) continue; // words for a screen reader alone
        if (ratio < (size >= 24 || (size >= 18.66 && +style.fontWeight >= 700) ? 3 : 4.5)) out.add("contrast " + ratio.toFixed(2) + ": " + named(node) + " " + JSON.stringify(text.slice(0, 32)));
        if (node.scrollWidth > node.clientWidth + 1 && /hidden|clip/.test(style.overflowX) && style.textOverflow !== "ellipsis") out.add("cut: " + named(node) + " " + JSON.stringify(text.slice(0, 32)));
    }
    for (const node of document.querySelectorAll("input[placeholder], textarea[placeholder]")) { // a placeholder that says something ("default") is read too
        if (node.value || !node.getClientRects().length || node.closest("[hidden], :disabled")) continue;
        const ratio = ratioOf(getComputedStyle(node, "::placeholder").color, node);
        if (ratio < 4.5) out.add("contrast " + ratio.toFixed(2) + ": the placeholder of " + named(node) + " " + JSON.stringify(node.placeholder.slice(0, 32)));
    }
    for (const node of document.querySelectorAll("button, a, input, select, textarea")) {
        const r = node.getBoundingClientRect();
        if (!node.getClientRects().length || r.width === 0) continue;
        let side = node.parentElement;
        while (side && !/auto|scroll/.test(getComputedStyle(side).overflowX)) side = side.parentElement;
        if (!side && (r.right > innerWidth + 1 || r.left < -1)) out.add("out of view: " + named(node) + " " + JSON.stringify((node.textContent || node.value || "").trim().slice(0, 32)));
    }
    return [...out];
})()`;
/** The screen in view, in both looks at each size, with what FAULTS finds; the window is left dark at its first size. */
const every = async (name, sizes = SIZES) => {
    for (const look of ["dark", "light"]) {
        await page.run(`document.documentElement.dataset.theme = "${look}"`);
        for (const [width, height] of sizes) {
            await page.resize(width, height);
            await shot(`${name}-${look}-${width}${sizes !== SIZES && height > 860 ? "-whole" : ""}`);
            for (const fault of await page.run(FAULTS)) console.log("    " + fault);
        }
    }
    await page.run(`document.documentElement.dataset.theme = "dark"`);
    await page.resize(...SIZES[0]);
};
/** A place of the top bar, clicked by its name. */
const go = place => page.run(`[...document.querySelectorAll(".place")].find(p => p.querySelector(".place-name").textContent === "${place}").click()`);
/** The Settings screen's filter, these words in it. */
const find = words => page.run(`(() => { const f = document.querySelector("[data-name=settings-filter]"); f.value = ${JSON.stringify(words)}; f.dispatchEvent(new Event("input")); })()`);
const screens = async () => {
    await page.until(`document.querySelector(".screen:not([hidden]) [data-name=start]") && !document.querySelector("[data-name=start]").disabled`, "the engine's screen, ready to start");
    await every("engine-start");
    await page.run(`fetch("/api/allow", { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: '{"all":true}' })`);
    await page.run(`document.querySelector("[data-name=start]").click()`);
    await page.until(`document.querySelector(".screen").hidden && document.querySelector(".top-state .state").textContent === "Ready"`, "the chat, the engine ready");
    await page.run(`(() => { const box = document.querySelector(".box"); box.value = "Add a dark-mode toggle to the settings page. Keep the choice in localStorage and follow the system theme until someone picks one."; box.dispatchEvent(new Event("input")); document.querySelector(".send").click(); })()`);
    await page.until(`!document.querySelector(".stop") && document.querySelectorAll(".reply").length >= 2`, "the task's end");
    await every("chat");
    // The two bars a narrow window folds away, brought back over the chat by the top bar's buttons, at the least size.
    for (const [bar, button] of [["rail", ".top .menu"], ["side", ".top .side-toggle"]]) {
        await page.resize(...SIZES[2]);
        await page.run(`document.querySelector(${JSON.stringify(button)}).click()`);
        for (const look of ["dark", "light"]) {
            await page.run(`document.documentElement.dataset.theme = "${look}"`);
            await shot(`chat-${bar}-${look}-${SIZES[2][0]}`);
            for (const fault of await page.run(FAULTS)) console.log("    " + fault);
        }
        await page.run(`document.querySelector(${JSON.stringify(button)}).click(); document.documentElement.dataset.theme = "dark"`);
    }
    await page.resize(...SIZES[0]);
    // The preview pane. The side bar's Files (over the chat where the window folds the bar away), then the written file
    // beside the chat, its text, an edit of the person's, the model changing the file under that edit, and the edit's
    // changes.
    const looks = async name => {
        for (const look of ["dark", "light"]) {
            await page.run(`document.documentElement.dataset.theme = "${look}"`);
            await shot(`${name}-${look}`);
            for (const fault of await page.run(FAULTS)) console.log("    " + fault);
        }
        await page.run(`document.documentElement.dataset.theme = "dark"`);
    };
    await page.run(`document.querySelector("#side-tab-files").click()`);
    await looks(`files-${SIZES[0][0]}`);
    await page.resize(...SIZES[1]);
    await page.run(`document.querySelector(".top .side-toggle").click()`);
    await looks(`files-${SIZES[1][0]}`);
    await page.run(`document.querySelector(".top .side-toggle").click(); document.querySelector("#side-tab-engine").click()`);
    await page.resize(...SIZES[0]);
    const openRow = (file, focus) => page.run(`(() => { const b = [...document.querySelectorAll(".open-file")].find(b => b.dataset.file === ${JSON.stringify(file)}); b.focus(); b.click(); })()`);
    await openRow("theme.js");
    await page.until(`document.querySelectorAll(".code-view .ln").length > 10`, "the written file's text");
    await every("pane-code");
    await page.run(`document.querySelector("[data-name=edit]").click()`);
    await page.until(`document.querySelector(".code-input")`, "the field of an edit");
    await page.run(`(() => { const t = document.querySelector(".code-input"); t.value = t.value.replace("const KEY = \\"theme\\";", "const KEY = \\"shop-theme\\";"); t.dispatchEvent(new Event("input")); })()`);
    await every("pane-edit");
    await page.run(`fetch("/api/send", { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: JSON.stringify({ text: "Treat an empty choice as none." }) })`);
    await page.until(`document.querySelector(".pane-conflict") && !document.querySelector(".stop")`, "the model's change under the edit");
    await every("pane-conflict");
    await page.run(`document.querySelector("[data-name=take-theirs]").click()`);
    await page.until(`!document.querySelector(".code-input")`, "the edit's end");
    await openRow("app.css");
    await page.until(`document.querySelector(".diff-table")`, "the edit's changes");
    await every("pane-changes");
    await page.run(`[...document.querySelectorAll(".segments button")].find(b => b.textContent === "Side by side").click()`);
    await looks(`pane-split-${SIZES[0][0]}`);
    await page.run(`[...document.querySelectorAll(".segments button")].find(b => b.textContent === "Unified").click()`);
    // The live preview: the page the task read, opened from the Files list brought over the pane; its console counts the
    // page's one error. Desktop at every size, then tablet and phone, and the console's lines.
    await page.run(`document.querySelector(".strip-files").click()`);
    await page.run(`(() => { document.querySelector(".files-read").open = true; document.querySelector('[data-key="read:settings.html"]').click(); })()`);
    await page.until(`/^Console 1 error$/.test(document.querySelector(".console-count")?.textContent ?? "")`, "the page in the preview, its error counted");
    await every("preview-desktop");
    for (const device of ["tablet", "phone"]) {
        await page.run(`document.querySelector("[data-device=${device}]").click()`);
        await looks(`preview-${device}-${SIZES[0][0]}`);
    }
    await page.run(`document.querySelector("[data-device=desktop]").click(); document.querySelector(".console-count").click()`);
    await looks(`preview-console-${SIZES[0][0]}`);
    await page.run(`document.querySelector(".console-count").click(); document.querySelector(".pane-file-tab").focus()`);
    await page.key("Escape");
    await page.until(`!document.body.classList.contains("pane-open")`, "the pane to close");
    // A reply's code blocks with their Preview (an SVG badge, and a page with it, in the same sandbox), the network switched
    // on, and the shop's data as what it is: CSV as a table, JSON pretty-printed, a PDF in the browser's own viewer.
    const ask = words => page.run(`(() => { const box = document.querySelector(".box"); box.value = ${JSON.stringify(words)}; box.dispatchEvent(new Event("input")); document.querySelector(".send").click(); })()`);
    const lang = name => `[...document.querySelectorAll(".preview-block")].find(b => b.closest(".code").dataset.lang === "${name}")`;
    await ask("Make a badge for the shop, as an SVG, and a page that shows it.");
    await page.until(`document.querySelectorAll(".preview-block").length >= 2 && !document.querySelector(".stop")`, "the reply's blocks");
    await page.run(`${lang("svg")}.scrollIntoView({ block: "center" })`);
    await looks(`blocks-${SIZES[0][0]}`);
    await page.run(`${lang("html")}.click()`);
    await page.until(`document.querySelector(".pane-status")?.textContent === "Live"`, "the reply's page");
    await every("block-page");
    await page.run(`document.querySelector("[data-name=network]").click()`);
    await page.until(`document.querySelector("[data-name=network]")?.textContent === "Network on" && document.querySelector(".pane-status").textContent === "Live"`, "the network on");
    await looks(`block-page-network-on-${SIZES[0][0]}`);
    await page.run(`document.querySelector("[data-name=network]").click()`);
    await page.until(`document.querySelector("[data-name=network]")?.textContent === "Network off"`, "the network off again");
    await page.run(`${lang("svg")}.click()`);
    await page.until(`document.querySelector(".preview-picture")?.naturalWidth > 0`, "the reply's SVG");
    await looks(`block-svg-${SIZES[0][0]}`);
    await ask("Show me the orders, the stock and the invoice.");
    await page.until(`["orders.csv", "stock.json", "invoice.pdf"].every(f => document.querySelector('.pane-file-tab[data-file="' + f + '"]')) && !document.querySelector(".stop")`, "the three files' tabs");
    for (const [file, name] of [["orders.csv", "csv"], ["stock.json", "json"], ["invoice.pdf", "pdf"]]) {
        await page.run(`document.querySelector('.pane-file-tab[data-file="${file}"]').click()`);
        await page.until(`document.querySelector(".csv-table, .json-view, .preview-pdf")`, `${file} as it is`);
        await looks(`preview-${name}-${SIZES[0][0]}`);
    }
    await page.run(`document.querySelector('.pane-file-tab[data-file="orders.csv"]').click()`);
    await page.until(`document.querySelector(".csv-table")`, "the table again");
    await every("table");
    await page.run(`document.querySelector(".pane-file-tab").focus()`);
    await page.key("Escape");
    await page.until(`!document.body.classList.contains("pane-open")`, "the pane to close again");
    await go("Engine");
    await every("engine");
    await page.click("Restart with other choices");
    await every("restart-choices");
    await go("Models");
    await page.until(`document.querySelectorAll(".check").length > 5`, "the look at this PC");
    await every("models");
    // The Models screen with the right bar folded away, where the panel stands beside the table, a file not here shown.
    await page.run(`document.querySelector(".top .side-toggle").click()`);
    await page.run(`document.querySelector("[data-name='file-Qwen4-35B-A3B-Q8_0']").click()`);
    await page.until(`document.querySelector("[data-panel='Qwen4-35B-A3B-Q8_0']")`, "the panel of a file");
    await every("models-file");
    await page.run(`document.querySelector(".top .side-toggle").click()`);
    // Files that another program has here already, a home of the pictures' own holding Hugging Face's cache.
    const were = { USERPROFILE: process.env.USERPROFILE, HOME: process.env.HOME };
    Object.assign(process.env, { USERPROFILE: box.home, HOME: box.home, KEYHOLE_ELSEWHERE: "" });
    const hub = path.join(box.home, ".cache", "huggingface", "hub");
    sparse(path.join(hub, "models--unsloth--Qwen4-35B-A3B-GGUF", "snapshots", "1"), { "mmproj-F16.gguf": 899283200, "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": ITEMS.find(i => i.id === "Qwen4-35B-A3B-UD-Q4_K_M").shards[0].size });
    await page.click("look again");
    await page.until(`document.querySelector("[data-name=models-found]")`, "the files another program has");
    await page.run(`document.querySelector("[data-name='found-Qwen4-35B-A3B-UD-Q4_K_M']").click()`);
    await page.until(`document.querySelector("[data-panel='Qwen4-35B-A3B-UD-Q4_K_M']")`, "the panel of a file another program has");
    await every("models-found");
    fs.rmSync(hub, { recursive: true });
    for (const [name, was] of Object.entries({ ...were, KEYHOLE_ELSEWHERE: "0" })) if (was === undefined) delete process.env[name]; else process.env[name] = was;
    // The Settings screen, and its filter finding the settings that name the VRAM.
    await go("Settings");
    await page.until(`document.querySelector(".settings-screen")`, "the Settings screen");
    await every("settings");
    await find("vram");
    await every("settings-filter");
    // The setting that lets the model open the preview (its tool Show), on by default, found by its words.
    await find("preview");
    await page.until(`document.querySelector("[data-name=showPreview]")?.getClientRects().length > 0`, "the setting found");
    await looks(`setting-show-preview-${SIZES[0][0]}`);
    await find("");
    await go("Chat");
    // A zoom of 125% gives the page a fifth less room each way: the window's 1240 by 860 as 992 by 688.
    await page.resize(992, 688);
    await shot("zoom-chat");
    await go("Engine"); // the choices stay open from before, with their Cancel
    await page.until(`document.querySelector(".screen:not([hidden]) [data-name=start]")`, "the choices for a restart");
    await shot("zoom-restart");
    // With the engine stopped, the right bar stays beside the chat: its Files open the conversation's files.
    await page.resize(...SIZES[0]);
    await page.click("Cancel");
    await page.click("Stop");
    await page.until(`document.querySelector(".top-state .state").textContent === "Not running"`, "the engine to stop");
    await go("Chat");
    await page.run(`document.querySelector("#side-tab-files").click()`);
    await looks(`files-stopped-${SIZES[0][0]}`);
    // Tune for this card: Qwen4-35B-A3B's file chosen on the Start page, its line; and what the Settings screen's filter finds.
    await go("Engine");
    await page.until(`document.querySelector(".screen:not([hidden]) [data-name=file]")`, "the Start page");
    await page.run(`(() => { const n = document.querySelector("[data-name=file]"); n.value = "Qwen4-35B-A3B-UD-IQ4_XS"; n.dispatchEvent(new Event("change")); })()`);
    await page.until(`document.querySelector("[data-name=tune-line] [data-name=tune-card]")`, "the Start page's tune line");
    await every("engine-start-tune");
    await go("Settings");
    await page.until(`document.querySelector(".settings-screen")`, "the Settings screen");
    await find("tune");
    await every("settings-tune");
    await find("");
};
/** The screens of a model without experts, Muse Glimmer: its files come into the models' folder, and it is started, with a session's lines of its engine's log
 *  (made up, near the records'), then stopped; then with a context longer than the card holds, and beside other programs that leave the card too little room. */
const glimmer = async () => {
    const file = ITEMS.find(i => i.kind === "muse"), session = path.join(box.home, "glimmer.log");
    sparse(models, Object.fromEntries(ITEMS.filter(i => i.model === file.model).map(i => [`${i.folder}/${i.shards[0].name}`, i.shards[0].size])));
    fs.writeFileSync(session, ["loaded in 8.5 s: 52 blocks in VRAM, keys and values for 131072 positions; it writes with the draft model", `serving ${file.id} on http://127.0.0.1:8080/v1, a context of 131072 tokens; unless a request says otherwise`,
        ...Array.from({ length: 12 }, (_, i) => { const prompt = 3200 + i * 2300, run = i % 4 ? 120 + 40 * i : 2300, written = 240 + (i * 137) % 700, rate = 78 + (i * 7) % 40, seconds = written / rate, passes = Math.round(written / 4.2);
            return [`msg_${i + 1}: ${prompt} prompt tokens, ${prompt - run} kept, ${run} run in ${(run / 320).toFixed(2)} s = 320.0 tok/s; ${written} written in ${seconds.toFixed(2)} s = ${rate.toFixed(1)} tok/s; finish_reason end_turn`,
                `  msg_${i + 1}: written by kind: thinking ${Math.round(written / 4)} in ${(seconds / 3).toFixed(2)} s, answers ${Math.round(written / 4)} in ${(seconds / 3).toFixed(2)} s, calls ${Math.round(written / 2)} in ${(seconds / 3).toFixed(2)} s`,
                `  the ${written} tokens written before this prompt: ${passes} passes, ${7 * passes} drafts made, ${Math.round(3.2 * passes)} kept`]; }).flat(), ""].join("\n"));
    await go("Models");
    await page.click("look again");
    await page.until(`document.querySelector("[data-name=family-${file.model}] .check-sign")`, "its files found");
    await page.run(`document.querySelector("[data-name=family-${file.model}]").click()`);
    await page.until(`document.querySelector("[data-panel='${file.id}']")`, "its panel");
    await every("glimmer-models");
    await go("Engine");
    await page.until(`document.querySelector(".screen:not([hidden]) [data-name=file]")`, "the Start page again");
    await page.run(`(() => { const n = document.querySelector("[data-name=file]"); n.value = "${file.id}"; n.dispatchEvent(new Event("change")); })()`);
    await page.until(`document.querySelector(".sp-leaves")`, "where it lies");
    await every("glimmer-start");
    await go("Settings");
    await page.until(`document.querySelector(".settings-screen")`, "the Settings screen");
    await every("glimmer-settings");
    await find("");
    process.env.FAKE_LOG = session;
    await go("Engine");
    await page.until(`document.querySelector(".screen:not([hidden]) [data-name=start]")`, "Start");
    await page.run(`document.querySelector("[data-name=start]").click()`);
    await page.until(`document.querySelector(".screen").hidden && document.querySelector(".top-state .state").textContent === "Ready"`, "the chat, the engine ready");
    await page.run(`document.querySelector("#side-tab-engine").click()`); // the bar was left on the files
    await page.until(`document.querySelector(".run-model")`, "the engine's panel");
    await every("glimmer-chat");
    await go("Engine");
    await page.until(`document.querySelector("[data-part=session] table")`, "the session's table");
    await every("glimmer-engine");
    await page.click("Stop");
    await page.until(`document.querySelector(".top-state .state").textContent === "Not running"`, "the engine to stop");
    // The same with a context longer than the card holds, whose older part lies in RAM.
    fs.writeFileSync(session, fs.readFileSync(session, "utf8").replaceAll("131072", "262144").replace("the draft model\n", "the draft model; those of all but the last 155648 lie in RAM\n"));
    await page.until(`document.querySelector("[data-name=context]")`, "the Start page once more");
    await page.run(`(() => { const n = document.querySelector("[data-name=context]"); n.value = "262144"; n.dispatchEvent(new Event("change", { bubbles: true })); })()`);
    await page.until(`document.querySelector(".sp-old")`, "RAM's part");
    await every("glimmer-long-start");
    await page.run(`document.querySelector("[data-name=start]").click()`);
    await page.until(`document.querySelector(".top-state .state").textContent === "Ready"`, "the engine ready again");
    await go("Engine");
    await page.until(`document.querySelector("[data-part=session] table")`, "its session's table");
    await every("glimmer-long-engine");
    await go("Models");
    await page.until(`document.querySelector("[data-panel='${file.id}'] .panel-fit")`, "its panel once more");
    await every("glimmer-long-models");
    await go("Engine");
    await page.click("Stop");
    await page.until(`document.querySelector(".top-state .state").textContent === "Not running"`, "the engine to stop");
    // The same beside programs that hold 5.5 GB of the card: the model's last blocks lie in RAM too.
    const before = others;
    others = 5.5e9;
    fs.writeFileSync(session, fs.readFileSync(session, "utf8").replace("the last 155648 lie in RAM", "the last 40960 lie in RAM; 15 of the blocks lie in RAM, 2.8 GB"));
    await go("Models");
    await page.click("look again");
    await page.until(`/in RAM/.test(document.querySelector(".model-pick")?.textContent)`, "the picks for a card with less room");
    await every("glimmer-small-models");
    await go("Engine");
    await page.until(`document.querySelector(".sp-ram")`, "the model's part in RAM");
    await every("glimmer-small-start");
    await page.run(`document.querySelector("[data-name=start]").click()`);
    await page.until(`document.querySelector(".top-state .state").textContent === "Ready"`, "the engine ready once more");
    await go("Engine");
    await page.until(`document.querySelector("[data-part=session] table")`, "its session's table");
    await every("glimmer-small-engine");
    delete process.env.FAKE_LOG;
    await page.click("Stop");
    await page.until(`document.querySelector(".top-state .state").textContent === "Not running"`, "the engine to stop");
    others = before;
    settings.set({ context: 0 });
    await go("Models");
    await page.click("look again"); // the Benchmark tab's pictures are of a card as before
    await go("Engine");
};
/** The Models screen of each model and each of its kinds: how long its list is, what stands beside each file and which are picked. */
const lists = async () => {
    await go("Models");
    const names = of => page.run(`[...document.querySelectorAll("[data-name^=${of}-]")].map(b => b.dataset.name)`), press = name => page.run(`document.querySelector("[data-name='${name}']").click()`);
    await page.until(`document.querySelector("[data-name^=family-]")`, "the models");
    for (const family of (await names("family")).filter(name => name !== "family-own")) {
        await press(family);
        const kinds = await names("kind");
        for (const kind of kinds.length ? kinds : [""]) {
            if (kind) await press(kind);
            await every(`list-${(kind || family).replace(/^(kind|family)-/, "")}`, SIZES.slice(0, 3));
        }
    }
};
try {
    const alone = ["--benchmark", "--glimmer", "--own", "--lists"].find(part => process.argv.includes(part)), drawn = part => !alone || alone === part;
    if (!alone) await screens();
    await page.until(`document.querySelector(".place")`, "the page");
    if (drawn("--own")) await own({ page, every, go, box, settings, models, picks });
    if (drawn("--glimmer")) await glimmer();
    if (drawn("--lists")) await lists();
    if (drawn("--benchmark")) await benchmark({ page, every, go, box, settings, models });
} finally {
    if (page.errors.length) console.log("the page's errors:\n" + [...new Set(page.errors)].join("\n"));
    page.close();
    host.quit();
    await host.ended;
    process.chdir(path.dirname(box.home)); // out of the working folder, so that it can be removed
    await removed(box.home);
}
console.log(`the pictures are in ${out}`);
process.exit(0);
