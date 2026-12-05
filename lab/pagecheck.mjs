// pagecheck.mjs OUT PAGE.html [PAGE.html ...]: each page in this PC's Edge without a window, driven over its debugging
// port: what it says on its console, which controls it has, whether its canvas draws and answers the mouse, whether
// each control can be worked without an exception, how fast it draws. A picture of each goes to OUT. The browser
// runs with a profile of its own under the system's temporary folder and is ended at the end.
import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const [out, ...pages] = process.argv.slice(2);
const homes = [process.env.ProgramFiles, process.env["ProgramFiles(x86)"], process.env.LOCALAPPDATA].filter(Boolean);
const program = ["Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"].flatMap(exe => homes.map(home => path.join(home, exe))).find(exe => fs.existsSync(exe));
if (!program || !out || !pages.length) { console.error("usage: node pagecheck.mjs OUT PAGE.html ... (needs Edge or Chrome)"); process.exit(2); }
fs.mkdirSync(out, { recursive: true });
const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-pagecheck-")), profile = path.join(home, "browser");
const child = spawn(program, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-gpu", "--window-size=1280,900", "about:blank"], { stdio: "ignore" });

function debugger_(address) {
    const socket = new WebSocket(address), waiting = new Map(), events = [];
    let last = 0;
    socket.onmessage = e => {
        const m = JSON.parse(e.data);
        if (!m.id) return events.push(m);
        const [done, failed] = waiting.get(m.id);
        waiting.delete(m.id);
        m.error ? failed(new Error(m.error.message)) : done(m.result);
    };
    const send = (method, params = {}, sessionId) => new Promise((done, failed) => { waiting.set(++last, [done, failed]); socket.send(JSON.stringify({ id: last, method, params, sessionId })); });
    return new Promise(resolve => (socket.onopen = () => resolve({ send, events })));
}

async function check(browser, file) {
    const { targetId } = await browser.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await browser.send("Target.attachToTarget", { targetId, flatten: true });
    const send = (method, params) => browser.send(method, params, sessionId);
    for (const part of ["Page", "Runtime", "Log"]) await send(part + ".enable");
    const mine = () => browser.events.filter(e => e.sessionId === sessionId);
    const faults = () => mine().flatMap(e => e.method === "Runtime.exceptionThrown" ? ["exception: " + (e.params.exceptionDetails.exception?.description ?? e.params.exceptionDetails.text).split("\n")[0]]
        : e.method === "Runtime.consoleAPICalled" && e.params.type === "error" ? ["console.error: " + e.params.args.map(a => a.value ?? a.description ?? "").join(" ").slice(0, 160)]
        : e.method === "Log.entryAdded" && e.params.entry.level === "error" ? ["log: " + e.params.entry.text.slice(0, 160)] : []);
    const run = async expression => {
        const answer = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
        if (answer.exceptionDetails) return { thrown: answer.exceptionDetails.exception?.description?.split("\n")[0] ?? answer.exceptionDetails.text };
        return answer.result.value;
    };
    const picture = async clip => crypto.createHash("sha256").update((await send("Page.captureScreenshot", { format: "png", ...(clip && { clip: { ...clip, scale: 1 } }) })).data).digest("hex").slice(0, 12);
    const report = { file, faults: [] };
    await send("Page.navigate", { url: pathToFileURL(path.resolve(file)).href });
    await sleep(1500);
    report.title = await run("document.title");
    report.onLoad = faults().length;
    const box = await run(`(() => { const c = document.querySelector("canvas"); if (!c) return null; const r = c.getBoundingClientRect(); return { x: r.left, y: r.top, width: r.width, height: r.height, w: c.width, h: c.height }; })()`);
    report.canvas = box ? `${box.w} by ${box.h}, shown ${Math.round(box.width)} by ${Math.round(box.height)}` : "none";
    // The controls, as the page has them.
    report.controls = await run(`(() => {
        const name = el => (el.id || el.name || el.getAttribute("aria-label") || el.textContent || "").trim().slice(0, 28);
        return { ranges: [...document.querySelectorAll('input[type=range]')].map(name), checks: [...document.querySelectorAll('input[type=checkbox]')].map(name), colors: [...document.querySelectorAll('input[type=color]')].length,
                 selects: [...document.querySelectorAll('select')].map(s => name(s) + ": " + [...s.options].map(o => o.textContent.trim()).join(" / ")), buttons: [...document.querySelectorAll('button')].map(name) };
    })()`);
    // Does it draw by itself, and how fast: frames in two seconds, and the canvas before and after.
    const clip = box && { x: Math.max(0, box.x), y: Math.max(0, box.y), width: Math.min(box.width, 1280), height: Math.min(box.height, 900) };
    report.frames = await run(`new Promise(done => { let n = 0; const t0 = performance.now(); const tick = () => { n++; performance.now() - t0 < 2000 ? requestAnimationFrame(tick) : done(Math.round(n / 2)); }; requestAnimationFrame(tick); })`);
    const still = clip ? await picture(clip) : "";
    // The mouse: a drag across the canvas in twenty moves, as a person paints.
    if (clip) {
        const at = (i, n) => ({ x: clip.x + clip.width * (0.25 + 0.5 * i / n), y: clip.y + clip.height * (0.5 + 0.2 * Math.sin(i / 3)) });
        await send("Input.dispatchMouseEvent", { type: "mousePressed", ...at(0, 20), button: "left", buttons: 1, clickCount: 1 });
        for (let i = 1; i <= 20; i++) { await send("Input.dispatchMouseEvent", { type: "mouseMoved", ...at(i, 20), button: "left", buttons: 1 }); await sleep(20); }
        await send("Input.dispatchMouseEvent", { type: "mouseReleased", ...at(20, 20), button: "left", buttons: 0, clickCount: 1 });
        await sleep(400);
        const after = await picture(clip);
        report.mouse = after !== still ? "the canvas changed after a drag" : "the canvas is THE SAME after a drag";
        fs.writeFileSync(path.join(out, path.basename(path.dirname(path.resolve(file))) + "-after-drag.png"), Buffer.from((await send("Page.captureScreenshot", { format: "png" })).data, "base64"));
        await sleep(600);
        report.goesOn = (await picture(clip)) !== after ? "it goes on changing afterwards" : "it stands still afterwards";
    }
    // Every control worked once: no exception, and for a select, whether the picture differs by option.
    const before = faults().length, worked = [];
    const n = await run(`document.querySelectorAll('input[type=range]').length`);
    for (let i = 0; i < n; i++) {
        const r = await run(`(() => { const el = document.querySelectorAll('input[type=range]')[${i}]; const was = el.value; for (const v of [el.min || 0, el.max || 100, was]) { el.value = v; el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })); } return el.id || el.name || '#${i}'; })()`);
        worked.push(typeof r === "string" ? r : "range " + i + " THREW " + r.thrown);
    }
    const selects = await run(`[...document.querySelectorAll('select')].map(s => s.options.length)`);
    report.modes = [];
    for (let s = 0; s < selects.length; s++) {
        const seen = new Set();
        for (let o = 0; o < selects[s]; o++) {
            await run(`(() => { const el = document.querySelectorAll('select')[${s}]; el.selectedIndex = ${o}; el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })); })()`);
            await sleep(350);
            if (clip) seen.add(await picture(clip));
        }
        report.modes.push(`select ${s}: ${selects[s]} options, ${seen.size} different pictures`);
    }
    const checks = await run(`(() => { const all = [...document.querySelectorAll('input[type=checkbox]')]; for (const el of all) { el.click(); el.click(); } return all.length; })()`);
    const buttons = await run(`[...document.querySelectorAll('button')].map(b => (b.id || b.textContent || '').trim().slice(0, 24))`);
    for (let b = 0; b < buttons.length; b++) {
        const r = await run(`(() => { document.querySelectorAll('button')[${b}].click(); return true; })()`);
        await sleep(150);
        if (r !== true) worked.push("button " + buttons[b] + " THREW " + r.thrown);
    }
    await sleep(500);
    report.worked = `${n} sliders, ${selects.length} selects, ${checks} check boxes, ${buttons.length} buttons worked; faults while working them: ${faults().length - before}` + (worked.some(w => w.includes("THREW")) ? "; " + worked.filter(w => w.includes("THREW")).join("; ") : "");
    report.framesAfter = await run(`new Promise(done => { let n = 0; const t0 = performance.now(); const tick = () => { n++; performance.now() - t0 < 2000 ? requestAnimationFrame(tick) : done(Math.round(n / 2)); }; requestAnimationFrame(tick); })`);
    report.faults = [...new Set(faults())].slice(0, 8);
    fs.writeFileSync(path.join(out, path.basename(path.dirname(path.resolve(file))) + "-end.png"), Buffer.from((await send("Page.captureScreenshot", { format: "png" })).data, "base64"));
    await browser.send("Target.closeTarget", { targetId });
    return report;
}

try {
    const port = path.join(profile, "DevToolsActivePort");
    for (let i = 0; i < 200 && !fs.existsSync(port); i++) await sleep(50);
    const [number, route] = fs.readFileSync(port, "utf8").trim().split("\n");
    const browser = await debugger_(`ws://127.0.0.1:${number}${route}`);
    for (const file of pages) {
        const r = await check(browser, file);
        console.log(`== ${r.file}`);
        console.log(`   title: ${r.title}; canvas: ${r.canvas}; faults at the load: ${r.onLoad}`);
        console.log(`   controls: ${r.controls.ranges.length} sliders (${r.controls.ranges.join(", ")}); ${r.controls.checks.length} check boxes; ${r.controls.colors} colour inputs; buttons: ${r.controls.buttons.join(", ")}`);
        for (const s of r.controls.selects) console.log(`   select ${s}`);
        console.log(`   draws ${r.frames} frames a second by itself, ${r.framesAfter} after the controls were worked; ${r.mouse ?? "no canvas"}; ${r.goesOn ?? ""}`);
        for (const m of r.modes) console.log(`   ${m}`);
        console.log(`   ${r.worked}`);
        console.log(r.faults.length ? `   FAULTS: ${r.faults.join(" | ")}` : "   no fault on the console");
    }
} finally {
    child.kill();
    await sleep(700);
    fs.rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
process.exit(0);
