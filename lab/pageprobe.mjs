// pageprobe.mjs OUT PAGE.html ...: does a page's canvas answer the mouse and its inject buttons? Counts the events
// the canvas receives during a drag, and the canvas's lit pixels (read from the canvas itself) before the drag,
// after it, and after each button that is not pause, clear or reset. Headless Edge, GPU drawing off, its own profile.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const [out, ...pages] = process.argv.slice(2);
const homes = [process.env.ProgramFiles, process.env["ProgramFiles(x86)"], process.env.LOCALAPPDATA].filter(Boolean);
const program = ["Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"].flatMap(exe => homes.map(home => path.join(home, exe))).find(exe => fs.existsSync(exe));
fs.mkdirSync(out, { recursive: true });
const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-pageprobe-")), profile = path.join(home, "browser");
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

// In the page: the canvas's lit pixels, read through a copy (so a WebGL canvas is read too, if its buffer is kept).
const LIT = `(() => { const c = document.querySelector("canvas"); const t = document.createElement("canvas"); t.width = c.width; t.height = c.height; const g = t.getContext("2d"); g.drawImage(c, 0, 0);
    const d = g.getImageData(0, 0, t.width, t.height).data; let lit = 0, sum = 0, top = 0; for (let i = 0; i < d.length; i += 4) { const v = d[i] + d[i + 1] + d[i + 2]; if (v > 45) lit++; if (v > top) top = v; sum += v; } return { lit, mean: Math.round(sum / (d.length / 4)), brightest: top }; })()`;

async function probe(browser, file) {
    const { targetId } = await browser.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await browser.send("Target.attachToTarget", { targetId, flatten: true });
    const send = (method, params) => browser.send(method, params, sessionId);
    for (const part of ["Page", "Runtime"]) await send(part + ".enable");
    const run = async expression => {
        const answer = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
        return answer.exceptionDetails ? { thrown: answer.exceptionDetails.exception?.description?.split("\n")[0] ?? answer.exceptionDetails.text } : answer.result.value;
    };
    const name = path.basename(path.dirname(path.resolve(file)));
    const shot = async tag => fs.writeFileSync(path.join(out, `${name}-${tag}.png`), Buffer.from((await send("Page.captureScreenshot", { format: "png" })).data, "base64"));
    await send("Page.navigate", { url: pathToFileURL(path.resolve(file)).href });
    await sleep(1500);
    console.log(`== ${file}`);
    console.log("   lit pixels and mean brightness at the start:", JSON.stringify(await run(LIT)));
    await run(`(() => { window.__seen = {}; const c = document.querySelector("canvas"); for (const type of ["pointerdown", "pointermove", "pointerup", "mousedown", "mousemove", "mouseup", "touchstart"]) for (const target of [c, window]) target.addEventListener(type, () => { const k = type + (target === c ? "@canvas" : "@window"); window.__seen[k] = (window.__seen[k] || 0) + 1; }, true); })()`);
    const box = await run(`(() => { const r = document.querySelector("canvas").getBoundingClientRect(); return { x: r.left, y: r.top, width: r.width, height: r.height }; })()`);
    const at = (i, n) => ({ x: Math.round(box.x + box.width * (0.2 + 0.6 * i / n)), y: Math.round(box.y + box.height * (0.5 + 0.25 * Math.sin(i / 4))) });
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", ...at(0, 40), button: "none", buttons: 0 });
    await send("Input.dispatchMouseEvent", { type: "mousePressed", ...at(0, 40), button: "left", buttons: 1, clickCount: 1 });
    for (let i = 1; i <= 40; i++) { await send("Input.dispatchMouseEvent", { type: "mouseMoved", ...at(i, 40), button: "left", buttons: 1 }); await sleep(60); if (i % 10 === 0) console.log(`   after ${i} moves:`, JSON.stringify(await run(LIT))); }
    console.log("   events the page received during the drag:", JSON.stringify(await run("window.__seen")));
    console.log("   lit pixels with the button still down, after 40 moves in a second:", JSON.stringify(await run(LIT)));
    await shot("dragging");
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", ...at(40, 40), button: "left", buttons: 0, clickCount: 1 });
    await sleep(500);
    console.log("   lit pixels half a second after the release:", JSON.stringify(await run(LIT)));
    const buttons = await run(`[...document.querySelectorAll("button")].map(b => (b.id || b.textContent || "").trim().slice(0, 24))`);
    for (let b = 0; b < buttons.length; b++) {
        if (/pause|clear|reset/i.test(buttons[b])) continue;
        await run(`document.querySelectorAll("button")[${b}].click()`);
        const course = [];
        for (const wait of [30, 100, 200, 300, 400, 1000]) { await sleep(wait); const s = await run(LIT); course.push(`${s.lit} lit, brightest ${s.brightest}`); }
        console.log(`   after the button "${buttons[b]}", at 30 ms, 130, 330, 630, 1030, 2030:`, course.join(" | "));
    }
    await shot("after-buttons");
    await browser.send("Target.closeTarget", { targetId });
}

try {
    const port = path.join(profile, "DevToolsActivePort");
    for (let i = 0; i < 200 && !fs.existsSync(port); i++) await sleep(50);
    const [number, route] = fs.readFileSync(port, "utf8").trim().split("\n");
    const browser = await debugger_(`ws://127.0.0.1:${number}${route}`);
    for (const file of pages) await probe(browser, file);
} finally {
    child.kill();
    await sleep(700);
    fs.rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
process.exit(0);
