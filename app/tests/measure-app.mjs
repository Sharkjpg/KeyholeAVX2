// What the Keyhole app's window and host take of this PC's memory: the working set of the host's process and of the
// window's process tree (Edge or Chrome as an app window, as the host opens it), and the GPU memory those hold, by
// Windows' own counters; with the window idle on the start screen, and while a reply streams into it. The engine is
// the scripted one (app/tests/fake.mjs) through a scratch copy of the launch scripts (app/tests/scratch.mjs): no model, no rig.
// A real window opens for about a minute, with a profile of its own under the system's temporary folder (given as
// --user-data-dir, or to Keyhole.exe's WebView2 as WEBVIEW2_USER_DATA_FOLDER; nothing else of the system's is pointed
// elsewhere).
//
//   node app/tests/measure-app.mjs [--flags "--a --b"] [--native app/native/target/release/Keyhole.exe]
//
// --flags: browser switches added to the window's own, to measure what each one changes. --native: the window is
// Keyhole.exe's own (app/native, WebView2), on this host (`--url`); its tree is Keyhole.exe and its WebView2 processes,
// and --flags go to WebView2 as WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS. It prints, for each state, the processes of the
// window by kind, their working sets and GPU memory, and the host's.
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { start } from "../host/start.mjs";
import { WINDOW_FLAGS, appBrowser } from "../host/window.mjs";
import { gitBash } from "../tools/run.mjs";
import { scratch } from "./scratch.mjs";
import { store } from "../settings.mjs";
import { apply, call, empty, listen } from "../web/state.js";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const args = process.argv.slice(2), option = (name, otherwise) => (args.includes(name) ? args[args.indexOf(name) + 1] : otherwise);
const extra = option("--flags", "").split(/\s+/).filter(Boolean), native = option("--native", "") && path.resolve(option("--native")); // before the check moves to its scratch folder

/** The processes of the tree under `root`, with their kind (Chromium's --type), working set, and GPU memory. */
function tree(root) {
    const script = `$all = Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, WorkingSetSize, PrivatePageCount, CommandLine, UserModeTime, KernelModeTime;
$mine = @{ ${root} = $true }; do { $grew = $false; foreach ($p in $all) { if (-not $mine[[int]$p.ProcessId] -and $mine[[int]$p.ParentProcessId]) { $mine[[int]$p.ProcessId] = $true; $grew = $true } } } while ($grew);
$gpu = @{}; foreach ($s in (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples) { if ($s.InstanceName -match 'pid_(\\d+)_') { $gpu[[int]$matches[1]] += $s.CookedValue } };
$shared = @{}; foreach ($s in (Get-Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples) { if ($s.InstanceName -match 'pid_(\\d+)_') { $shared[[int]$matches[1]] += $s.CookedValue } };
foreach ($p in $all) { if ($mine[[int]$p.ProcessId]) { $kind = if ($p.CommandLine -match '--type=([\\w-]+)') { $matches[1] } else { 'browser' }; $util = if ($p.CommandLine -match '--utility-sub-type=([\\w.]+)') { $matches[1] } else { '' };
'{0}|{1}|{2}|{3}|{4}|{5}|{6}|{7}' -f $p.ProcessId, $kind, $util, $p.WorkingSetSize, $p.PrivatePageCount, [int64]$gpu[[int]$p.ProcessId], [int64]$shared[[int]$p.ProcessId], ([int64]$p.UserModeTime + [int64]$p.KernelModeTime) } }`;
    const out = spawnSync("powershell", ["-NoProfile", "-NonInteractive", "-Command", script], { encoding: "utf8", windowsHide: true }).stdout ?? "";
    return out.split(/\r?\n/).filter(Boolean).map(row => { const [pid, kind, sub, ws, priv, gpu, shared, cpu] = row.trim().split("|"); return { pid: +pid, kind: sub ? `${kind} (${sub.replace(/^.*\./, "")})` : kind, ws: +ws, priv: +priv, gpu: +gpu, shared: +shared, cpu: +cpu / 1e7 }; });
}
/** The processor seconds the tree spent between two looks, by the processes in the second (each from its first look, or from its start). */
const spent = (before, after) => after.reduce((sum, p) => sum + p.cpu - (before.find(q => q.pid === p.pid)?.cpu ?? 0), 0);
const mb = n => (n / 1048576).toFixed(1);
function report(what, procs) {
    const sum = key => procs.reduce((s, p) => s + p[key], 0);
    console.log(`${what}: ${procs.length} processes, working set ${mb(sum("ws"))} MB, private ${mb(sum("priv"))} MB, GPU dedicated ${mb(sum("gpu"))} MB, shared ${mb(sum("shared"))} MB`);
    for (const p of procs.sort((a, b) => b.ws - a.ws)) console.log(`    ${String(p.pid).padStart(6)} ${p.kind.padEnd(28)} ws ${mb(p.ws).padStart(7)}  private ${mb(p.priv).padStart(7)}  gpu ${mb(p.gpu).padStart(6)}  shared ${mb(p.shared).padStart(6)}`);
    return { ws: sum("ws"), gpu: sum("gpu") };
}
/** Edge or Chrome processes with no window of their own, which hold GPU memory and outlive what started them. */
function hidden() {
    const out = spawnSync("powershell", ["-NoProfile", "-NonInteractive", "-Command", "Get-CimInstance Win32_Process -Filter \"Name='msedge.exe' or Name='chrome.exe'\" | Where-Object { $_.CommandLine -match '--no-startup-window' -and $_.CommandLine -notmatch '--type=' } | ForEach-Object { '{0} since {1}' -f $_.ProcessId, $_.CreationDate.ToString('HH:mm') }"], { encoding: "utf8", windowsHide: true }).stdout ?? "";
    return out.split(/\r?\n/).filter(Boolean).map(line => line.trim());
}

const box = await scratch("keyhole-measure-");
process.chdir(box.work);
process.env.FAKE_STORY = path.join(box.home, "story.txt");
fs.writeFileSync(process.env.FAKE_STORY, Array.from({ length: 400 }, (x, i) => `Paragraph ${i + 1}. ` + "The page keeps the place of whoever is reading it. ".repeat(3) + "\n\n```js\nconst line = " + i + ";\n```").join("\n\n"));
console.log(`hidden Edge or Chrome without a window before the start: ${hidden().join(", ") || "none"}`);
const host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: true, app: { repo: box.repo, bash: gitBash(), engine: box.engine, settings: store(box.settings) } });
const profile = path.join(box.home, "window");
const browser = native
    ? spawn(native, ["--url", host.url + "/"], { stdio: "ignore", env: { ...process.env, WEBVIEW2_USER_DATA_FOLDER: profile, ...(extra.length && { WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: extra.join(" ") }) } })
    : spawn(appBrowser(), [`--app=${host.url}/`, `--user-data-dir=${profile}`, ...WINDOW_FLAGS, ...extra], { stdio: "ignore" });
console.log(`window: ${native ? `${path.basename(native)} (WebView2) with its own switches ${extra.join(" ")}` : `${path.basename(appBrowser())} with ${[...WINDOW_FLAGS, ...extra].join(" ")}`}`);
try {
    await sleep(8000); // the page loads, claims the token, draws the start screen, and the look at this PC is done
    const idle = report("the window, idle on the start screen", tree(browser.pid));
    const hostIdle = report("the host, idle", tree(process.pid).filter(p => p.pid === process.pid));
    // A start, then a reply that streams for about half a minute (the scripted engine's story, FAKE_STORY), measured
    // ten seconds in, and again when it has ended.
    const state = empty();
    listen(host.url, host.token, e => apply(state, e)).catch(() => {});
    await call(host.url, host.token, "/api/app/start", { mode: "qwen", folder: box.work });
    for (let i = 0; i < 300 && !state.status?.ready; i++) await sleep(100);
    const [windowBefore, hostBefore] = [tree(browser.pid), tree(process.pid).filter(p => p.pid === process.pid)], began = Date.now();
    await call(host.url, host.token, "/api/send", { text: "Tell me a long story" });
    await sleep(10000);
    const streaming = report("the window, a reply streaming", tree(browser.pid));
    const hostBusy = report("the host, a reply streaming", tree(process.pid).filter(p => p.pid === process.pid));
    for (let i = 0; i < 900 && state.busy; i++) await sleep(100);
    const seconds = (Date.now() - began) / 1000, windowAfter = tree(browser.pid), hostAfter = tree(process.pid).filter(p => p.pid === process.pid);
    const after = report("the window, after a reply of " + (state.chat.items.at(-1)?.text?.length ?? 0) + " characters", windowAfter);
    console.log(`processor: the window ${spent(windowBefore, windowAfter).toFixed(1)} s and the host ${spent(hostBefore, hostAfter).toFixed(1)} s in the ${seconds.toFixed(1)} s of the reply`);
    console.log(`totals: window ${mb(idle.ws)} MB idle, ${mb(streaming.ws)} MB while a reply streams, ${mb(after.ws)} MB after it; GPU memory ${mb(idle.gpu)}, ${mb(streaming.gpu)}, ${mb(after.gpu)} MB; host ${mb(hostIdle.ws)} MB idle, ${mb(hostBusy.ws)} MB while it streams`);
    console.log(`totals: window idle ${mb(idle.ws)} MB working set and ${mb(idle.gpu)} MB of GPU memory; host idle ${mb(hostIdle.ws)} MB`);
} finally {
    browser.kill();
    await sleep(1500);
    host.quit();
    await host.ended;
    console.log(`hidden Edge or Chrome without a window after: ${hidden().join(", ") || "none"}`);
    process.chdir(os.tmpdir());
    fs.rmSync(box.home, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 });
}
process.exit(0);
