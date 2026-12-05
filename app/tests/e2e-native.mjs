// The Keyhole app as a person runs it, through its own window: Keyhole.exe (app/native) starts the host, and its page,
// driven over WebView2's debugging port, opens the folder dialog (Windows' own, which is then closed), starts the
// engine from the Start page in the mode the settings hold (qwen unless they name another) and has the model answer
// one short message; then the window is closed as a person closes it (WM_CLOSE). Keyhole.exe, the host and the engine
// must all have ended by themselves, and it prints when each did.
//
//   node app/tests/e2e-native.mjs [--exe PATH] [--models DIR] [--seconds N]
//
// --exe: Keyhole.exe, the build's (app/native/target/release) unless another is named, as one in an unpacked release;
// it starts the host of the folder it is in. --models: the folder that holds the model folders (the setting "Model files"). It
// loads the model: run it as one job of rig.sh, which already holds the rig (KEYHOLE_RIG_HELD=1, as e2e-app.mjs). The
// settings, the conversations, the window's WebView2 data and the working folder are a scratch folder's.
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { KEYHOLE } from "../common.mjs";
import { open } from "./browser.mjs";
import { removed } from "./scratch.mjs";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const args = process.argv.slice(2), option = (name, otherwise) => (args.includes(name) ? args[args.indexOf(name) + 1] : otherwise);
const exe = path.resolve(option("--exe", path.join(KEYHOLE, "app", "native", "target", "release", "Keyhole.exe"))), deadline = Date.now() + 1000 * +option("--seconds", 160);
const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-e2e-native-")), work = path.join(home, "work"), settings = path.join(home, "settings.json");
fs.mkdirSync(work);
fs.writeFileSync(settings, JSON.stringify({ v: 1, folder: work, ...(option("--models", "") && { models: path.resolve(option("--models")) }) }));
process.env.KEYHOLE_RIG_HELD = "1";

/** Each process of the tree under `root`: its id, its parent's and its program's name. */
function tree(root) {
    const out = spawnSync("powershell", ["-NoProfile", "-NonInteractive", "-Command", `$all = Get-CimInstance Win32_Process; $mine = @{ ${root} = $true };
do { $grew = $false; foreach ($p in $all) { if (-not $mine[[int]$p.ProcessId] -and $mine[[int]$p.ParentProcessId]) { $mine[[int]$p.ProcessId] = $true; $grew = $true } } } while ($grew);
foreach ($p in $all) { if ($mine[[int]$p.ProcessId]) { '{0}|{1}|{2}' -f $p.ProcessId, $p.ParentProcessId, $p.Name } }`], { encoding: "utf8", windowsHide: true }).stdout ?? "";
    return out.split(/\r?\n/).filter(Boolean).map(row => { const [pid, parent, name] = row.trim().split("|"); return { pid: +pid, parent: +parent, name }; });
}
/** The ids of every process Windows lists now. */
const listed = () => new Set([...spawnSync("tasklist", ["/FO", "CSV", "/NH"], { encoding: "utf8", windowsHide: true }).stdout.matchAll(/^"[^"]*","(\d+)"/gm)].map(m => +m[1]));
/** The visible top-level windows of `pid` ({ handle, kind: its class, title }); with `close`, those of that class are
 *  sent WM_CLOSE, as their close button sends it (a dialog takes it as Cancel). */
function windows(pid, close = "") {
    const script = `Add-Type -Namespace Keyhole -Name User -MemberDefinition @'
public delegate bool Each(System.IntPtr h, System.IntPtr l);
[DllImport("user32.dll")] public static extern bool EnumWindows(Each f, System.IntPtr l);
[DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(System.IntPtr h, out uint pid);
[DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetClassNameW(System.IntPtr h, System.Text.StringBuilder s, int n);
[DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowTextW(System.IntPtr h, System.Text.StringBuilder s, int n);
[DllImport("user32.dll")] public static extern bool IsWindowVisible(System.IntPtr h);
[DllImport("user32.dll")] public static extern bool PostMessageW(System.IntPtr h, uint m, System.IntPtr w, System.IntPtr l);
'@
$found = New-Object System.Collections.ArrayList
[void][Keyhole.User]::EnumWindows({ param($h, $l) $p = 0; [void][Keyhole.User]::GetWindowThreadProcessId($h, [ref]$p)
    if ($p -eq ${pid} -and [Keyhole.User]::IsWindowVisible($h)) { [void]$found.Add($h) }; $true }, [System.IntPtr]::Zero)
foreach ($h in $found) { $c = New-Object System.Text.StringBuilder 256; $t = New-Object System.Text.StringBuilder 256
    [void][Keyhole.User]::GetClassNameW($h, $c, 256); [void][Keyhole.User]::GetWindowTextW($h, $t, 256); '{0}|{1}|{2}' -f $h, $c, $t
    if ($c.ToString() -eq '${close}') { [void][Keyhole.User]::PostMessageW($h, 0x10, [System.IntPtr]::Zero, [System.IntPtr]::Zero) } }`;
    const out = spawnSync("powershell", ["-NoProfile", "-NonInteractive", "-EncodedCommand", Buffer.from(script, "utf16le").toString("base64")], { encoding: "utf8", windowsHide: true }).stdout ?? "";
    return out.split(/\r?\n/).filter(Boolean).map(row => { const [handle, kind, ...title] = row.trim().split("|"); return { handle, kind, title: title.join("|") }; });
}

const t0 = Date.now(), at = () => `${((Date.now() - t0) / 1000).toFixed(1)} s`;
let failed = 0;
const check = (ok, words) => { failed += !ok; console.log(`${ok ? "ok  " : "FAIL"} ${words}`); };
console.log(`${exe}, settings and conversations in ${home}`);
const page = await open(null, home, { native: exe, args: ["--settings", settings, "--chats", path.join(home, "chats")] });
try {
    const until = (expression, what) => page.until(expression, what, Math.max(1, (deadline - Date.now()) / 50));
    await until(`location.protocol === "http:" && document.querySelector(".screen:not([hidden]) [data-name=start]") && !document.querySelector("[data-name=start]").disabled`, "the Start page");
    console.log(`${at()}: the Start page, ${await page.run(`innerWidth + " by " + innerHeight`)} px; the window's title "${await page.run("document.title")}"`);
    // The folder dialog: Windows' own, in front of the window, opened by the page's "Choose…"; closed, it leaves the
    // folder as it was.
    const folder = await page.run(`document.querySelector("[data-name=folder]").value`);
    await page.run(`document.querySelector("[data-name=pick-folder]").click()`);
    let dialog;
    for (let i = 0; i < 50 && !dialog; i++) dialog = windows(page.pid).find(w => w.kind === "#32770") ?? (await sleep(200), undefined);
    check(!!dialog, `the folder dialog opened: "${dialog?.title}"`);
    windows(page.pid, "#32770");
    await sleep(1000);
    check(await page.run(`document.querySelector("[data-name=folder]").value`) === folder && !windows(page.pid).some(w => w.kind === "#32770"), "closed, it left the folder as it was");
    await page.run(`document.querySelector("[data-name=start]").click()`);
    await until(`["Ready", "The engine has stopped"].includes(document.querySelector(".top-state .state").textContent)`, "the engine to be ready");
    if (await page.run(`document.querySelector(".top-state .state").textContent`) !== "Ready") throw new Error("the engine ended by itself: " + await page.run(`document.body.innerText.slice(0, 600)`));
    console.log(`${at()}: the engine is ready: ${await page.run(`document.querySelector(".top-state").textContent`)}`);
    const sent = Date.now();
    await page.say("Say the word ready, and nothing else.");
    await until(`!document.querySelector(".stop") && [...document.querySelectorAll(".reply")].some(r => r.textContent.trim())`, "the reply");
    const reply = await page.run(`[...document.querySelectorAll(".reply")].map(r => r.textContent.trim()).join(" ").slice(0, 80)`);
    console.log(`${at()}: the reply, ${((Date.now() - sent) / 1000).toFixed(1)} s: ${JSON.stringify(reply)}`);
    check(reply.length > 0, "the model answered in the window");
    // Keyhole.exe's tree: the host (node, its child), the engine and its watcher (the host's), and WebView2's processes.
    const before = tree(page.pid), host = before.find(p => p.name === "node.exe" && p.parent === page.pid), engine = before.find(p => p.name === "keyhole-engine.exe");
    const kinds = { "Keyhole.exe": [page.pid], "the host": [host?.pid], "the engine": [engine?.pid], "the engine's watcher": before.filter(p => p.name === "node.exe" && p !== host).map(p => p.pid),
        "WebView2's processes": before.filter(p => p.name === "msedgewebview2.exe").map(p => p.pid) };
    check(!!host && !!engine, `Keyhole.exe ${page.pid} holds its host (node ${host?.pid}) and the engine (${engine?.pid}), with ${before.length} processes in its tree: ${[...new Set(before.map(p => p.name))].join(", ")}`);
    const closed = Date.now();
    windows(page.pid, "Keyhole.App");
    const gone = {};
    while (Date.now() < deadline && Object.keys(gone).length < Object.keys(kinds).length) {
        const now = listed();
        for (const [name, pids] of Object.entries(kinds)) if (!(name in gone) && !pids.some(pid => now.has(pid))) gone[name] = Date.now() - closed;
        await sleep(100);
    }
    for (const name of Object.keys(kinds)) check(name in gone, `${name} ended ${name in gone ? `${(gone[name] / 1000).toFixed(1)} s after the window was closed` : "NOT, before the deadline"}`);
} finally {
    if (page.errors.length) console.log("the page's errors:\n" + [...new Set(page.errors)].join("\n"));
    page.close();
    await removed(home);
}
console.log(failed ? `${failed} FAILED` : "all ok");
process.exit(failed ? 1 : 0);
