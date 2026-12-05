// What this PC has of what Keyhole needs (docs/setup.md), as one list for the app's page: each line says whether it
// is fine, and if not, what to do. Asked for before the first start, after a start that failed, and whenever the
// person asks. It reads and starts nothing of the model: the model files are the ones chat.sh would name (its dry
// line, KEYHOLE_DRY), checked by their sizes as docs/setup.md gives them.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { engineExe } from "./common.mjs";
import { plan } from "./engine/modes.mjs";

/** docs/setup.md, step 4: the files of Qwen3.8-Flash-Next and their sizes, and Qwen4-35B-A3B's (the words qwen4-35b and
 *  qwen4-35b-exact; app/models/catalog.mjs). */
const SIZES = { "Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf": 10945568, "Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf": 102037963584, "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf": 616703104, "mtp-Qwen3.8-Flash-Next-Q4_0.gguf": 2199652640,
    "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf": 38232743776, "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf": 21760487616, "mtp-Qwen4-35B-A3B-Q8_0.gguf": 2006805984,
    "mmproj-F16.gguf": 899283200 };

/** The rate in GB/s, as a load's line says it, below which the model's file is said to read slowly. Loads on the
 *  drive of record, in the same figure (the bytes over the time a read was in flight; results/qwen-read.md, "The
 *  drive under the run of record's prompt" and "The other large files"): files that had come to read at half the
 *  drive's rate gave 3.08 (Flash-Next's, four days old) and 2.58 GB/s (gpt-oss-120b's, five); gpt-oss-120b's written
 *  anew 5.01, and the 8-bit file, two days old and not slowed, 5.24. 4.0 lies between, with room on either side. */
export const SLOW = 4.0;
const FILE = "The model's file";

/** The line of the model's file, from `last`: the latest load that said what the drive gave it ({ word, rate, file }:
 *  its launcher word, its rate, the file's GB), or null before any. The minutes are this PC's: 3.2 s a GB (a copy of
 *  102 GB took 80 s, its compare 239). */
export function fileLine(last) {
    if (!last) return { what: FILE, ok: "optional", says: "no load seen yet: each load says the rate the drive gave it, and this line then says whether the file reads slowly", todo: "" };
    const at = `${last.rate.toFixed(2)} GB/s at the last load, ${last.word}`;
    if (last.rate >= SLOW) return { what: FILE, ok: true, says: `reads at ${at}`, todo: "" };
    return { what: FILE, ok: false, says: `reads slowly (${at})`, todo: `bash refresh.sh ${last.word} writes it anew in order, about ${Math.max(1, Math.round((last.file * 3.2) / 60))} minutes, the same bytes (docs/setup.md, step 4, "Write the large file anew, in order").` };
}

function run(program, args, options = {}) {
    return new Promise(resolve => {
        const child = spawn(program, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], ...options });
        let out = "", err = "";
        child.stdout.setEncoding("utf8").on("data", chunk => (out += chunk));
        child.stderr.setEncoding("utf8").on("data", chunk => (err += chunk));
        child.on("error", () => resolve({ out, err, code: -1 }));
        child.on("close", code => resolve({ out, err, code }));
        setTimeout(() => child.kill(), 15000);
    });
}

/** The list. `repo`: where the launch scripts are; `bash`: Git's bash ("" if none); `env`: the scripts' environment
 *  with the settings' switches (the models' folder, the lighter weights'); `port`: the engine's; `ours`: the app's
 *  engine runs now (then RAM and the GPU are its own, and the port answers for it); `last`: the latest load's figure of
 *  the drive (`fileLine`); `dialogs`: the window opens Windows' dialogs itself (Keyhole.exe's), so PowerShell 7 is not
 *  needed for them. Each line: { what, ok, says, todo }, ok being true, false, or "optional" for what only some uses need. */
export async function checks({ repo, bash, env, port, ours, last = null, dialogs = false }) {
    const lines = [], line = (what, ok, says, todo = "") => lines.push({ what, ok, says, todo });
    const [major, minor] = process.versions.node.split(".").map(Number);
    line("Node.js", major > 18 || (major === 18 && minor >= 17), `version ${process.versions.node}`, "Node.js 18.17 or newer (26.13 was the one tried): docs/setup.md, step 1.");
    line("Git for Windows", bash ? true : "optional", bash ? "its bash runs the model's commands" : "not found beside git.exe on the PATH: the model cannot run commands, and Claude Code needs it",
        "Install Git for Windows, so that git.exe is on the PATH: docs/setup.md, step 1.");
    const exe = engineExe(repo);
    line("The engine", fs.existsSync(exe), fs.existsSync(exe) ? "there" : "not built", "Build it: cargo build --release --manifest-path engine/Cargo.toml (docs/setup.md, step 5).");

    // The model files, as a start of each mode would name them (app/engine/modes.mjs).
    {
        const dry = word => { const made = plan(word, { ...env, KEYHOLE_VISION: "1" }, repo); return { args: made.args ?? [], err: made.error ?? "", code: made.error ? 1 : 0 }; };
        const [plain, exact, lean, q35] = ["qwen", "qwen-exact", "qwen-lean", "qwen4-35b-exact"].map(dry);
        const named = made => made.args.filter(a => a.endsWith(".gguf")).map(f => (path.isAbsolute(f) ? f : path.join(repo, f)));
        const files = [...new Set([...named(plain), ...named(exact), ...named(q35)])];
        const first = files.find(f => /Qwen3\.8-Flash-Next-IQ4_NL-00001-of-00002\.gguf$/.test(f));
        if (first) files.push(first.replace("00001-of-00002", "00002-of-00002"), path.join(path.dirname(first), "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf"));
        const q35first = named(q35)[0]; // its second part and its head, which a start names only where the head is there
        if (q35first) files.push(q35first.replace("00001-of-00002", "00002-of-00002"), ...["mtp-Qwen4-35B-A3B-Q8_0.gguf", "mmproj-F16.gguf"].map(name => path.join(path.dirname(q35first), name)));
        const look = f => { const size = fs.statSync(f, { throwIfNoEntry: false })?.size; const want = SIZES[path.basename(f)]; return { f, size, fine: size !== undefined && (!want || size === want), want }; };
        const seen = [...new Set(files)].map(look), of = name => seen.find(s => path.basename(s.f) === name);
        const weights = ["Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf", "Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf"].map(of).filter(Boolean);
        const where = first ? path.dirname(first) : path.join(repo, "models");
        const wrong = s => (s.size === undefined ? `${path.basename(s.f)} is missing` : `${path.basename(s.f)} has ${s.size.toLocaleString("en-US")} bytes, not ${s.want.toLocaleString("en-US")}`);
        const part = s => `part ${/00001-of/.test(s.f) ? 1 : 2} of 2 ${s.size === undefined ? "is missing" : `has ${s.size.toLocaleString("en-US")} bytes, not ${s.want.toLocaleString("en-US")}`}`;
        line("The model's weights", weights.length === 2 && weights.every(s => s.fine), weights.length === 2 && weights.every(s => s.fine) ? `both parts, ${(weights.reduce((sum, s) => sum + s.size, 0) / 1e9).toFixed(1)} GB`
            : weights.length === 2 && weights.every(s => s.size === undefined) ? "both parts are missing" : weights.filter(s => !s.fine).map(part).join("; ") || "chat.sh named no model file",
            `Download them into ${where} (docs/setup.md, step 4), or name their folder under Settings, Model files.`);
        const head = of("mtp-Qwen3.8-Flash-Next-Q4_0.gguf");
        line("The drafting head", head?.fine ? true : "optional", head?.fine ? "for qwen and qwen-exact" : `${head ? wrong(head) : "not named"}: qwen starts without it, slower, and qwen-exact does not start without it unless the head is turned off under Settings`, "Download it with the weights (docs/setup.md, step 4).");
        const eyes = of("mmproj-Qwen3.8-Flash-Next-Q8_0.gguf");
        line("The vision file", eyes?.fine ? true : "optional", eyes?.fine ? "the model sees pictures" : `${eyes ? wrong(eyes) : "not named"}: the model does not see pictures without it`, "Download it with the weights (docs/setup.md, step 4).");
        const leanSays = lean.err.trim().split("\n").at(-1) ?? "";
        line("The lighter weights", lean.code === 0 ? true : "optional", lean.code === 0 ? "for qwen-lean" : `${leanSays || "not there"}: only qwen-lean needs them`, "Make them once (docs/setup.md, step 6: about 200 s), or name their folder under Settings.");
        const q4 = ["Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"].map(of).filter(Boolean), q4head = of("mtp-Qwen4-35B-A3B-Q8_0.gguf"), q4eyes = of("mmproj-F16.gguf");
        const q4fine = q4.length === 2 && q4.every(s => s.fine);
        line("Qwen4-35B-A3B", q4fine ? true : "optional", q4fine ? `for qwen4-35b-exact and qwen4-35b, ${(q4.reduce((sum, s) => sum + s.size, 0) / 1e9).toFixed(1)} GB; ${q4head?.fine ? "its drafting head too" : "without its drafting head it writes slower"}; ${q4eyes?.fine ? "its vision file too" : "without its vision file it does not see pictures"}`
            : `${q4.filter(s => !s.fine).map(wrong).join("; ") || "not named"}: only qwen4-35b-exact and qwen4-35b need it`,
            "Download it under Models and downloads, into the folder of the other models.");
        // The file made from it with the experts in 4 bits (the word qwen4-35b-q4): not downloaded, made on this PC.
        const q4bit = q35first && fs.statSync(q35first.replace("Qwen4-35B-A3B-Q8_0-00001", "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001"), { throwIfNoEntry: false })?.size;
        line("Qwen4-35B-A3B, 4-bit experts", q4bit ? true : "optional", q4bit ? `for qwen4-35b-q4, ${(q4bit / 1e9).toFixed(1)} GB beside its n-gram table` : "not made: only qwen4-35b-q4 needs it",
            "Make it once from the 8-bit file: docs/qwen4-35b.md, \"The experts in 4 bits\" (7 minutes).");
        // The uncensored copy (the word qwen4-35b-unc), made on this PC from OpenUncensored's 8-bit file.
        const unc = q35first && fs.statSync(path.join(path.dirname(path.dirname(q35first)), "Qwen4-35B-A3B-Uncensored-GGUF", "Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf"), { throwIfNoEntry: false })?.size;
        line("Qwen4-35B-A3B uncensored, 4-bit experts", unc ? true : "optional", unc ? `for qwen4-35b-unc, ${(unc / 1e9).toFixed(1)} GB with its n-gram table` : "not made: only qwen4-35b-unc needs it",
            "Make it once from OpenUncensored's 8-bit file: docs/qwen4-35b.md, \"An uncensored copy\".");
    }
    // The rate the drive gave the last load: on some drives a model's file reads at half the drive's rate after some days.
    lines.push(fileLine(last));

    // RAM: the engine locks 24 GB for experts and asks Windows for 25 of working set; Windows refuses while it is not free.
    const gb = n => (n / 1e9).toFixed(1);
    if (ours) line("RAM", true, `${gb(os.totalmem())} GB in all; the engine running now holds its part`);
    else line("RAM", os.freemem() >= 25e9 ? true : os.totalmem() >= 30e9 ? "optional" : false, `${gb(os.freemem())} GB free of ${gb(os.totalmem())}; the engine locks 24 GB for experts and asks for 25`,
        os.totalmem() >= 30e9 ? "Close what holds RAM before a start: with less free, the engine locks less (down to 18 GB) and holds fewer experts." : "The engine was built for 32 GB of RAM; with less, set RAM for experts lower under Settings.");

    // The GPU: what other programs hold of its memory now (Windows' counters). The engine sizes VRAM when it loads.
    if (process.platform === "win32") {
        const script = "$ErrorActionPreference = 'SilentlyContinue'; $byPid = @{}; foreach ($s in (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage').CounterSamples) { if ($s.InstanceName -match 'pid_(\\d+)_') { $byPid[[int]$matches[1]] += $s.CookedValue } };"
            + "foreach ($k in $byPid.Keys) { if ($byPid[$k] -gt 100MB) { $p = Get-Process -Id $k; '{0}|{1}|{2}' -f $k, $p.ProcessName, [math]::Round($byPid[$k] / 1MB) } }";
        const done = await run("powershell", ["-NoProfile", "-NonInteractive", "-Command", script]);
        const users = done.out.split(/\r?\n/).filter(Boolean).map(row => row.trim().split("|")).filter(([pid, name, mb]) => /^\d+$/.test(pid) && name && /^\d+$/.test(mb ?? "") && !/^keyhole-engine$/i.test(name));
        const others = users.filter(([, name]) => !/^dwm$/i.test(name ?? ""));
        line("The GPU", done.code === -1 ? "optional" : others.length ? "optional" : true,
            done.code === -1 ? "Windows' counters could not be read" : others.length ? `other programs hold ${others.map(([, name, mb]) => `${name} ${mb} MB`).join(", ")} of its memory` : `no other program holds more than 100 MB of its memory${users.length ? " (Windows' own desktop aside)" : ""}`,
            "The engine takes what VRAM is free when it loads: close the programs that use the GPU before a start, and the experts in VRAM are more.");
        // GPU timeouts: Windows resets a GPU engine that stops answering and keeps a report of it, which the Application
        // log names with its date (WATCHDOG-YYYYMMDD-HHMM). An engine ended in the middle of its GPU work did that
        // (results/qwen-vram.md); the scripts now ask it to stop first.
        const watchdog = await run("powershell", ["-NoProfile", "-NonInteractive", "-Command", "$ErrorActionPreference = 'SilentlyContinue'; $since = (Get-Date).AddDays(-7); $seen = @{}; foreach ($e in Get-WinEvent -FilterHashtable @{LogName='Application'; Id=1001; StartTime=$since}) { if (($e.Message -replace '\\s+', ' ') -match 'LiveKernelReports\\\\WATCHDOG\\w*\\\\\\w+-(\\d{8}-\\d{4})\\.dmp') { $seen[$matches[1]] = 1 } }; $recent = @($seen.Keys | Where-Object { [datetime]::ParseExact($_, 'yyyyMMdd-HHmm', $null) -ge $since } | Sort-Object); '{0}|{1}' -f $recent.Count, ($recent | Select-Object -Last 1)"]);
        const [count, last = ""] = watchdog.out.trim().split("|"), at = last.replace(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)$/, "$1-$2-$3 $4:$5");
        line("GPU timeouts", watchdog.code === 0 && /^\d+$/.test(count ?? "") ? (count === "0" || "optional") : "optional",
            !/^\d+$/.test(count ?? "") ? "Windows' log could not be read" : count === "0" ? "none logged by Windows in the last 7 days" : `${count} logged by Windows in the last 7 days, the last at ${at}`,
            "A timeout resets the GPU's engine for a moment. Note what ran then; an engine ended in the middle of its work was one cause, which the scripts now avoid.");
    }

    // The rig: two engines do not fit in memory, so a start waits while another job holds it.
    const shared = bash ? (await run("git", ["-C", repo, "rev-parse", "--path-format=absolute", "--git-common-dir"])).out.trim() : "";
    const who = path.join(shared || path.join(repo, "results", "cache"), "rig.lock", "who");
    const holder = fs.existsSync(who) ? fs.readFileSync(who, "utf8").trim().slice(0, 300) : "";
    line("The rig", ours || !holder ? true : "optional", ours ? "held by the app's engine" : holder ? `held by: ${holder}` : "free", "A start waits until that job ends (up to 3 minutes for a job, as long as another launch lasts).");
    if (!ours) {
        const answers = await fetch(`http://127.0.0.1:${port}/v1/models`, { signal: AbortSignal.timeout(1500) }).then(() => true, () => false);
        line("The engine's port", !answers, answers ? `${port} answers already: another server runs there` : `${port} is free`, "Close the other server, or choose another port under Settings.");
    }
    const claude = await run(process.platform === "win32" ? "where" : "which", ["claude"]);
    line("Claude Code", claude.code === 0 ? true : "optional", claude.code === 0 ? "found: it can be opened on the engine from the app" : "not found: only the chat window", "Only if you want it as a client: install it so that claude is on the PATH.");
    const poppler = fs.existsSync(path.join(repo, "tools", "poppler")) && fs.readdirSync(path.join(repo, "tools", "poppler")).some(dir => fs.existsSync(path.join(repo, "tools", "poppler", dir, "Library", "bin", "pdftoppm.exe")));
    line("Poppler", poppler ? true : "optional", poppler ? "PDFs are read as pictures of their pages" : "not there: the model cannot open a PDF", "docs/setup.md, step 6, \"Poppler, for PDFs\".");
    if (dialogs) return lines;
    const pwsh = await run(process.platform === "win32" ? "where" : "which", ["pwsh"]);
    line("PowerShell 7", pwsh.code === 0 ? true : "optional", pwsh.code === 0 ? "for the folder dialog" : "not found: a folder is typed, not chosen in a dialog", "Install PowerShell 7, or type the folder's path.");
    return lines;
}
