// What this PC has of what Keyhole needs (docs/setup.md), as one list for the app's page: each line says whether it
// is fine, and if not, what to do. Asked for before the first start, after a start that failed, and whenever the
// person asks. It reads and starts nothing of the model: the model files are the catalog's (app/models/catalog.mjs),
// each here at its size, and the extras each start would use are those app/engine/modes.mjs names.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { WINDOWS, engineExe } from "./common.mjs";
import { plan } from "./engine/modes.mjs";
import { holder } from "./engine/rig.mjs";
import { releaseHome } from "./host/update-install.mjs";
import { FILES, ITEMS, MODELS, STARTS } from "./models/catalog.mjs";
import { present } from "./models/download.mjs";
import { shortOf } from "./web/figures.js";

const FILE = "The model's file";

/** The line of the model's file, from `last`: the latest load that said what the drive gave it ({ word, rate, file }:
 *  its launcher word, its rate, the file's GB), or null before any. The rate is a figure only: it is not judged. */
export function fileLine(last) {
    if (!last) return { what: FILE, ok: "optional", says: "no load seen yet: each load says the rate the drive gave it, and this line then says it", todo: "", files: true };
    return { what: FILE, ok: true, says: `reads at ${last.rate.toFixed(2)} GB/s at the last load, ${last.word}`, todo: "", files: true };
}

/** A short program's output and errors, and its status: -1 where it could not be started. */
function run(program, args, options = {}) {
    return new Promise(resolve => {
        let child;
        try { child = spawn(program, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], ...options }); } catch (e) { return resolve({ out: "", err: e.message, code: -1 }); } // one that Windows refuses to run
        let out = "", err = "";
        child.stdout.setEncoding("utf8").on("data", chunk => (out += chunk));
        child.stderr.setEncoding("utf8").on("data", chunk => (err += chunk));
        child.on("error", () => resolve({ out, err, code: -1 }));
        child.on("close", code => resolve({ out, err, code }));
        setTimeout(() => child.kill(), 15000);
    });
}

/** The engine's one line of JSON for `args` ({} where it said none): `program` is its command, [the exe] or a stand-in's
 *  [node, script]. */
async function said(program, args) {
    const done = await run(program[0], [...program.slice(1), ...args]);
    try { return { ...JSON.parse(done.out.trim().split(/\r?\n/).filter(l => l.startsWith("{")).at(-1)), code: done.code }; } catch {
        return { code: done.code, error: (done.err.trim().split(/\r?\n/).at(-1) ?? "").replace(/^error: /, "").slice(0, 300) };
    }
}

/** Where the engine's program `exe` is not there: that it is not, and what to do, in a release's folder or a clone; null where it is. */
export function engineLack(exe, repo) {
    if (fs.existsSync(exe)) return null;
    return releaseHome(repo) ? { says: `${path.join("bin", path.basename(exe))} is not in Keyhole's folder`, todo: "An antivirus may have taken it, or the folder was not unpacked whole: unpack the release over it again." }
        : { says: "not built", todo: "Build it: cargo build --release --manifest-path engine/Cargo.toml (docs/setup.md, step 5)." };
}
/** What to do where it is there and does not start. */
export const engineHeld = repo => `${WINDOWS ? "An antivirus may hold it back, or it is not whole" : "It is not whole, or not marked as a program (chmod +x)"}: ${releaseHome(repo) ? "unpack the release over it again" : "build it again (docs/setup.md, step 5)"}.`;

/** Poppler unpacked into Keyhole's tools/poppler (docs/setup.md, step 6) goes on this process's PATH, behind all that is there, as code.sh puts it on Claude Code's: the
 *  model's Read takes pdftoppm from the PATH (tools/read.mjs). Windows' builds alone; Linux has it from its packages. */
export function popplerOnPath(repo) {
    const root = path.join(repo, "tools", "poppler"), list = () => (process.env.PATH ?? "").split(path.delimiter);
    for (const name of WINDOWS && fs.existsSync(root) ? fs.readdirSync(root) : []) {
        const dir = path.join(root, name, "Library", "bin");
        if (fs.existsSync(path.join(dir, "pdftoppm.exe")) && !list().includes(dir)) process.env.PATH = [...list(), dir].join(path.delimiter);
    }
}

/** This user's soft RLIMIT_MEMLOCK on Linux, in bytes (Infinity where unlimited), from /proc/self/limits; null elsewhere
 *  or where it cannot be read. The engine, a child of this process, has the same. */
export function memlock(limits = (() => { try { return fs.readFileSync("/proc/self/limits", "utf8"); } catch { return ""; } })()) {
    const m = /^Max locked memory\s+(\S+)/m.exec(limits);
    return !m ? null : m[1] === "unlimited" ? Infinity : Number.isFinite(+m[1]) ? +m[1] : null;
}

/** Where Linux's Vulkan loader is (libvulkan.so.1), by the dynamic linker's list where `ldconfig` gives one, else the
 *  usual folders; "" where it is not found. */
async function vulkanLoader() {
    const listed = await run("ldconfig", ["-p"]);
    const found = /libvulkan\.so\.1\b.*=>\s*(\S+)/.exec(listed.out)?.[1];
    if (found) return found;
    for (const dir of ["/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/lib/x86_64-linux-gnu", "/lib64", "/usr/local/lib"]) {
        if (fs.existsSync(path.join(dir, "libvulkan.so.1"))) return path.join(dir, "libvulkan.so.1");
    }
    return "";
}

/** The list. `repo`: where the launch scripts are; `bash`: Git's bash ("" if none); `env`: the scripts' environment
 *  with the settings' switches (the models' folder among them); `starts`: what each start's word would use and lack
 *  (app/engine/modes.mjs's `plan` under the settings that word takes; by default under `env`); `port`: the engine's;
 *  `ours`: the app's engine runs now (then RAM and the GPU are its own, and the port answers for it); `last`: the
 *  latest load's figure of the drive (`fileLine`); `dialogs`: the window opens Windows' dialogs itself (Keyhole.exe's),
 *  so PowerShell 7 is not needed for them; `engine`: the engine's command ([the exe], or a stand-in's [node, script]),
 *  asked which GPU it finds and which path its CPU kernels take (`keyhole-engine gpu`) and what other programs hold of
 *  the GPU (`keyhole-engine watch --users`); `ram`: what the next start locks for experts ({ gb, file, auto }: the
 *  setting, or this PC's own figure for the chosen file, app/fit.mjs; `whole` for a model without experts, which lies in
 *  VRAM and locks none: `gb` is then what lies in RAM since the card has no room for it; null where neither says). Each line: { what, ok,
 *  says, todo }, ok being true, false, or "optional" for what only some uses need; the lines about the model files have
 *  `files` too. */
export async function checks({ repo, bash, env, port, ours, last = null, dialogs = false, engine = [engineExe(repo)], ram = null, starts = Object.fromEntries(STARTS.map(s => [s.word, plan(s.word, env, repo)])) }) {
    const lines = [], line = (what, ok, says, todo = "", files = false) => lines.push({ what, ok, says, todo, ...(files && { files }) });
    const [major, minor] = process.versions.node.split(".").map(Number);
    line("Node.js", major > 18 || (major === 18 && minor >= 17), `version ${process.versions.node}`, "Node.js 18.17 or newer (26.13 was the one tried): docs/setup.md, step 1.");
    line("Git for Windows", bash ? true : "optional", bash ? "its bash runs the model's commands" : "not found beside git.exe on the PATH: the model cannot run commands, and Claude Code needs it",
        "Install Git for Windows, so that git.exe is on the PATH: docs/setup.md, step 1.");
    // The engine, and the GPU that it computes on and the path its CPU kernels take, by its own answer (`keyhole-engine gpu`, which opens the GPU as a start does, and
    // none of its memory; the lines are further down). Not asked where it is not built, nor while the app's engine runs on it.
    const exe = engineExe(repo), lack = engineLack(exe, repo), gpu = !ours && (!lack || engine[0] !== exe) ? await said(engine, ["gpu"]) : null, held = gpu?.code === -1;
    line("The engine", !lack && !held, lack?.says ?? (held ? "there, and it does not start" : "there"), lack?.todo ?? (held ? engineHeld(repo) : ""));

    // The model files in the models' folder of the settings: those a start can run, each whole at its size; and for each
    // model with one, the extras its starts use, or go without (app/engine/modes.mjs: `used`, `without`, `faster`).
    {
        const models = env.KEYHOLE_MODELS ? path.resolve(repo, env.KEYHOLE_MODELS) : path.join(repo, "models");
        const runs = FILES.filter(f => !f.checking && f.modes.length && f.shards.every(s => present(models, f, s)));
        line("The model files", runs.length > 0, runs.length ? `${runs.length} to start: ${runs.map(f => f.id).join(", ")}` : `none to start in ${models}`,
            "Download one on the Models page, or choose there the folder your model files are in.", true);
        const extra = id => ITEMS.find(i => i.id === id), named = ids => [...new Set(ids)].map(extra).filter(Boolean);
        const kindOf = x => x.what.replace(/^the /, "").replace(/'s 4-bit copy$/, ""); // "drafting head", "draft model", "vision file"
        for (const m of MODELS) {
            const mine = runs.filter(f => f.model === m.id);
            if (!mine.length) continue;
            const of = key => named(mine.flatMap(f => f.modes.flatMap(x => starts[x.word]?.[key] ?? [])));
            const [used, lacks, faster] = ["used", "without", "faster"].map(of);
            // Another model's extras by that model's name (the uncensored copy's are the stock model's), its own as "its".
            const files = mine.map(f => shortOf(m.name, f.id)).join(", "), whose = m.uses ? `${MODELS.find(u => u.id === m.uses)?.name}'s` : "";
            const kinds = [...new Set(used.map(kindOf))];
            const says = lacks.length ? `${files}; without ${lacks.map(x => `${whose ? `${whose} ${x.what.replace(/^the /, "")}` : x.what} (${x.lack})`).join(" or ")}`
                : `${files}${kinds.length ? `; ${whose || "its"} ${kinds.join(" and ")} here` : ""}${faster.length ? `; ${faster.map(x => x.what).join(" and ")}, made on the Models page, would draft faster` : ""}`;
            line(m.name, lacks.length ? "optional" : true, says, `Download ${lacks.length === 1 ? "it" : "them"} on the Models page.`, true);
        }
    }
    // The rate the drive gave the last load.
    lines.push(fileLine(last));

    // RAM: what the next start locks for experts (the setting, or this PC's own figure for the chosen file), beside what is
    // free. With less free, the engine locks what it is given and holds fewer experts in RAM.
    const gb = n => (n / 1e9).toFixed(1), linux = process.platform === "linux";
    const limit = linux ? memlock() : null;
    if (ours) line("RAM", true, `${gb(os.totalmem())} GB in all; the engine running now holds its part`);
    else if (ram?.whole) line("RAM", os.freemem() >= (ram.gb + 2) * 1e9 ? true : "optional", `${gb(os.freemem())} GB free of ${gb(os.totalmem())}; ${ram.file} lies in the GPU's memory, and a start of it takes about ${Math.ceil(ram.gb + 1)} GB of RAM${ram.gb ? ", most of it for what the card has no room for" : ""}`,
        "Close what holds RAM before a start.");
    else if (ram?.gb != null) {
        const want = ram.gb * 1e9, free = os.freemem(), most = os.totalmem() - 4 * 2 ** 30;
        line("RAM", want > most ? false : free >= want + 1e9 ? true : "optional",
            `${gb(free)} GB free of ${gb(os.totalmem())}; a start of ${ram.file} locks ${ram.gb} GB for experts${ram.auto ? ", this PC's own figure for it" : ", as set"}`,
            want > most ? `Set "RAM for experts" under Settings to ${Math.max(8, Math.floor(most / 1e9) - 2)} GB or less: this PC keeps 4 GB for the system.`
                : "Close what holds RAM before a start: with less free, the engine locks what it is given and holds fewer experts in RAM, and more are read from the drive.");
    } else line("RAM", os.freemem() >= 9e9 ? true : "optional", `${gb(os.freemem())} GB free of ${gb(os.totalmem())}; the engine locks what the start asks for its experts, 8 GB at least`,
        "Close what holds RAM before a start: with less free, the engine holds fewer experts in RAM.");

    if (ours) line("The GPU", true, "the app's engine runs on it now");
    if (gpu && !held) {
        const found = gpu.bytes > 0, mem = gpu.budget || gpu.bytes;
        line("The GPU", found, found ? `${gpu.name}${gpu.integrated ? ", integrated: its memory is the PC's RAM" : ""}; ${gb(mem)} GB of it for the engine, through Vulkan` : `no Vulkan GPU found${gpu.error ? `: ${gpu.error}` : ""}`,
            linux ? "Install the GPU's Vulkan driver and the Vulkan loader (libvulkan1 and mesa-vulkan-drivers on Debian and Ubuntu), and put your user in the render group: docs/linux-app.md."
                : "Install or update the GPU's driver (AMD's, NVIDIA's or Intel's own): the engine computes through Vulkan, which the driver brings.");
        const simd = String(gpu.simd ?? "");
        if (simd) line("The CPU", /avx-?512/i.test(simd) || /avx2/i.test(simd) ? true : "optional",
            /avx-?512/i.test(simd) ? "AVX-512: the experts in RAM are computed on its fastest path" : /avx2/i.test(simd) ? "AVX2, no AVX-512: the experts in RAM are computed on the AVX2 path" : "neither AVX2 nor AVX-512: the experts in RAM are computed on the plain path, several times slower",
            "A processor with AVX2 (most since 2015) computes the experts that RAM holds several times faster; with every expert in VRAM it matters less.");
    }

    // Linux: the GPU's render node, which the engine opens; the RAM it may lock (RLIMIT_MEMLOCK); the Vulkan loader.
    if (linux) {
        let nodes = [];
        try { nodes = fs.readdirSync("/dev/dri").filter(n => /^renderD\d+$/.test(n)).map(n => path.join("/dev/dri", n)); } catch {}
        const open = nodes.filter(n => { try { fs.accessSync(n, fs.constants.R_OK | fs.constants.W_OK); return true; } catch { return false; } });
        line("The GPU's render node", open.length > 0, !nodes.length ? "no /dev/dri/renderD* here: no GPU driver is loaded" : open.length ? `${open.join(", ")} can be opened` : `${nodes.join(", ")} cannot be opened by this user`,
            nodes.length ? "Put your user in the render group: sudo usermod -aG render $USER, then log out and in (docs/linux-app.md)." : "Install the GPU's driver (Mesa's, for AMD and Intel): docs/linux-app.md.");
        const want = ram?.gb != null ? ram.gb * 1e9 : 8e9;
        if (limit != null) line("Locked RAM", limit >= want ? true : "optional", limit === Infinity ? "RLIMIT_MEMLOCK is unlimited: the engine locks the RAM for its experts" : `RLIMIT_MEMLOCK lets the engine lock ${gb(limit)} GB${limit < want ? ` of the ${gb(want)} it asks for: RAM's experts are not locked, and Linux may move them out, which slows replies` : ""}`,
            "Raise it: in /etc/security/limits.d/keyhole.conf, YOURUSER - memlock unlimited, then log in again (ulimit -l says unlimited); under systemd, LimitMEMLOCK=infinity (docs/linux-app.md).");
        const loader = await vulkanLoader();
        line("The Vulkan loader", !!loader, loader ? `${loader}` : "libvulkan.so.1 not found", "Install it: libvulkan1 on Debian and Ubuntu, vulkan-loader on Fedora and Arch (docs/linux-app.md).");
    }

    // The GPU: what other programs hold of its memory now, by Windows' counters under their English names, which the
    // engine reads (`keyhole-engine watch --users`) on a Windows in any language; each by its process's name (tasklist,
    // whose image names are the same in every language). The engine sizes VRAM when it loads.
    if (process.platform === "win32") {
        const by = await said(engine, ["watch", "--users"]), users = Array.isArray(by.users) ? by.users.filter(u => Number.isInteger(u?.pid) && u.bytes > 100 * 2 ** 20) : null;
        const names = {};
        if (users?.length) for (const row of (await run("tasklist", ["/FO", "CSV", "/NH"])).out.split(/\r?\n/)) { const f = /^"([^"]+)","(\d+)"/.exec(row); if (f) names[f[2]] = f[1].replace(/\.exe$/i, ""); }
        const known = (users ?? []).map(u => [u.pid, names[u.pid], Math.round(u.bytes / 2 ** 20)]).filter(([, name]) => name && !/^keyhole-engine$/i.test(name));
        const others = known.filter(([, name]) => !/^dwm$/i.test(name));
        line("Other programs on the GPU", !users ? "optional" : others.length ? "optional" : true,
            !users ? "Windows' counters could not be read" : others.length ? `${others.map(([, name, mb]) => `${name} ${mb} MB`).join(", ")}` : `none holds more than 100 MB of its memory${known.length ? " (Windows' own desktop aside)" : ""}`,
            "The engine takes what VRAM is free when it loads: close the programs that use the GPU before a start, and the experts in VRAM are more.");
        // GPU timeouts: Windows resets a GPU engine that stops answering and keeps a report of it, which the Application
        // log names with its date (WATCHDOG-YYYYMMDD-HHMM). An engine ended in the middle of its GPU work did that
        // (results/placement.md); the scripts now ask it to stop first.
        const watchdog = await run("powershell", ["-NoProfile", "-NonInteractive", "-Command", "$ErrorActionPreference = 'SilentlyContinue'; $since = (Get-Date).AddDays(-7); $seen = @{}; foreach ($e in Get-WinEvent -FilterHashtable @{LogName='Application'; Id=1001; StartTime=$since}) { if (($e.Message -replace '\\s+', ' ') -match 'LiveKernelReports\\\\WATCHDOG\\w*\\\\\\w+-(\\d{8}-\\d{4})\\.dmp') { $seen[$matches[1]] = 1 } }; $recent = @($seen.Keys | Where-Object { [datetime]::ParseExact($_, 'yyyyMMdd-HHmm', $null) -ge $since } | Sort-Object); '{0}|{1}' -f $recent.Count, ($recent | Select-Object -Last 1)"]);
        const [count, last = ""] = watchdog.out.trim().split("|"), at = last.replace(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)$/, "$1-$2-$3 $4:$5");
        line("GPU timeouts", watchdog.code === 0 && /^\d+$/.test(count ?? "") ? (count === "0" || "optional") : "optional",
            !/^\d+$/.test(count ?? "") ? "Windows' log could not be read" : count === "0" ? "none logged by Windows in the last 7 days" : `${count} logged by Windows in the last 7 days, the last at ${at}`,
            "A timeout resets the GPU's engine for a moment. Note what ran then; an engine ended in the middle of its work was one cause, which the scripts now avoid.");
    }

    // The rig: two engines do not fit in memory, so a start waits while another job holds it (engine/rig.mjs; one that has ended holds it no more).
    const who = ours ? "" : (await holder(repo)).slice(0, 300);
    line("The rig", ours || !who ? true : "optional", ours ? "held by the app's engine" : who ? `held by: ${who}` : "free", "A start waits until that job ends (up to 3 minutes for a job, as long as another launch lasts).");
    if (!ours) {
        const answers = await fetch(`http://127.0.0.1:${port}/v1/models`, { signal: AbortSignal.timeout(1500) }).then(() => true, () => false);
        line("The engine's port", !answers, answers ? `${port} answers already: another server runs there` : `${port} is free`, "Close the other server, or choose another port under Settings.");
    }
    const claude = await run(process.platform === "win32" ? "where" : "which", ["claude"]);
    line("Claude Code", claude.code === 0 ? true : "optional", claude.code === 0 ? "found: it can be opened on the engine from the app" : "not found: only the chat window", "Only if you want it as a client: install it so that claude is on the PATH.");
    const poppler = (await run(WINDOWS ? "where" : "which", ["pdftoppm"])).code === 0; // where Read looks for it
    line("Poppler", poppler ? true : "optional", poppler ? "PDFs are read as pictures of their pages" : "not there: the model cannot open a PDF", WINDOWS ? "docs/setup.md, step 6, \"Poppler, for PDFs\"." : "Install it: poppler-utils on Debian, Ubuntu and Fedora, poppler on Arch.");
    if (dialogs) return lines;
    const pwsh = await run(process.platform === "win32" ? "where" : "which", ["pwsh"]);
    line("PowerShell 7", pwsh.code === 0 ? true : "optional", pwsh.code === 0 ? "for the folder dialog" : "not found: a folder is typed, not chosen in a dialog", "Install PowerShell 7, or type the folder's path.");
    return lines;
}
