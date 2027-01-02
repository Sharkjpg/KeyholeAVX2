// The Keyhole app's hold on the engine: the host (app/host) started with --app starts, stops and starts again the
// engine itself, with the choices made on its page, and no shell: a mode's files and flags are app/engine/modes.mjs's
// (as chat.sh names them for the terminal), the rig's lock app/engine/rig.mjs's (the same lock and queue as chat.sh's
// and rig.sh's), and the engine's process app/engine/serve.mjs's.
//
// Who starts whom, and what ends when:
//
//   the host ─┬─ the window: when it is gone, the host stops the engine and ends
//             ├─ (waits for the rig, takes its lock)
//             ├─ keyhole-engine serve ── watched by app/engine/watch.mjs, apart from the host: if the host is gone
//             │                           while the engine runs, the watcher stops it and frees the rig
//             └─ keyhole-engine job keep ── the tools' commands and all they start, in one Windows job that ends
//                                            with the host (app/tools/job.mjs)
//
// Stop asks the engine to stop (its stop file), ends it if it is still there 3 s later (25 where it keeps chats on the
// drive and may be writing one, app/engine/serve.mjs), and frees the rig; a stop
// while the start waits for the rig ends the wait. What it logs is counts and seconds; why a start could not begin
// (a file that is missing, the port taken) is shown on the page, as it is.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { CTX as BENCH_CTX, bencher, othersNow } from "./bench.mjs";
import { history } from "./bench/history.mjs";
import { engineExe, fold } from "./common.mjs";
import { checks, engineHeld, engineLack, fileLine, popplerOnPath } from "./checks.mjs";
import { dense, earlierFigures, fitHere, fits, fitsAt, heldAt, ramVars, sparing } from "./fit.mjs";
import { ITEMS, MODELS, STARTS } from "./models/catalog.mjs";
import { advice } from "./engine/advice.mjs";
import { asked as asksFaster, leftOut, proven } from "./engine/faster.mjs";
import { cause, whyEnded } from "./engine/ended.mjs";
import { brief, inspect } from "./engine/inspect.mjs";
import { address, addresses } from "./engine/lan.mjs";
import { loadOf, loadsFile, loadsKept } from "./engine/load.mjs";
import { FAMILIES, WORDS, nameOf, plan, ramAsked, served } from "./engine/modes.mjs";
import { take } from "./engine/rig.mjs";
import { savedChats } from "./engine/saved.mjs";
import { answers, launch as launchEngine, patience } from "./engine/serve.mjs";
import { downloads, httpGet, present } from "./models/download.mjs";
import { elsewhere } from "./models/elsewhere.mjs";
import { maker } from "./models/make.mjs";
import { keeper, lacking } from "./models/own.mjs";
import { parts, watch as pcWatch } from "./pc.mjs";
import { resets, wevtutil } from "./resets.mjs";
import { tuner } from "./tune.mjs";
import { ADVANCED, AUTO, CONTEXTS, OWN, PLAIN, SWITCHES, contexts, described, file as realFile, folder as real, goesBy, isOwn, launch, ownFiles, ownWord, spareSet, startWord, takes } from "./settings.mjs";
import { VERSION } from "./version.mjs";
import { asStarted, drafting, effortOf } from "./web/figures.js";

/** The catalog as the page shows it: each model and its files, their packing, modes and flags, without the shards' hashes
 *  (`sums`: whether every shard has one, so that it can be checked). */
const shownFile = f => ({ id: f.id, says: f.says ?? "", version: f.version ?? "", news: f.news ?? "", repo: f.repo ?? "", quant: f.quant, kind: f.kind, made: f.made ?? "", from: f.from ?? "", how: f.how ?? "", sums: f.shards.length > 0 && f.shards.every(s => !!s.sha256), checking: !!f.checking, more: !!f.more, low: !!f.low, fit: f.fit ?? null,
    modes: f.modes.map(x => ({ word: x.word, name: x.name, more: !!x.more })) });
const SHOWN = MODELS.map(m => ({ id: m.id, name: m.name, short: m.short ?? "", tab: m.tab ?? "", about: m.about, uses: m.uses ?? "",
    extras: m.extras.map(x => ({ id: x.id, what: x.what, about: x.about ?? "", lack: x.lack ?? "", made: x.made ?? "", from: x.from ?? "", how: x.how ?? "", news: x.news ?? "", sums: x.shards.every(s => !!s.sha256) })),
    files: m.files.map(shownFile) }));
/** The model that the files of one's own stand under, where there are any; each with its name, its family's model and the word that it goes by. */
const OWN_MODEL = { id: "own", name: "Your own files", short: "", tab: "Your files", about: "Files that you added: another maker's file of a model in the list, a fine-tune or an uncensored copy. They stay where they are on your drive.", uses: "", extras: [] };

const refuse = (status, words) => Object.assign(new Error(words), { status });
const WINDOWS = process.platform === "win32";
/** The panels' pace, Task Manager's fastest: a sample of the engine's figures every EVERY ms, and its graphs' last minute
 *  of them (`POINTS`). */
const EVERY = 500, POINTS = 120;

/** The environment of a script of the launchers: this process's, with Git's programs on the PATH (as Git's own
 *  starter of bash adds them), without what would send the scripts elsewhere or give Claude Code an MCP server that
 *  the settings do not name, and with `more`. */
export function shellEnv(bash, more = {}) {
    const env = Object.fromEntries(Object.entries(process.env).filter(([name]) => !/^KEYHOLE_(CLAUDE_IN|ENGINE|COMMAND|DRY|CLIENT|SERVED|MCP|MCP_OWN)$/i.test(name)));
    if (WINDOWS && bash) {
        const git = path.resolve(bash, "..", "..", ".."), name = Object.keys(env).find(key => key.toUpperCase() === "PATH") ?? "PATH";
        env[name] = [path.join(git, "mingw64", "bin"), path.join(git, "usr", "bin"), env[name]].join(path.delimiter);
        env.MSYSTEM ??= "MINGW64";
    }
    return { ...env, ...more };
}

/** The file dialog's title, by what the file is for: the page names one of these, never its own words. */
export const PICKS = { lora: "A LoRA adapter", model: "The model's GGUF file (its first part, where it is split)", ple: "The n-gram (engram, PLE) table's GGUF file",
    mtp: "A drafting head's GGUF file (mtp-*.gguf)", vision: "A vision file (mmproj-*.gguf)" };

/** The folder dialog of Windows, through PowerShell 7, in front of the Edge window; or, with `file`, its dialog for a
 *  GGUF file (unsloth's .gguf_file too) titled `title` (one of PICKS). Its text is fixed; the folder it opens at and
 *  the title are given as variables of its environment. "" if it was cancelled. (Keyhole.exe's window opens Windows'
 *  dialogs itself: app/host/shell.mjs.) */
export async function pick(from, file = false, title = PICKS.lora) {
    if (!WINDOWS) return pickLinux(from, file, title);
    const script = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; [void][System.Windows.Forms.Application]::SetHighDpiMode('SystemAware');"
        + "$owner = [System.Windows.Forms.Form]@{ TopMost = $true; ShowInTaskbar = $false; Opacity = 0; FormBorderStyle = 'None'; StartPosition = 'CenterScreen'; Size = [System.Drawing.Size]::new(1, 1) }; $owner.Show(); $owner.Activate();"
        + (file ? "$dialog = [System.Windows.Forms.OpenFileDialog]@{ Title = $env:KEYHOLE_PICK_TITLE; Filter = 'GGUF files (*.gguf, *.gguf_file)|*.gguf;*.gguf_file|All files|*.*'; InitialDirectory = $env:KEYHOLE_PICK };"
            + "if ($dialog.ShowDialog($owner) -eq 'OK') { [Console]::Out.Write($dialog.FileName) }"
            : "$dialog = [System.Windows.Forms.FolderBrowserDialog]@{ Description = 'The folder the model works in'; UseDescriptionForTitle = $true; SelectedPath = $env:KEYHOLE_PICK };"
            + "if ($dialog.ShowDialog($owner) -eq 'OK') { [Console]::Out.Write($dialog.SelectedPath) }");
    const done = await brief("pwsh", ["-NoProfile", "-NonInteractive", "-Command", script], { env: { ...process.env, KEYHOLE_PICK: from || os.homedir(), KEYHOLE_PICK_TITLE: title } });
    if (done.code === -1) throw refuse(500, "the folder dialog needs PowerShell 7 (pwsh), which was not found");
    return done.out.trim();
}

/** Linux: the same dialogs through zenity (GTK) or kdialog (KDE), whichever is found first, opened at `from`. "" if it
 *  was cancelled. (The app's own window opens GTK's dialogs itself: app/host/shell.mjs.) */
async function pickLinux(from, file, title = PICKS.lora) {
    const at = from || os.homedir();
    if (!file) title = "The folder the model works in";
    const zenity = ["zenity", ["--file-selection", `--title=${title}`, `--filename=${path.join(at, path.sep)}`, ...(file ? ["--file-filter=GGUF files | *.gguf *.gguf_file", "--file-filter=All files | *"] : ["--directory"])]];
    const kdialog = ["kdialog", ["--title", title, ...(file ? ["--getopenfilename", at, "GGUF files (*.gguf *.gguf_file)"] : ["--getexistingdirectory", at])]];
    for (const [program, args] of [zenity, kdialog]) {
        const done = await brief(program, args, {});
        if (done.code !== -1) return done.code === 0 ? done.out.trim() : "";
    }
    throw refuse(500, "the folder dialog needs zenity or kdialog, and neither was found");
}

/** The last of a log, for why its engine ended (engine/ended.mjs). */
function endOf(log) {
    try { const size = fs.statSync(log).size, fd = fs.openSync(log, "r"), bytes = Buffer.alloc(Math.min(size, 65536)); fs.readSync(fd, bytes, 0, bytes.length, size - bytes.length); fs.closeSync(fd); return bytes.toString("utf8"); } catch { return ""; }
}

/** Resolves when Windows no longer lists the process `pid`, or after 30 s; gives the milliseconds it took. Its exit
 *  code is no sign: a killed engine had one at once, and was still listed (and held its memory) while it tore down. */
async function vanished(pid) {
    const t0 = Date.now();
    for (;;) {
        const listed = WINDOWS ? (await brief("tasklist", ["/FI", `PID eq ${pid}`, "/NH", "/FO", "CSV"], {})).out.includes(`"${pid}"`) : (() => { try { return process.kill(pid, 0); } catch { return false; } })();
        if (!listed || Date.now() - t0 > 30000) return Date.now() - t0;
        await new Promise(resolve => setTimeout(resolve, 150));
    }
}

/** A log on this PC: the file opened in the program the system has for it (`file`), or its folder in the system's file
 *  manager with the file selected. The path is one argument, with no shell. */
function showLog(target, file = true) {
    const quiet = { detached: true, stdio: "ignore" };
    if (!WINDOWS) return spawn("xdg-open", [file ? target : path.dirname(target)], quiet).on("error", () => {}).unref();
    spawn("explorer.exe", [file ? `"${target}"` : `/select,"${target}"`], { ...quiet, windowsVerbatimArguments: true }).on("error", () => {}).unref();
}

/** A terminal of its own for Claude Code: cmd's `start /wait` opens a new console (or a tab of Windows Terminal, where
 *  that is the default) and waits for it, so this process ends when it is closed. cmd itself is not shown. */
function terminalOf({ starter, script, effort, folder, env }) {
    if (!WINDOWS) return linuxTerminal({ starter, script, effort, folder, env });
    const line = `/d /s /c "start "Keyhole - Claude Code" /wait "${starter}" "${script}" --effort ${effort}"`;
    return spawn(process.env.ComSpec || "cmd.exe", [line], { cwd: folder, env, stdio: "ignore", windowsHide: true, windowsVerbatimArguments: true });
}

/** Linux: a terminal of its own for Claude Code, one that runs until its window is closed, so that this process ends
 *  then too: $TERMINAL if it is set, else the first found of the common ones, each started so that it waits. Bash and
 *  code.sh by their whole paths, and the effort's word, as separate arguments: no shell reads them. */
export function linuxTerminal({ starter, script, effort, folder, env }) {
    const command = [starter, script, "--effort", effort], title = "Keyhole - Claude Code";
    const found = name => (path.isAbsolute(name) ? fs.existsSync(name) : (env.PATH ?? process.env.PATH ?? "").split(path.delimiter).some(dir => dir && fs.existsSync(path.join(dir, name))));
    const terminals = [
        ["konsole", ["--nofork", "-p", `tabtitle=${title}`, "-e", ...command]],
        ["gnome-terminal", ["--wait", `--title=${title}`, "--", ...command]],
        ["kitty", ["--title", title, ...command]],
        ["alacritty", ["--title", title, "-e", ...command]],
        ["foot", ["--title", title, ...command]],
        ["wezterm", ["start", "--always-new-process", "--", ...command]],
        ["xfce4-terminal", ["--disable-server", `--title=${title}`, "-x", ...command]],
        ["xterm", ["-T", title, "-e", ...command]],
    ];
    const own = (env.TERMINAL ?? process.env.TERMINAL ?? "").trim(), its = terminals.find(([name]) => name === path.basename(own))?.[1]; // one of these as it wants it: gnome-terminal and xfce4-terminal take no command behind -e
    const chosen = own && found(own) ? [own, its ?? ["-e", ...command]] : terminals.find(([name]) => found(name));
    if (!chosen) throw refuse(409, "no terminal was found to open Claude Code in (konsole, gnome-terminal, kitty, alacritty, foot, wezterm, xfce4-terminal or xterm; or set TERMINAL): start it from a terminal with code.sh (docs/setup.md)");
    return spawn(chosen[0], chosen[1], { cwd: folder, env, stdio: "ignore" });
}

/** The engine, owned. `repo`: Keyhole's folder; `bash`: Git's bash (for Claude Code's terminal only); `settings`:
 *  the store (app/settings.mjs); `log`: the engine's log; `engine`: the engine's command (its exe, or a stand-in's
 *  [node, script] in the checks); `hooks`: what the host does for it (`emit`, `move` to another folder, `effort`,
 *  `started` when a new engine's log begins, `gone` when it has ended, `busy`, `abort` a turn, `wide`, `note`: the
 *  log's last error, `say`: a line of the host's log, `settings` when they have changed, `mcp`: the MCP servers as the
 *  page shows them, host/mcp-link.mjs); `dialog`: the folder and file dialog (`pick`, or the
 *  native window's, app/host/shell.mjs); `events`: Windows' event logs as resets.mjs reads them (the checks give their own);
 *  `updates`: the check for a newer release of Keyhole (host/updates.mjs), whose finding the page is told; `crashed`: the
 *  app's last run, where it ended without closing ({ since, log }: app/logs.mjs, `lastRun`), else null; `shows`: what opens
 *  a log on this PC (`showLog`; the checks give their own); `others()`: the VRAM that other programs hold now (bench.mjs,
 *  `othersNow`); `nics`: this PC's network adapters, as os.networkInterfaces() gives them, none where it fails (`switchLan`); `every`: the ms between two looks at them, and at the chats kept. */
export function owner({ repo, bash, settings, log, hooks, opens, updates, crashed = null, shows = showLog, engine = [engineExe(repo)], get = httpGet, dialog = pick, events = wevtutil, others: othersHold = () => othersNow(engine), nics = () => { try { return os.networkInterfaces(); } catch { return {}; } }, every = { networks: 3000, saved: 5000 } }) {
    let phase = "idle"; // idle, waiting (for the rig), starting, loading, ready, stopping, ended
    let child = null, winpid = 0, holder = "", why = "", since = 0, ran = null, said = [], next = null, attempt = null;
    let advised = null; // what to do after a start that ended or could not begin, by its words (engine/advice.mjs), or null
    let locks = null; // the GB of RAM that the start asked for its experts; null where its model has none
    let leaving = false; // the engine has ended, and its process still lets go of its memory (`vanished`)
    /** Whether an engine is there, from a start's first step to the end of its process: no other begins meanwhile. */
    const taken = () => !!child || leaving || starting() || phase === "stopping";
    const modes = WORDS; // the words a start takes, and what each is
    const contextsOf = Object.fromEntries(modes.map(m => [m.word, contexts(m.word)])); // and the contexts each takes
    // The files of one's own (models/own.mjs): what the engine said of each, and each as a file of the catalog, by its word.
    const ask = async files => {
        const said = await inspect(engine, files, 30000, modelsFolder());
        hooks.say(`app: the engine looked at a file of one's own: ${said.ok ? "it would start" : "it would not start"}${FAMILIES[said.family] ? `, ${said.family}` : ""}, ${said.errors.length} errors, ${said.warnings.length} warnings`);
        return said;
    };
    const added = keeper({ list: () => settings.get().own, ask, kept: path.join(path.dirname(settings.file), "own-files.json"), release: VERSION, tell: () => tell(),
        learned: (id, family) => { try { settings.set({ own: settings.get().own.map(p => (p.id === id ? { ...p, family } : p)) }); tunes.look(); } catch {} } });
    const owns = () => settings.get().own.map(p => ({ ...added.entry(p), here: added.exists(p.model) })), ownThere = () => settings.get().own.filter(p => added.exists(p.model));
    /** The profile of a start's word, where it is of a file of one's own; that word's family, and the catalog's word whose settings, switches and efforts it takes. */
    const profileOf = word => (isOwn(word) ? settings.get().own.find(p => ownWord(p) === word) ?? null : null), like = word => goesBy(word, profileOf(word)?.family);
    /** What the settings give a start of `word` (settings.mjs, `launch`). */
    const setFor = (word, card = pc?.gpu) => launch(settings.get(), word, card, profileOf(word)?.family);
    /** Whether a start of `word` with the variables `env` has a drafting head or a draft model to write with. */
    const draftsWith = (word, env) => { const p = profileOf(word); return p ? env.KEYHOLE_HEAD !== "0" && !!added.said(p)?.mtp?.file : drafting(plan(word, env, repo).used); };
    let claudeAt = "", terminal = null; // Claude Code's command, if this PC has one, and its terminal while it is open
    // The engine's log: fed by host/start.mjs's single incremental poll (`onLog`) when running inside the host, so the
    // log is read once instead of twice. Falls back to the 1 s tail poll only when nothing has fed `onLog`.
    const kept = loadsFile(settings.file);
    let loads = loadsKept(settings.file), load = null, tail = [], size = -1, fed = false;
    /** The load of the engine that runs, kept as this PC's last one of its file and context; what the one before had proven of the card stays (`works`). */
    function keep(now) {
        const key = `${ran.mode} ${ran.context}`, faster = now.faster ?? loads[key]?.faster;
        load = { ...now, ...(faster && { faster }) };
        loads = { ...loads, [key]: load };
        try { fs.mkdirSync(path.dirname(kept), { recursive: true }); fs.writeFileSync(kept + ".part", JSON.stringify(loads)); fs.renameSync(kept + ".part", kept); } catch {}
    }
    /** Whether a long prompt of the start `word` has been read with Faster reading on this PC, by this release, whose kernels may be new, and with the card's driver of now
     *  (engine/faster.mjs): an engine that ends later ends of something else. */
    const borne = () => `${VERSION}, driver ${pc?.gpu?.driver || "unknown"}`, works = word => Object.entries(loads).some(([key, l]) => key.startsWith(`${word} `) && l.faster === borne());
    function takeLog(lines, seen = null) {
        let changed = false;
        if (!load && ran && seen) {
            keep({ ...seen, when: Date.now() });
            // The look's line of the model's file follows this load at once; the rest of the look stays as it was.
            if (seen.drive && checked?.lines) checked = { ...checked, lines: withDrive(checked.lines) };
            watchLoads(); // and, twice a second from now on, the loads it puts on the GPU, the CPU and the drive
            changed = true;
        }
        if (load && ran && !works(ran.mode) && used && asksFaster(JSON.parse(used).env) && proven(lines)) {
            keep({ ...load, faster: borne() });
            changed = true;
        }
        return changed;
    }
    const onLog = (text, seen = null) => {
        fed = true;
        const lines = text.split(/\r?\n/).filter(line => line.trim()).map(line => line.slice(0, 300));
        if (lines.length) tail = [...tail, ...lines].slice(-14);
        if (takeLog(lines, seen)) tell();
        else if (lines.length) hooks.emit({ type: "tail", tail });
    };
    const watching = setInterval(() => {
        if (fed || (!winpid && phase !== "ended")) return;
        const now = fs.statSync(log, { throwIfNoEntry: false })?.size ?? 0;
        if (now === size) return;
        size = now;
        let text = "";
        try { const fd = fs.openSync(log, "r"), bytes = Buffer.alloc(Math.min(now, 16384)); fs.readSync(fd, bytes, 0, bytes.length, now - bytes.length); fs.closeSync(fd); text = bytes.toString("utf8"); } catch { return; }
        const lines = text.split(/\r?\n/).filter(line => line.trim());
        tail = lines.slice(-14).map(line => line.slice(0, 300));
        if (takeLog(lines, loadOf(lines))) tell();
        else hooks.emit({ type: "tail", tail });
    }, 1000);
    watching.unref();
    // This PC's parts (pc.mjs), read once, for the panels.
    let pc = null;
    const reading = parts(engine).then(found => { pc = found; forgetEarlierFigures(); tell(); }, () => {}); // a start waits for it: its defaults are reckoned from it
    // The VRAM other programs hold on the card, read once the parts are and at each look, while no engine runs (bench.mjs
    // `othersNow`, as Measure reads it): the defaults are reckoned with it (fit.mjs, `gpu.others`).
    let others = null;
    const readOthers = () => (child || winpid || leaving ? Promise.resolve() : othersHold().then(bytes => { if (bytes != null && !child && !winpid) { others = bytes; tell(); } }, () => {}));
    reading.then(readOthers);
    /** This PC as its defaults are reckoned: its parts, with what its other programs held of the card when last read, and what the person has set to be left free there. */
    const pcNow = () => sparing(pc?.gpu && others != null && !pc.gpu.integrated ? { ...pc, gpu: { ...pc.gpu, others } } : pc, spareSet(settings.get()));
    reading.then(() => tunes.look()).catch(() => {}); // each file's tune, as a load would take it (tune.mjs), once this PC's defaults are known
    /** The context and the RAM stay "auto" (a context of 0, no RAM set) until the person sets them: each start reckons
     *  them from its own file and this PC (fit.mjs), and the Start page shows that file's figures before it is started.
     *  Earlier versions settled them at the first open from the settings' mode, Flash-Next's before any file was chosen,
     *  and kept those for every file started after: where the settings still hold that pair, it is put back to auto, once
     *  (the setting `fixed`). */
    function forgetEarlierFigures() {
        const s = settings.get();
        if (!pc || s.fixed.includes("figures")) return;
        const patch = earlierFigures(s, pc);
        try { settings.set({ ...patch, fixed: [...s.fixed, "figures"] }); } catch { return; }
        if (patch) hooks.say(`app: the context of ${s.context} and the ${s.ramGb} GB of RAM that an earlier version set from Flash-Next's file before any was chosen are auto again: each start reckons them from its own file`);
    }
    // For the panels, what the engine's process holds of RAM and VRAM (`usage`: Windows' own counts, its working set, its
    // dedicated VRAM and the card's in all) from its start, and the loads it puts on the GPU, the CPU and the drives
    // (`hw`) from its load, when it holds the GPU: the last minute of each (`POINTS` samples), for the graphs. Both come
    // from one watch of its process, a sample every EVERY ms (pc.mjs, `watch`), begun once it has a process and ended
    // when that is gone. Each sample goes to the page as an event of its own, which is small; the app's whole view
    // carries them too, for a page that opens or reloads.
    let usage = null, hw = null, watched = 0, unwatch = () => {};
    function follow() {
        if (watched === winpid) return;
        unwatch();
        [watched, unwatch] = [winpid, () => {}];
        if (!winpid) return;
        const pid = winpid;
        unwatch = pcWatch(pid, engine, now => {
            if (pid !== winpid) return; // that engine has ended since
            const { gpu, cpu, drive, ...held } = now;
            usage = { ...held, at: Date.now() };
            if (hw) hw = { gpu: [...hw.gpu, gpu].slice(-POINTS), cpu: [...hw.cpu, cpu].slice(-POINTS), drive: [...hw.drive, drive].slice(-POINTS), points: POINTS };
            hooks.emit({ type: "hw", hw, usage });
        }, EVERY);
    }
    setInterval(follow, EVERY).unref();
    /** The graphs begin: the engine holds the GPU. */
    function watchLoads() {
        follow();
        hw = { gpu: [], cpu: [], drive: [], points: POINTS };
    }
    // The GPU's resets that Windows logged (resets.mjs): looked for at each start, since the last look, and after an
    // engine that ended by itself. Each goes into the engine's log as a line of its own, and so into the conversation's
    // (host/chat-log.mjs), and onto the page: `reset`, those of this start or of this end. `pending`: those an end found
    // while a new start had begun, which open that start's log.
    const gpu = resets({ file: path.join(path.dirname(settings.file), "resets.json"), read: events });
    let reset = null, pending = [];
    /** After an engine that ended by itself: Windows' resets since its start, at once and again 15 s later, since a
     *  reset's report can come after the engine it ended. Each line goes under the log's last. */
    async function lookAfter(mine) {
        for (const wait of [0, 15000]) {
            await new Promise(resolve => setTimeout(resolve, wait).unref());
            if (mine !== attempt || phase !== "ended") return;
            const found = await gpu.look();
            if (!found.length) continue;
            if (mine !== attempt || phase !== "ended") { pending.push(...found); return; }
            try { fs.appendFileSync(log, found.map(r => r.line + "\n").join("")); } catch {}
            reset = { when: "end", list: [...(reset?.when === "end" ? reset.list : []), ...found] };
            hooks.say(`app: Windows logged ${found.length} reset${found.length === 1 ? "" : "s"} of the GPU since the engine's start`);
            tell();
        }
    }
    // `stale`: the settings have changed since the engine running now was started with them. `mcp`: the MCP servers, how
    // each stands and whether it is switched on (host/mcp-link.mjs; no value of a variable or a header). `absent`: the
    // settings' folders and files that are not there now; `trouble`: what was wrong with the settings' file as it was
    // read, and where it is kept as it was (settings.mjs).
    if (crashed) hooks.say(`app: the app's last run ended without closing${crashed.log ? `; its log is kept as ${path.relative(repo, crashed.log)}` : ""}`);
    const trouble = settings.trouble?.() ?? null;
    if (trouble) hooks.say(`app: the settings file could not be taken whole: ${trouble.why}; it is kept as ${path.basename(trouble.kept)}`);
    const view = (own = owns()) => ({ phase, holder, why, slowed: slowed?.ready && !settings.get().faster ? slowed.why : "", lanNear, advice: advised?.says ?? "", crashed: crashed && { since: crashed.since, log: crashed.log ? path.relative(repo, crashed.log) : "" }, said: said.slice(-6), since, ran, engine: winpid || null, modes, settings: settings.get(), absent: settings.absent?.() ?? [], trouble: settings.trouble?.() ?? null, contexts: CONTEXTS, contextsOf: { ...contextsOf, ...Object.fromEntries(settings.get().own.map(p => [ownWord(p), contexts(OWN, p.family)])) }, chosen: startWord(settings.get()), repo, load, loads, tail, pc: pcNow(), usage, hw,
        schema: described(pc?.gpu), switches: SWITCHES, saved: saved.view(), stale: !!ran && !!child && !!used && same(setFor(ran.mode, cardThen)) !== same(JSON.parse(used)), changed: changedSince(), teardown, checks: checked, claude: { found: !!claudeAt, open: !!terminal, folder: terminal?.folder },
        mcp: hooks.mcp?.() ?? null, models: fetched.view(), catalog: own.length ? [...SHOWN, shownOwn(own)] : SHOWN, fits: fits(pcNow(), settings.get().context, loads, own), fitsAt: fitsAt(pcNow(), CONTEXTS, loads, own), make: makes.view(), bench: bench.view(), tune: tunes.view(), starts: startsNow(), reset, update: updates?.view() ?? null,
        checking: added.checking() });
    const shownOwn = own => ({ ...OWN_MODEL, files: own.map(f => ({ ...shownFile(f), name: f.name, family: f.family, of: f.of, like: like(f.id), here: f.here, size: f.size, path: f.path, folder: f.folder, own: settings.get().own.find(p => p.id === f.own), said: added.said(settings.get().own.find(p => p.id === f.own)) })) });
    // Where the network's other devices reach the engine started last, the key they need, and this PC's addresses they
    // are let in on and those left closed to them (engine/lan.mjs); `lanTold`, the addresses that engine was last given.
    let lan = null, lanTold = "", lanBusy = Promise.resolve();
    // This PC's addresses for the network's other devices while the setting `lan` is on, the engine running or not
    // (engine/lan.mjs: those open to them, those left closed, and the one they reach it by), so that the card can say
    // before a start where they will reach it; null while the setting is off.
    let lanNear = null;
    async function lookNear() {
        const found = settings.get().lan ? addresses(nics()) : null, next = found && { ...found, address: await address(found) };
        if (JSON.stringify(next) !== JSON.stringify(lanNear)) { lanNear = next; tell(); }
    }
    let startedWith = null, cardThen = null; // the settings the engine running now was started with, for what has changed since (`changedSince`), and this PC's card as it was known then
    /** A start's variables and flags in one order, so that two of the same compare the same however they were made. */
    const same = given => JSON.stringify({ env: Object.fromEntries(Object.entries(given.env ?? {}).sort()), flags: given.flags ?? [] });
    /** The settings that take a start (`restart`, settings.mjs) and have changed since the engine running now was started
     *  with them: each its key, label, unit, and the values then and now, for the notice that offers the restart. */
    const changedSince = () => {
        if (!ran || !child || !startedWith) return [];
        const now = settings.get(), key = k => JSON.stringify(now[k] ?? null) === JSON.stringify(startedWith[k] ?? null);
        return described(pc?.gpu).filter(d => d.restart && !key(d.key)).map(d => ({ key: d.key, label: d.label, unit: d.unit ?? "", kind: d.kind ?? "", from: startedWith[d.key] ?? null, to: now[d.key] ?? null }));
    };
    /** The network's other devices let in or shut out by the engine that runs, as the setting `lan` (and its key `lanKey`)
     *  changes, and while they are let in, on this PC's addresses as they change (`moved`, every 3 s: another network, a
     *  new lease, a cable, a VPN; engine/lan.mjs says which are let in): its door takes both at once
     *  (engine/src/server/door.rs, POST /keyhole/lan), so neither needs a start of the engine, which would drop the
     *  context it holds. Where the engine cannot take the setting (not yet listening, or of a release before this one),
     *  the setting waits for its next start, as `stale` and `changed` then say; new addresses are given at the next look.
     *  One word to the engine at a time. */
    function switchLan(moved = false) {
        return (lanBusy = lanBusy.then(async () => {
            if (!child || !used) return;
            const given = JSON.parse(used), now = settings.get(), key = now.lan && now.lanKey ? now.lanKey : "", has = given.env.KEYHOLE_LAN_KEY ?? "";
            const found = key ? addresses(nics()) : null, at = found?.open.map(a => a.address) ?? [];
            if (moved ? !key || has !== key || JSON.stringify(at) === lanTold : has === key) return;
            const port = portNow();
            try {
                const r = await fetch(`http://127.0.0.1:${port}/keyhole/lan`, { method: "POST", headers: { "content-type": "application/json" },
                    body: JSON.stringify({ key, at }), signal: AbortSignal.timeout(5000) });
                const answer = await r.json().catch(() => ({}));
                if (!r.ok) throw new Error(answer?.error?.message ?? `it answered ${r.status}`);
                took("KEYHOLE_LAN_KEY", key);
                if (startedWith) startedWith = { ...startedWith, lan: now.lan, lanKey: now.lanKey };
                lanTold = key ? JSON.stringify(at) : "";
                lan = key ? await lanOf(port, key, found, answer.refused) : null;
                hooks.say(`app: other devices on the network ${!key ? "shut out" : `let in on ${answer.at?.length ?? 0} of this PC's addresses${moved ? ", which changed" : ""}`}; the engine runs on`);
            } catch (e) {
                if (!moved) hooks.say(`app: the running engine did not ${key ? "let other devices in" : "shut other devices out"} (${e.message}): it takes the setting at its next start`);
            }
            tell();
        }).catch(() => {}));
    }
    /** Where the engine that runs answers: at the port that it was started with, whatever the setting says since. */
    const portNow = () => +(JSON.parse(used || "{}").env?.KEYHOLE_PORT ?? 8080);
    /** The engine that runs has taken a variable's new value ("": the variable is gone): its start counts as made with it. */
    const took = (name, value) => {
        const given = JSON.parse(used);
        if (value) given.env[name] = value; else delete given.env[name];
        used = JSON.stringify(given);
    };
    // Chats kept on the drive (engine/saved.mjs), in a folder beside the settings.
    const saved = savedChats({ folder: path.join(path.dirname(settings.file), "saved"), tell: () => tell() });
    let savedBusy = Promise.resolve();
    /** The settings `saved` and `savedGb`, taken at once: by the engine that runs, at the end of the reply it writes
     *  (engine/src/server/door.rs, POST /keyhole/saved), its context going on, where a start would drop the very chat to
     *  be kept; and once the setting is off, by the drive. */
    const switchSaved = () => (savedBusy = savedBusy.then(async () => {
        const wanted = () => launch(settings.get(), ran?.mode).env.KEYHOLE_SAVED_GB, mine = child;
        while (mine && child === mine && used && wanted() !== undefined && JSON.parse(used).env.KEYHOLE_SAVED_GB !== wanted()) {
            if (hooks.busy() || phase !== "ready") { await new Promise(resolve => setTimeout(resolve, 500).unref()); continue; }
            const gb = wanted();
            try {
                const r = await fetch(`http://127.0.0.1:${portNow()}/keyhole/saved`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ gb: +gb }) });
                const answer = await r.json().catch(() => ({}));
                if (!r.ok) { hooks.say(`app: the running engine keeps no chats on the drive: ${answer?.error?.message ?? `it answered ${r.status}`}`); break; }
                if (child !== mine) break;
                took("KEYHOLE_SAVED_GB", gb);
                hooks.say(`app: chats are ${+gb ? `kept on the drive, ${gb} GB of them at most` : "no longer kept on the drive"}; the engine runs on`);
            } catch { await new Promise(resolve => setTimeout(resolve, 3000).unref()); } // another program's reply took longer than a request waits, or the engine is ending
        }
        await tidySaved();
        tell();
    }).catch(() => {}));
    /** With the setting off and no engine that still keeps chats, what was kept goes. */
    const tidySaved = () => (settings.get().saved || (child && +(JSON.parse(used || "{}").env?.KEYHOLE_SAVED_GB ?? 0) > 0) ? saved.look() : saved.empty());
    tidySaved().catch(() => {});
    setInterval(() => { if (settings.get().saved) saved.look().catch(() => {}); }, every.saved).unref();
    setInterval(() => { switchLan(true); lookNear().catch(() => {}); }, every.networks).unref();
    lookNear().catch(() => {});
    /** `lan` for an engine at `port` that lets other devices in with `key` on the open addresses of `found` (lan.mjs,
     *  `addresses`), where it did not refuse them (`refused`, its answer's "ADDRESS:PORT: why"). */
    const lanOf = async (port, key, found, refused = []) => {
        const no = (refused ?? []).map(r => ({ address: r.slice(0, r.indexOf(":")), why: r.slice(r.indexOf(": ") + 2) }));
        const open = found.open.filter(a => !no.some(n => n.address === a.address));
        return { url: `http://${await address({ open })}:${port}`, key, open, closed: found.closed, refused: no };
    };
    /** At a start that lets other devices in with `key`: `lan`, and the variable that gives the engine the addresses. */
    const lanStart = async (port, key) => {
        const found = addresses(nics()), at = found.open.map(a => a.address);
        [lan, lanTold] = key ? [await lanOf(port, key, found), JSON.stringify(at)] : [null, ""];
        return key ? { KEYHOLE_LAN_AT: at.join(",") } : {};
    };
    let used = "", teardown = 0; // teardown: how long the last engine's process was still listed after its script had ended, in ms
    const tell = () => hooks.emit({ type: "app", app: view() });
    // The models' files: downloads (app/models/download.mjs) into the models' folder of the settings. A finished
    // download looks at this PC again. A file updated to a newer release has the files made here from it made again:
    // they were made from the earlier one. The SHA-256 the app reads of files whose release it must know are kept
    // beside the settings (sums.json). None is deleted, updated or read so while an engine may read it, the app's own, a measurement's or a tune's. A file that another program has downloaded (`programs`, app/models/elsewhere.mjs) is
    // linked to in place of a download.
    const modelsFolder = () => { const named = settings.get().models; return named ? (path.isAbsolute(named) ? named : path.join(repo, named)) : path.join(repo, "models"); };
    const programs = elsewhere({ folder: modelsFolder });
    const fetched = downloads({ folder: modelsFolder, others: programs, tell: () => tell(), done: (id, how) => { if (how?.updated) remake(id); look(); tunes.look(); added.look(true); }, say: line => hooks.say(line), get,
        running: () => taken() || bench.busy() || tunes.busy(), sums: path.join(path.dirname(settings.file), "sums.json") });
    const remake = id => {
        for (const m of ITEMS.filter(i => i.from === id && i.shards.every(s => present(modelsFolder(), i, s)))) {
            try { makes.start(m.id, { again: true }); } catch (e) { hooks.say(`models: ${m.id} was not made again from ${id}'s newer release: ${e.message}`); }
        }
    };
    const makes = maker({ folder: modelsFolder, root: repo, engine, tell: () => tell(), running: () => taken() || tunes.busy(), done: () => { look(); tunes.look(); }, say: line => hooks.say(line), kept: (file, sha) => fetched.keep(file, sha), older: id => fetched.older(id) });
    /** Each start's word with what a start of it would lack now (app/engine/modes.mjs): why it cannot start, the extras
     *  it would go without, and the ones made on this PC that would make it faster. */
    const startsNow = (away = settings.absent?.()) => Object.fromEntries([...STARTS.map(s => {
        const p = plan(s.word, setFor(s.word).env, repo);
        return [s.word, { error: absentFor(s.word, away) || p.error || "", used: p.used ?? [], without: p.without ?? [], faster: p.faster ?? [], drafts: drafting(p.used) }];
    }), ...settings.get().own.map(p => {
        // Of a file of one's own by the engine's own word of it: what stops its load, and the draft model that it found.
        const word = ownWord(p), said = added.said(p), set = setFor(word).env, made = plan({ own: p }, set, repo, [], added.exists), off = { head: set.KEYHOLE_HEAD === "0", vision: set.KEYHOLE_VISION === "0" };
        return [word, { error: (added.exists(p.model) ? "" : made.error) || (said && !said.ok ? said.errors[0] ?? "the engine does not read it" : "") || (said ? made.error ?? "" : ""), used: [], faster: [], drafts: draftsWith(word, set),
            without: lacking(p, said).filter(id => !off[ITEMS.find(i => i.id === id).kind]) }];
    })]);
    /** The settings a start of `word` reads that name a folder or a file which is not there now (settings.mjs, `absent`):
     *  why it cannot start, or "". A file of one's own names its own files, not the models' folder. */
    function absentFor(word, away = settings.absent?.()) {
        const gone = (away ?? []).filter(a => a.key !== "folder" && takes(ADVANCED[a.key]?.only, like(word)) && !(isOwn(word) && ["models", "lora", "lora35"].includes(a.key)));
        return gone.length ? `${gone.map(a => a.path).join(" and ")} ${gone.length === 1 ? "is not there: plug in its drive" : "are not there: plug in their drives"}, or choose another in the settings` : "";
    }
    /** Refuses what would write into the models' folder while the folder the settings name is not there: a drive not
     *  plugged in, whose letter another drive may have now. */
    function modelsThere() {
        const gone = (settings.absent?.() ?? []).find(a => a.key === "models");
        if (gone) throw refuse(409, `${gone.path} is not there: plug in its drive, or choose another folder for the models`);
    }
    const env = more => shellEnv(bash, more);
    // "Measure this PC" (bench.mjs): each run as a start of the file would be at the README's context, this PC's settings
    // and all (its RAM, its models' folder, its switches), but no LoRA adapter (the model as it is released); the switches
    // and flags of the settings go into its report (Faster reading by the engine's own word, bench.mjs). Its results are kept beside the settings (benchmarks.json). A file of
    // one's own ("own:ID") takes the settings that a start of it takes, and its family's RAM where none is set, as a start.
    const measured = word => {
        const own = profileOf(word), given = setFor(word), file = fileOf(word), auto = fitHere(file, pcNow(), BENCH_CTX, loads);
        delete given.env.KEYHOLE_LORA;
        const extra = [...(settings.get().switches ?? []).filter(sw => given.env[sw.name] === sw.value).map(sw => `${sw.name}=${sw.value}`), ...given.flags];
        return { env: { ...given.env, KEYHOLE_CTX: String(BENCH_CTX), ...ramVars(file, pcNow(), BENCH_CTX, given.env, loads, own ? ramAsked(own.family) : null) }, flags: given.flags, extra,
            ramDefault: auto.ram, ramSet: given.env.KEYHOLE_RAM_GB != null };
    };
    const measurements = path.join(path.dirname(settings.file), "benchmarks.json");
    const bench = bencher({ root: repo, engine, folder: modelsFolder, owns: ownThere, env, pc: () => pc, tell: () => tell(), far: live => hooks.emit({ type: "bench", live }), say: line => hooks.say(line), kept: measurements,
        running: () => taken() || makes.busy() || tunes.busy(), vars: measured });
    // "Tune for this card" (tune.mjs): the engine's tune of a start's file with its files, flags and switches as "Measure
    // this PC" runs it (a context of 32,768, no LoRA adapter), with the engine stopped; and each file's tune as a load
    // would take it, from `engine inspect`, for the Start page and the Benchmark tab. Its shapes are of exact mode's kernels:
    // it runs without Faster reading, whose kernels are others.
    const tuned = word => { const v = measured(word); delete v.env.KEYHOLE_READ16; return v; };
    const tunes = tuner({ root: repo, engine, folder: modelsFolder, owns: ownThere, env, pc: () => pc, tell: () => tell(), say: line => hooks.say(line), vars: tuned,
        running: () => taken() || makes.busy() || bench.busy() });
    let closing = false; // the host's end: a tune stopped then does not start the engine again
    // What this PC has (app/checks.mjs): before the first start (no load kept yet), after a start that failed, and
    // when the person asks. One look at a time.
    let checked = null;
    // The latest load kept that said what the drive gave it, with its mode's word: the look's line of the model's file.
    // (A load seen while a look runs is in it too: the line is made again once the look is done.)
    const lastDrive = () => Object.entries(loads).filter(([, l]) => l.drive).map(([key, l]) => ({ word: key.split(" ")[0], when: l.when, ...l.drive })).sort((a, b) => b.when - a.when)[0] ?? null;
    const withDrive = lines => lines.map(l => (l.what === fileLine(null).what ? fileLine(lastDrive()) : l));
    async function look() {
        if (checked?.busy) return;
        checked = { ...checked, busy: true };
        tell();
        const searched = programs.look().then(() => tell(), e => hooks.say(`models: other programs' folders were not looked through: ${e.message}`));
        await Promise.race([reading, new Promise(resolve => setTimeout(resolve, 3000).unref())]); // this PC's parts, for the RAM's figure
        readOthers();
        popplerOnPath(repo); // unpacked since
        const s = settings.get(), given = launch(s), file = fileOf(startWord(s));
        // What the next start of the settings' mode locks for experts: the setting, else this PC's own figure for its file.
        // A model without experts lies in VRAM: a start of it locks none, and takes RAM for what of the model and its context the card has no room for.
        const its = dense(file) ? (file.fit ? fitHere(file, pcNow(), heldAt(file, pcNow(), s.context), loads) : {}) : null, name = file?.name ?? file?.id ?? s.mode;
        const auto = file && fitHere(file, pcNow(), s.context, loads).ram, ram = its ? { gb: ((its.old ?? 0) + (its.moved ?? 0)) / 1e9, file: name, whole: true } : s.ramGb != null ? { gb: s.ramGb, file: name, auto: false } : auto != null ? { gb: auto, file: name, auto: true } : null;
        const lines = withDrive(await checks({ repo, bash, env: env(given.env), starts: startsNow(), port: +(given.env.KEYHOLE_PORT ?? 8080), ours: !!child, dialogs: dialog !== pick, engine, ram }).catch(e => [{ what: "The look", ok: false, says: e.message, todo: "" }]));
        await Promise.race([searched, new Promise(resolve => setTimeout(resolve, 5000).unref())]); // a folder on a drive that does not answer: it is told when it does
        for (const c of programs.closed()) lines.push({ what: `The models in ${c.by}`, ok: "optional", says: `${c.dir} is closed to your user, so Keyhole cannot see whether a file it runs is there already`,
            todo: c.todo ? `To let Keyhole read it, run ${c.todo} in a terminal, log out and in again, then look again` : "" });
        checked = { lines, when: Date.now() };
        hooks.say(`app: looked at this PC: ${lines.filter(l => l.ok === true).length} fine, ${lines.filter(l => l.ok === false).length} not fine, ${lines.filter(l => l.ok !== true && l.ok !== false).length} for some uses`);
        tell();
    }
    setTimeout(() => added.look(), 0); // files of one's own that have changed, or that this release has not looked at
    popplerOnPath(repo);
    setTimeout(look, 0); // at every opening (about 2 s), once the host holds this owner: the start screen sums it up in one line

    // Claude Code on this engine: its command, if this PC has one, and the terminal it runs in while it is open.
    brief(WINDOWS ? "where" : "which", ["claude"], {}).then(done => { claudeAt = done.code === 0 ? done.out.split(/\r?\n/)[0].trim() : ""; tell(); });

    /** Opens Claude Code in a terminal of its own, in the working folder, on the engine that runs: code.sh with
     *  KEYHOLE_SERVED=1 starts only its client half (no rig, no server; the context is the engine's own). The
     *  terminal is a new console that cmd's `start /wait` opens and waits for, so the host knows when it is closed.
     *  On that command line stand only Git's bash and code.sh, by their whole paths (Keyhole's own, checked to hold
     *  no character cmd would read), and the effort's word; the folder is the process's working folder, and the
     *  rest are variables of its environment: KEYHOLE_MCP, the MCP servers the setting "MCP servers" switches on (their
     *  names, with commas between them), gives Claude Code those servers, and KEYHOLE_MCP_OWN is where the app keeps its
     *  own list of them. */
    async function claudeCode() {
        if (!claudeAt) throw refuse(409, "Claude Code's command was not found on this PC");
        if (terminal) throw refuse(409, "Claude Code is open already");
        if (phase !== "ready") throw refuse(409, "the engine is not ready");
        if (hooks.busy()) throw refuse(409, "a reply is being written: stop it first");
        const starter = WINDOWS ? path.resolve(bash, "..", "..", "..", "bin", "bash.exe") : bash || "/bin/bash", script = path.join(repo, "code.sh"), folder = process.cwd();
        if ([starter, script].some(p => /["%^&|<>!\r\n]/.test(p))) throw refuse(409, "Keyhole's folder or Git's has a character in its path that a terminal's command line would read: start Claude Code from a terminal with code.sh (docs/setup.md)");
        const { effort: chosen, mcp } = settings.get(), effort = dense(fileOf(ran?.mode)) ? ran.thinks : chosen;
        const servers = mcp.length ? { KEYHOLE_MCP: mcp.join(","), KEYHOLE_MCP_OWN: path.join(path.dirname(settings.file), "mcp-servers.json") } : {};
        const child = (opens ?? terminalOf)({ starter, script, effort, folder, env: env({ KEYHOLE_SERVED: "1", KEYHOLE_PORT: String(portNow()), KEYHOLE_CLAUDE_IN: folder, KEYHOLE_NODE: process.execPath, ...servers }) });
        const mine = (terminal = { child, folder, since: Date.now() });
        const over = words => { if (terminal !== mine) return; terminal = null; hooks.say(`app: Claude Code's terminal ${words}`); for (const resolve of closed.splice(0)) resolve(); tell(); };
        child.on("exit", () => over(`was closed after ${((Date.now() - mine.since) / 1000).toFixed(0)} s`));
        // One that cannot be started has no end that is told: it was never open.
        await new Promise((opened, failed) => child.on("spawn", opened).on("error", e => { if (!child.pid) over(`did not start (${e.code ?? e.message})`); failed(refuse(409, `its terminal did not start (${e.code ?? e.message})`)); }));
        hooks.say("app: Claude Code's terminal was opened");
        tell();
    }
    const closed = [];

    /** What the engine's word is (the panel's state) while the app holds the engine's state, or "" where the log's state stands. */
    const word = () => ({ idle: "Not started", waiting: "Waiting for the rig", starting: "Starting", stopping: "Stopping", ended: "The engine has stopped" })[phase] ?? (phase === "loading" && !load ? "Loading the model" : "");

    /** A saved model of one's own by its id, or a refusal. */
    const ownOf = id => settings.get().own.find(p => p.id === id) ?? (() => { throw refuse(400, "there is no model of one's own by that id"); })();
    /** Checks a start's choices, each by its rule; a mode must be one of the modes' words, or the word of a file of one's own ("own:ID", or `own` with its id, else
     *  the one the settings have chosen). `effort` is the word chosen, which the settings keep with the start it was
     *  chosen for (`effortFor`, this one where the call does not say), and `thinks` the model's own effort by it. */
    function choose(b) {
        const asked = String(b.mode ?? ""), own = isOwn(asked) ? ownOf(asked !== OWN ? asked.slice(OWN.length + 1) : typeof b.own === "string" ? b.own : settings.get().ownId) : null, mode = own ? ownWord(own) : asked;
        if (!own && !modes.some(m => m.word === mode)) throw refuse(400, "a mode is one of the launch script's words");
        const takes = contexts(mode, own?.family), goes = word => (isOwn(word) ? like(word) : word);
        const effort = b.effort ?? settings.get().effort, effortFor = PLAIN.effortFor.check(goes(b.effortFor ?? (b.effort == null ? settings.get().effortFor : mode))), context = b.context ?? settings.get().context;
        if (!["low", "medium", "high", "xhigh", "max"].includes(effort)) throw refuse(400, "the effort is low, medium, high, xhigh or max");
        if (context !== AUTO && !takes.includes(context)) throw refuse(400, `the context of ${own ? own.name : mode} is one of ${takes.join(", ")}, or 0 for this PC's longest`);
        return { mode, like: like(mode), effort, effortFor, thinks: effortOf(like(mode), effort, effortFor), context, folder: real(b.folder ?? settings.get().folder), ...(own && { own: { id: own.id, name: own.name } }) };
    }

    /** The settings' effort taken by the chat of the engine that runs, from its next message on: it goes with each request (host/turn.mjs), so that no start is needed. */
    function thinkNow() {
        if (!ran) return;
        const { effort, effortFor } = settings.get(), thinks = effortOf(ran.like, effort, effortFor);
        Object.assign(ran, { effort, effortFor, thinks });
        hooks.effort(thinks);
    }

    /** The file of a start's word: the catalog's, or one of one's own as one of these. */
    const fileOf = word => { const p = profileOf(word); return p ? added.entry(p) : STARTS.find(s => s.word === word)?.file; };

    /** A start: the rig waited for and taken, the port found free, the engine started. The choices and the settings
     *  reach the engine as arguments and variables of its process, never as text of a command line, and each value has
     *  passed its setting's check (app/settings.mjs, `launch`). A setting the mode's engine does not take is left out
     *  (`only`), and kept for the modes that do. A stop while the start waits ends the wait; a start that cannot begin
     *  says why, in words the page shows, and leaves the rig free. So does one that fails inside the app (the settings'
     *  file refused by an antivirus, a full drive, the engine's log that cannot be opened): its error is the page's
     *  words, and the host goes on. */
    async function begin(choice) {
        const mine = (attempt = { abort: new AbortController() }), held = { rig: null, run: null };
        try {
            await beginning(choice, mine, held);
        } catch (e) {
            hooks.say(`app: a start failed inside the app (${e.code ?? e.name ?? "error"})`);
            if (held.run) return; // the engine runs, and its end is watched: what failed after it began is the log's line alone
            held.rig?.release();
            failed(mine, /^spawn\b/.test(e.syscall ?? "") ? notRun(e) : `the app could not start the engine: ${e.message}`);
        }
    }
    /** Why the engine's program did not start, in words: the system's error `e`. */
    const notRun = e => `the engine's program does not start (${e?.code ?? e?.message}). ${engineHeld(repo).replace(/\.$/, "")}`;
    async function beginning(choice, mine, held) {
        const wished = choice; // as it was asked for, its context perhaps "auto"
        settings.set({ mode: choice.own ? OWN : choice.mode, effort: choice.effort, effortFor: choice.effortFor, context: choice.context, folder: choice.folder, ...(choice.own && { ownId: choice.own.id }) });
        hooks.move(choice.folder);
        hooks.effort(choice.thinks);
        [phase, ran, why, holder, said, winpid, since, load, tail, size, fed, usage, advised, locks] = ["starting", choice, "", "", [], 0, Date.now(), null, [], -1, false, null, null, null];
        const gone = () => mine !== attempt || mine.abort.signal.aborted;
        tell(); // the page hears of the start before its answer comes back
        // This PC's defaults for the file (fit.mjs): the context where the choice is "auto", the RAM to lock where no setting
        // names one. Before this PC's parts are read (a second or so after the app opens) they wait for them, 3 s at most;
        // without them, 32,768 and the mode's own RAM.
        await Promise.race([reading, new Promise(resolve => setTimeout(resolve, 3000))]);
        if (gone()) return ended(mine);
        // The context and the RAM where the settings say "auto": the chosen file's on this PC, reckoned at each start, and
        // kept "auto" (so that a start of another file reckons its own).
        const file = fileOf(choice.mode), asked = choice.context, given = setFor(choice.mode, (cardThen = pc?.gpu ?? null));
        // A model without experts takes a longer context where it goes without its draft model.
        const drafts = dense(file) && draftsWith(choice.mode, given.env), autoNow = () => asStarted(fitHere(file, pcNow(), 0, loads), drafts).context ?? 32768;
        ran = choice = { ...choice, context: asked === AUTO ? autoNow() : asked };
        used = JSON.stringify(given);
        startedWith = settings.get();
        const port = +(given.env.KEYHOLE_PORT ?? 8080), key = given.env.KEYHOLE_LAN_KEY;
        hooks.port(port);
        const lanAt = await lanStart(port, key);
        const vars = { ...given.env, ...lanAt, ...("KEYHOLE_SAVED_GB" in given.env && { KEYHOLE_SAVED: saved.folder }), KEYHOLE_CTX: String(choice.context), ...ramVars(file, pcNow(), choice.context, given.env, loads, choice.own ? ramAsked(profileOf(choice.mode)?.family) : null) };
        hooks.say(`app: a start for a context of ${choice.context}`);
        tell();
        const lack = path.isAbsolute(engine[0]) && engineLack(engine[0], repo);
        if (lack) return failed(mine, `the engine's program is not there (${lack.says}). ${lack.todo.replace(/\.$/, "")}`);
        // A model of one's own is checked again first (its files may have changed since it was saved): a start that would
        // stop at its load is said here, in the engine's own words, and the family found gives the flags.
        let own = null;
        if (choice.own) {
            own = profileOf(choice.mode);
            if (!own) return failed(mine, "that model of one's own is no longer saved");
            const said = await added.check(own).catch(e => ({ ok: false, errors: [e.message] }));
            if (gone()) return ended(mine);
            if (!said.ok) return failed(mine, `${own.name} would not start: ${said.errors.join("; ") || "the engine's check says so"}`);
            own = profileOf(choice.mode) ?? own;
        }
        const planned = () => plan(own ? { own } : choice.mode, vars, repo, given.flags);
        let made = planned();
        const away = absentFor(choice.mode);
        if (away || made.error) return failed(mine, away || made.error);
        locks = made.args.includes("--ram-gb") ? +made.args[made.args.indexOf("--ram-gb") + 1] : null;
        const rig = (held.rig = await take(repo, { signal: mine.abort.signal, told: who => { if (!gone()) { [phase, holder] = who ? ["waiting", who] : ["starting", ""]; tell(); } } }));
        if (!rig) return ended(mine);
        if (gone()) { rig.release(); return ended(mine); }
        [phase, holder] = ["starting", ""];
        tell();
        if (await answers(port)) { rig.release(); return failed(mine, `port ${port} already answers: another server runs there (this engine in another window, or another program). Close it and start again`); }
        // A model that lies whole in VRAM finds its room beside what the other programs hold now: where its context is auto, that is read once more with the rig
        // taken, since an engine that this start waited for is not among them any longer.
        if (dense(file) && asked === AUTO) {
            await readOthers();
            const context = autoNow();
            if (context !== choice.context) {
                ran = choice = { ...choice, context };
                vars.KEYHOLE_CTX = String(context);
                made = planned();
                hooks.say(`app: beside what other programs hold of the GPU now, a context of ${context}`);
            }
        }
        // Windows' resets of the GPU since the last look: the log's first lines. What the look after the last engine's end (`lookAfter`), still under way as this start began,
        // finds is pending once this one's own look is done: one look at a time.
        const seen = await gpu.look(), found = [...pending.splice(0), ...seen];
        reset = { when: "start", since: found[0]?.since ?? null, list: found };
        if (found.length) hooks.say(`app: Windows logged ${found.length} reset${found.length === 1 ? "" : "s"} of the GPU since the app's last look`);
        if (gone()) { pending.unshift(...found); rig.release(); return ended(mine); }
        const run = (held.run = launchEngine({ root: repo, program: engine, args: served(made.args, vars, port, made.family), env: env({ ...vars, ...made.env }), log, rig, first: found.map(r => r.line + "\n").join(""),
            ends: () => patience({ ...vars, ...JSON.parse(used).env }) }));
        [child, winpid, phase, since] = [run, run.child.pid ?? 0, "loading", Date.now()];
        run.ended.then(async code => {
            rig.release();
            if (mine !== attempt) return;
            const by = phase === "stopping" ? ", as asked" : ", by itself", pid = winpid;
            hooks.gone();
            const end = endOf(log), words = cause(end); // why it ended, in the log's words; "" where it gave no cause
            [child, winpid, holder, usage, hw] = [null, 0, "", null, null];
            unwatch();
            // The engine's process may still be letting go of its memory once it has ended: on the real engine it was still
            // listed half a second later. Nothing is said to have stopped, and no next start begins, before it is gone: a restart
            // asked for meanwhile begins then, and a stop has that end for its own.
            leaving = true;
            const after = pid ? await vanished(pid) : 0, asked = phase === "stopping";
            leaving = false;
            teardown = after;
            hooks.say(`app: the engine ended (status ${code}) ${((Date.now() - since) / 1000).toFixed(1)} s after its start${by}; its process was gone ${(after / 1000).toFixed(1)} s later`);
            saved.ended();
            tidySaved().catch(() => {}); // the chat it wrote as it ended, or the last of them where the setting is off
            const last = pid ? whyEnded(end, code) : notRun(run.error());
            if (!asked && !closing && pid && leftOut({ env: given.env, words, worked: works(choice.mode) }) && slower({ ...wished, effort: ran.effort, effortFor: ran.effortFor, thinks: ran.thinks }, last)) return; // the effort as it was chosen last (`thinkNow`)
            if (slowed && !slowed.ready) restored(); // the start without it came no further: it was something else
            if (asked) phase = "idle";
            else [phase, why, advised] = ["ended", last, advice(words, adviceAt())];
            if (!asked) look(); // what this PC has, after an engine that ended by itself
            settle(asked);
            if (!asked) lookAfter(mine); // did Windows reset the GPU?
        }).catch(e => hooks.say(`app: the engine's end was not followed to its last step (${e.code ?? e.name ?? "error"})`));
        hooks.started();
        tell();
    }
    // An engine that ended with Faster reading on, `why` in its log's words, before that had worked on this card (engine/faster.mjs): the same start again without it, the setting
    // off from then on, which the page says once that engine is `ready`. Where it does not get so far the setting is put back. Null where there was none. Whether it was started
    // again: not where the settings cannot be written, since each such start would have it on again.
    let slowed = null;
    function slower(choice, words) {
        try { settings.set({ faster: false }); } catch { return false; }
        slowed = { why: words, ready: false };
        hooks.say("app: the engine ended with Faster reading on, which has not worked on this card yet: it is started again without it");
        begin(choice);
        return true;
    }
    function restored() {
        slowed = null;
        try { settings.set({ faster: true }); } catch (e) { hooks.say(`app: Faster reading could not be switched on again (${e.code ?? e.name})`); }
    }
    /** A start that could not begin: why, in the page's words. */
    function failed(mine, words) {
        if (mine !== attempt) return;
        if (slowed && !slowed.ready) restored();
        if (phase === "stopping") return ended(mine);
        [phase, why, holder, said, advised] = ["ended", words, "", [words], advice(words, adviceAt())];
        look();
        hooks.say("app: a start could not begin");
        tell();
    }
    /** A start that was stopped before its engine ran. */
    function ended(mine) {
        if (mine !== attempt) return;
        if (slowed && !slowed.ready) restored();
        [phase, holder] = ["idle", ""];
        settle(true);
    }
    /** After a stop: whoever waited for it hears, and a restart's next start begins. */
    function settle(asked) {
        if (asked) for (const resolve of stopped.splice(0)) resolve();
        tell();
        if (asked && next) { const choice = next; next = null; begin(choice); }
    }
    const starting = () => ["starting", "waiting"].includes(phase);
    /** What the advice after a start is reckoned from: the settings, this PC, the start's file and its load. */
    const adviceAt = () => ({ settings: settings.get(), pc, file: fileOf(ran?.mode), context: ran?.context, ram: locks ?? undefined, load });

    // Stop: a start that waits for the rig stops waiting; an engine that runs is asked to stop, and ended if it does not
    // in time (app/engine/serve.mjs); the rig is freed once it is gone.
    const stopped = [];
    function stop() {
        if (!taken()) return Promise.resolve();
        const done = new Promise(resolve => stopped.push(resolve));
        if (phase === "stopping") return done;
        phase = "stopping";
        hooks.abort();
        tell();
        if (child) child.stop(); else attempt?.abort.abort();
        return done;
    }

    /** A stop that somebody asks for: a restart that waits for the same end goes no further, the last click being the one that counts. */
    const halt = () => { next = null; return stop(); };

    return {
        view, word,
        /** The engine answers: it is ready. */
        answered() {
            if (phase !== "loading") return;
            phase = "ready";
            if (slowed) slowed.ready = true;
            tell();
            // What a running engine takes at once was perhaps changed before this one was there to take it, while its start waited for the rig.
            switchLan();
            switchSaved();
        },
        /** For a request whose connection broke before a word of its reply had come: whether its engine has ended and is started again by itself (`slower`), so that the request can go
         *  to that one. Resolves once it answers, or false: at once where the engine runs on or has ended for good, 3 s later where its end is not seen by then. */
        async comesBack(signal) {
            const mine = child, since = Date.now();
            const under = () => (phase === "ready" ? !child || (child === mine && Date.now() - since < 3000) : !!slowed && !slowed.ready && phase !== "ended" && phase !== "idle");
            while (!signal?.aborted && under()) await new Promise(resolve => setTimeout(resolve, 100));
            return !signal?.aborted && phase === "ready" && !!child && child !== mine;
        },
        /** Whether the host should look for the engine's answer. */
        looking: () => phase === "loading" || phase === "ready",
        /** Where the network's other devices reach the engine, and their key; null where the start let none in. */
        lan: () => lan,
        stop: halt,
        /** The chat `id` was deleted: what the drive keeps of it goes too. */
        forget: id => saved.forget(id, phase === "ready" ? portNow() : 0),
        /** Whether Claude Code holds the engine now: then the chat sends nothing. */
        claudeOpen: () => !!terminal,
        /** The host's end: a Claude Code that is open keeps the engine until its terminal is closed; then it stops. */
        async end() {
            [closing, next] = [true, null]; // first: neither a tune that ends meanwhile nor a restart that waits for its engine's end starts another
            await makes.stop(); // a file being made is not left half written, nor the engine making it running
            await bench.stop(); // nor a measurement's engine left running, or the rig held
            await tunes.stop(); // nor a tune's
            if (terminal) { hooks.say("app: the window is closed; the engine stays until Claude Code's terminal is closed"); await new Promise(resolve => closed.push(resolve)); }
            return stop();
        },
        onLog,
        routes: {
            "POST /api/app/check": () => { settings.absent?.(true); look(); tunes.look(); return {}; }, // this PC looked at again, each file's tune with it
            // The logs, opened on this PC: the engine's (results/cache/code.log), the last run's that did not close, or the
            // folder of the logs with the engine's selected. Only these: no path comes from the page.
            "POST /api/app/open-log": b => {
                const which = String(b.which ?? "");
                if (which === "last" && !crashed?.log) throw refuse(404, "the last run's log was not kept");
                if (!["engine", "last", "logs"].includes(which)) throw refuse(400, "a log is the engine's, the last run's, or the logs' folder");
                const target = which === "last" ? crashed.log : log;
                if (!fs.existsSync(target)) throw refuse(404, `${path.relative(repo, target)} is not there`);
                shows(target, which !== "logs");
                return {};
            },
            // The notice that Faster reading was switched off by the app, put away: it stays off.
            "POST /api/app/slowed-seen": () => { slowed = null; tell(); return {}; },
            // The notice of the last run that did not close, put away.
            "POST /api/app/crash-seen": () => { crashed = null; tell(); return {}; },
            // The notice of the GPU's resets before this start, put away: each is told once, so it does not come back.
            "POST /api/app/reset-seen": () => { if (reset?.when === "start") reset = { ...reset, list: [] }; tell(); return {}; },
            "POST /api/app/claude": async () => { await claudeCode(); return {}; },
            "POST /api/app/download": b => { modelsThere(); fetched.start(String(b.file ?? b.model ?? "")); return {}; },
            "POST /api/app/verify": b => { fetched.check(String(b.file ?? "")); return {}; },
            "POST /api/app/delete": b => {
                if (makes.uses(String(b.file ?? ""))) throw refuse(409, "a file is being made from it or into it: wait for it, or stop it");
                fetched.remove(String(b.file ?? ""));
                return {};
            },
            "POST /api/app/pause": b => { fetched.pause(String(b.file ?? b.model ?? "")); return {}; },
            "POST /api/app/cancel": b => { fetched.cancel(String(b.file ?? b.model ?? "")); return {}; },
            "POST /api/app/make": b => { modelsThere(); makes.start(String(b.file ?? ""), { again: b.again === true }); return {}; },
            "POST /api/app/make-stop": () => { makes.stop(); return {}; },
            "POST /api/app/start": b => {
                if (makes.busy()) throw refuse(409, "a model file is being made: wait for it, or stop it");
                if (bench.busy()) throw refuse(409, "this PC is being measured: wait for it, or stop it");
                if (tunes.busy()) throw refuse(409, "this card is being tuned: wait for it, or stop it");
                if (taken()) throw refuse(409, "the engine runs: stop it first, or restart it");
                if (hooks.busy()) throw refuse(409, "a reply is being written: stop it first");
                begin(choose(b));
                return {};
            },
            "POST /api/app/stop": () => { halt(); return {}; },
            // Measure this PC (bench.mjs); with `stop`, the engine that serves is stopped first, the person's click asking for it.
            "POST /api/app/bench": async b => {
                if (makes.busy()) throw refuse(409, "a model file is being made: wait for it, or stop it");
                if (tunes.busy()) throw refuse(409, "this card is being tuned: wait for it, or stop it");
                if (b.stop === true) await halt();
                bench.start(String(b.word ?? ""));
                return {};
            },
            "POST /api/app/bench-stop": async () => { await bench.stop(); return {}; },
            // Tune for this card (tune.mjs), or with `check` its saved tune judged again. An engine that runs is stopped
            // first where the person's click asks for it (`stop`), and started again after with the file, mode, folder and
            // model of one's own it ran, and the effort and context the settings say then (a start, which the settings
            // keep as their start again); a reply being written is stopped with it only where the click says so too
            // (`reply`).
            "POST /api/app/tune": async b => {
                if (makes.busy()) throw refuse(409, "a model file is being made: wait for it, or stop it");
                if (bench.busy()) throw refuse(409, "this PC is being measured: wait for it, or stop it");
                const was = !!child || leaving || starting();
                if (was && b.stop !== true) throw refuse(409, "the engine is running: stop it first");
                if (was && hooks.busy() && b.reply !== true) throw refuse(409, "a reply is being written: stop it first");
                const s = settings.get(), again = ran && { mode: ran.mode, effort: s.effort, effortFor: s.effortFor, context: s.context, folder: ran.folder, ...(ran.own && { own: ran.own.id }) };
                await tunes.start(String(b.word ?? ""), { check: b.check === true,
                    before: was ? halt : null,
                    after: was && again ? () => { if (!closing && !taken()) begin(choose(again)); } : null });
                return {};
            },
            "POST /api/app/tune-stop": async () => { await tunes.stop(); return {}; },
            "POST /api/app/tune-forget": async b => ({ said: await tunes.forget(String(b.word ?? "")) }),
            "POST /api/app/restart": b => {
                if (makes.busy()) throw refuse(409, "a model file is being made: wait for it, or stop it");
                if (bench.busy()) throw refuse(409, "this PC is being measured: wait for it, or stop it");
                if (tunes.busy()) throw refuse(409, "this card is being tuned: wait for it, or stop it");
                const choice = choose(b);
                if (taken()) { next = choice; stop(); } else begin(choice);
                return {};
            },
            "POST /api/app/pick": async b => {
                if (b.file === true) {
                    const chosen = await dialog(typeof b.from === "string" && path.isAbsolute(b.from) ? path.dirname(b.from) : "", true, PICKS[b.what] ?? PICKS.lora);
                    return { file: chosen ? realFile(chosen) : "" };
                }
                const chosen = await dialog(typeof b.from === "string" && path.isAbsolute(b.from) ? b.from : "");
                if (!chosen) return { folder: "" };
                const dir = real(chosen);
                return { folder: dir, wide: hooks.wide(dir) };
            },
            // A folder where another program keeps its models, looked through for the files Keyhole runs.
            // `others`: what it has of the models that Keyhole runs beside the files of the list, by the engine's look at each header (24 at most), for the page to offer.
            "POST /api/app/elsewhere": async b => {
                const dir = real(b.folder), { others, ...seen } = await programs.name(dir), mine = settings.get().own.map(p => fold(p.model)), more = [];
                tell();
                for (const file of others.filter(f => !mine.includes(fold(f))).slice(0, 24)) {
                    const { family, name } = await ask(ownFiles({ model: file }, false)).catch(() => ({}));
                    if (FAMILIES[family]) more.push({ file, name: name ?? nameOf(file), family });
                }
                return { folder: dir, ...seen, others: more };
            },
            "POST /api/app/folder": b => { const dir = real(b.folder); return { folder: dir, wide: hooks.wide(dir) }; },
            "POST /api/app/settings": async b => {
                const now = settings.set(b.set ?? {});
                hooks.settings?.(now);
                if ("effort" in (b.set ?? {})) thinkNow();
                if (["switches", "models"].some(k => k in (b.set ?? {}))) tunes.look(); // a switch over the shapes, or another folder of files
                if ("lan" in (b.set ?? {}) || "lanKey" in (b.set ?? {})) { await switchLan(); await lookNear().catch(() => {}); } // at once, where the engine runs
                if ("saved" in (b.set ?? {}) || "savedGb" in (b.set ?? {})) switchSaved(); // at once too, or at the end of the reply being written
                tell();
                return { settings: settings.get() };
            },
            // Files of one's own. One is added by its path, or by the file dialog where the call names none: the engine reads its header, and where it is of a
            // model that Keyhole runs it is kept, under its file's name; one that lacks something (an n-gram table) is kept too, and the page says what. A file
            // that is there already is that one. A save changes one's name or the files beside it; a delete takes it off the list, and its file stays.
            "POST /api/app/own-add": async b => {
                const chosen = typeof b.file === "string" && b.file ? b.file : await dialog(typeof b.from === "string" && path.isAbsolute(b.from) ? b.from : "", true, PICKS.model);
                if (!chosen) return { word: "" };
                let files;
                try { files = ownFiles({ model: chosen }); } catch (e) { throw refuse(400, e.message); }
                const there = () => settings.get().own.find(p => fold(p.model) === fold(files.model));
                if (there()) return { word: ownWord(there()) };
                const said = await ask(files);
                if (there()) return { word: ownWord(there()) }; // added from another page while the engine looked
                if (!FAMILIES[said.family]) throw refuse(409, said.errors[0] ?? "it is not a file of a model that Keyhole runs");
                const now = settings.get().own, plain = nameOf(files.model).replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[^A-Za-z0-9]+/, "").slice(0, 60) || "model", stem = plain.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 28) || "model";
                // An id by which this PC's loads or measurements are kept is an earlier file's, taken off the list since: this one would have its figures.
                const earlier = id => Object.keys(loads).some(key => key.startsWith(`${ownWord({ id })} `)) || history(measurements).all().some(e => e.word === ownWord({ id }));
                const free = (first, key, join) => { for (let n = 1; ; n++) { const one = n === 1 ? first : join(n); if (!now.some(p => p[key].toLowerCase() === one.toLowerCase()) && !(key === "id" && earlier(one))) return one; } };
                const p = { id: free(stem, "id", n => `${stem}-${n}`), name: free(plain, "name", n => `${plain}-${n}`), ...files, family: said.family };
                hooks.settings?.(settings.set({ own: [...now, p] }));
                added.keep(p, said);
                tunes.look();
                tell();
                return { word: ownWord(p) };
            },
            "POST /api/app/own-save": b => {
                const p = b.own, now = settings.get().own, old = ownOf(String(p?.id ?? "")), same = JSON.stringify(ownFiles(old, false)) === JSON.stringify(ownFiles(p));
                const set = settings.set({ own: now.map(q => (q.id === old.id ? { ...p, family: p.model === old.model ? old.family : "" } : q)) });
                hooks.settings?.(set);
                if (!same) { added.look(); tunes.look(); }
                tell();
                return { settings: set };
            },
            "POST /api/app/own-delete": b => {
                const id = ownOf(String(b.id ?? "")).id, s = settings.get();
                if (ran?.own?.id === id && taken()) throw refuse(409, "it is the model that runs now: stop it first");
                const set = settings.set({ own: s.own.filter(p => p.id !== id), ...(s.ownId === id && { ownId: "", ...(s.mode === OWN && { mode: PLAIN.mode.default }) }) });
                hooks.settings?.(set);
                tunes.look();
                tell();
                return { settings: set };
            },
            // The notice of a newer release, dismissed for that version (host/updates.mjs).
            "POST /api/app/update-dismiss": b => { if (!updates) throw refuse(404, "there is no check for updates here"); updates.dismiss(String(b.version ?? "")); return {}; },
            // The update in one click (host/update-install.mjs): downloaded, checked and unpacked beside this folder; then,
            // at the person's word, the new version started and this app quit.
            "POST /api/app/update": () => { if (!updates) throw refuse(404, "there is no check for updates here"); updates.install(); return {}; },
            "POST /api/app/update-restart": () => { if (!updates) throw refuse(404, "there is no check for updates here"); updates.restart(); return {}; },
        },
    };
}
