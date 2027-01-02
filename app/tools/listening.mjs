// What listens on a port of this PC that did not when the app started: a web server a command left running with `&`,
// a browser's debugging port. The tool Bash adds to a command's result what began or stopped listening since the
// conversation was last told, so that the model does not start a second server on a port that one it started before
// still holds (the second fails, and a check of the port finds the first one answering), nor take a server that has
// ended for one that runs. What listened before the conversation went on is not told: it is another one's, or the person's own (`begin`). The preview pane lists the same servers, those this PC's own address reaches, so that a page
// that runs only through its server (a build tool's, such as Vite's) can be shown from there. On Windows, where the
// commands run: `netstat -ano` at each look (about 70 ms), and for a program not seen before its name and command line
// from PowerShell (about 0.9 s). Elsewhere nothing is added and nothing listed.
import { execFile } from "node:child_process";
import { WINDOWS, fold, slash } from "../common.mjs";

const SHOWN = 8, LONG = 200; // programs named in one result, and the characters of a command line

/** The TCP ports listened on in `netstat -ano`'s text, by "port pid", each with whether the PC's own address reaches it
 *  (`local`: it listens on every address, or on 127.x or ::1). A listening line's remote address is 0.0.0.0:0 or [::]:0,
 *  which holds in every language Windows speaks; the state's word does not. */
export function listeners(text) {
    const found = new Map();
    for (const line of String(text).split(/\r?\n/)) {
        const m = /^\s*TCP\s+(\S+):(\d+)\s+(?:0\.0\.0\.0:0|\[::\]:0)\s+.+?\s+(\d+)\s*$/.exec(line);
        if (!m) continue;
        const key = `${m[2]} ${m[3]}`, local = /^(0\.0\.0\.0|127\.\d+\.\d+\.\d+|\[::\]|\[::1\])$/.test(m[1]);
        found.set(key, { port: +m[2], pid: +m[3], local: local || !!found.get(key)?.local });
    }
    return found;
}

/** The line a command's result gets, from what `began` and `ended` (lists of { port, pid, name, cmd }), or "". */
export function told(began, ended) {
    const one = l => `port ${l.port} now by ${l.name || "a program"} (pid ${l.pid})${l.cmd ? `: ${l.cmd.length > LONG ? l.cmd.slice(0, LONG) + "…" : l.cmd}` : ""}`;
    const parts = [...began.slice(0, SHOWN).map(one), ...(began.length > SHOWN ? [`${began.length - SHOWN} more`] : []), ...ended.map(l => `port ${l.port} no longer (pid ${l.pid})`)];
    return parts.length ? `[listening on this PC, as it changed: ${parts.join("; ")}]` : "";
}

/** A watch of the ports, its start taken now: what listens then is no command's. `own` is the app's own ports (the
 *  engine's, the host's, the preview's), a list the host adds to. Null off Windows. Gives
 *  - `begin(chat)`: the conversation of this id goes on now, for the first time since the app started: it is told only of what
 *    changes from now on;
 *  - `open()`: what listens now and did not at the start, each { port, pid }; [] where netstat cannot be run;
 *  - `told(chat)`: for a conversation's id, the line of what changed since that conversation was last told (`told`
 *    above), or "" (also where netstat cannot be run);
 *  - `servers()`: what listens now that did not at the start, where this PC's own address reaches it, each as
 *    { port, pid, name, cmd, url } by its port, url at localhost; [] where netstat cannot be run. */
export function listening(own) {
    if (!WINDOWS) return null;
    const run = (exe, args) => new Promise(resolve => execFile(exe, args, { windowsHide: true, timeout: 10000, maxBuffer: 8 << 20 }, (e, out) => resolve(e ? null : out)));
    const now = async () => { const out = await run("netstat", ["-ano"]); return out === null ? null : listeners(out); };
    const start = now(), names = new Map(), last = new Map(); // a program's name and command line by pid; each conversation's last told
    async function name(pids) {
        const unknown = [...new Set(pids)].filter(pid => !names.has(pid));
        if (!unknown.length) return;
        // In UTF-8: PowerShell writes to a pipe in its console's code page, and the command line of a server in a folder with an é in its path did not
        // name that folder any more, so the server was not known as the folder's own.
        const script = `[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-CimInstance Win32_Process -Filter "${unknown.map(pid => `ProcessId=${pid}`).join(" OR ")}" | ForEach-Object { "$($_.ProcessId)\`t$($_.Name)\`t$($_.CommandLine)" }`;
        for (const line of (await run("powershell", ["-NoProfile", "-NonInteractive", "-Command", script]) ?? "").split(/\r?\n/)) {
            const [pid, exe, ...cmd] = line.split("\t");
            if (/^\d+$/.test(pid)) names.set(+pid, { name: exe, cmd: cmd.join("\t").trim() });
        }
        for (const pid of unknown) if (!names.has(pid)) names.set(pid, { name: "", cmd: "" }); // ended already, or not this user's to read
    }
    /** What listens now that did not at the start and is not the app's own, by "port pid"; null where netstat failed. */
    async function fresh() {
        const [before, here] = await Promise.all([start, now()]);
        if (!before || !here) return null;
        for (const pid of names.keys()) if (![...here.values()].some(l => l.pid === pid)) names.delete(pid); // a pid Windows may give another program
        return new Map([...here].filter(([key, l]) => !before.has(key) && !own.includes(l.port)));
    }
    return {
        begin(chat) { if (!last.has(chat)) last.set(chat, fresh().then(found => found ?? new Map())); },
        open: async () => [...((await fresh()) ?? new Map()).values()].map(({ port, pid }) => ({ port, pid })).sort((a, b) => a.port - b.port),
        async told(chat) {
            const found = await fresh();
            if (!found) return "";
            const was = (await last.get(chat)) ?? new Map();
            const began = [...found].filter(([key]) => !was.has(key)).map(([, l]) => l), ended = [...was].filter(([key]) => !found.has(key)).map(([, l]) => l);
            last.set(chat, found);
            await name(began.map(l => l.pid));
            // The model gets a command line only where it names the working folder (a server of the project's, such
            // as node_modules/vite/bin/vite.js there): a program of the person's own that starts listening meanwhile
            // (a notebook or a database started with a password or a token on its command line) is named alone.
            const here = fold(slash(process.cwd())) + "/", shown = cmd => (fold(slash(cmd)).includes(here) ? cmd : "");
            return told(began.map(l => ({ ...l, ...names.get(l.pid), cmd: shown(names.get(l.pid)?.cmd ?? "") })), ended);
        },
        async servers() {
            const found = [...((await fresh()) ?? new Map()).values()].filter(l => l.local);
            await name(found.map(l => l.pid));
            const byPort = new Map(found.map(l => [l.port, l])); // one program on both of the PC's own addresses is one server
            return [...byPort.values()].sort((a, b) => a.port - b.port)
                .map(l => ({ port: l.port, pid: l.pid, name: names.get(l.pid)?.name ?? "", cmd: names.get(l.pid)?.cmd ?? "", url: `http://localhost:${l.port}/` }));
        },
    };
}
