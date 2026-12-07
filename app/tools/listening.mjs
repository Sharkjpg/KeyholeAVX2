// What listens on a port of this PC that did not when the app started: a web server a command left running with `&`,
// a browser's debugging port. The tool Bash adds to a command's result what began or stopped listening since the
// conversation was last told, so that the model does not start a second server on a port that one it started before
// still holds (the second fails, and a check of the port finds the first one answering), nor take a server that has
// ended for one that runs. On Windows, where the commands run: `netstat -ano` at each command (about 70 ms), and for a
// program not seen before its name and command line from PowerShell (about 0.9 s). Elsewhere nothing is added.
import { execFile } from "node:child_process";
import { WINDOWS } from "../common.mjs";

const SHOWN = 8, LONG = 200; // programs named in one result, and the characters of a command line

/** The TCP ports listened on in `netstat -ano`'s text, by "port pid". A listening line's remote address is 0.0.0.0:0
 *  or [::]:0, which holds in every language Windows speaks; the state's word does not. */
export function listeners(text) {
    const found = new Map();
    for (const line of String(text).split(/\r?\n/)) {
        const m = /^\s*TCP\s+\S+:(\d+)\s+(?:0\.0\.0\.0:0|\[::\]:0)\s+.+?\s+(\d+)\s*$/.exec(line);
        if (m) found.set(`${m[1]} ${m[2]}`, { port: +m[1], pid: +m[2] });
    }
    return found;
}

/** The line a command's result gets, from what `began` and `ended` (lists of { port, pid, name, cmd }), or "". */
export function told(began, ended) {
    const one = l => `port ${l.port} now by ${l.name || "a program"} (pid ${l.pid})${l.cmd ? `: ${l.cmd.length > LONG ? l.cmd.slice(0, LONG) + "…" : l.cmd}` : ""}`;
    const parts = [...began.slice(0, SHOWN).map(one), ...(began.length > SHOWN ? [`${began.length - SHOWN} more`] : []), ...ended.map(l => `port ${l.port} no longer (pid ${l.pid})`)];
    return parts.length ? `[listening since the app started, as it changed: ${parts.join("; ")}]` : "";
}

/** A watch of the ports, its start taken now: what listens then is no command's. `own` is the app's own ports (the
 *  engine's, the host's, the preview's), a list the host adds to. Gives, for a conversation's id, the line of what
 *  changed since that conversation was last told (`told`), or "" (also where netstat cannot be run). Null off Windows. */
export function listening(own) {
    if (!WINDOWS) return null;
    const run = (exe, args) => new Promise(resolve => execFile(exe, args, { windowsHide: true, timeout: 10000, maxBuffer: 8 << 20 }, (e, out) => resolve(e ? null : out)));
    const now = async () => { const out = await run("netstat", ["-ano"]); return out === null ? null : listeners(out); };
    const start = now(), names = new Map(), last = new Map(); // a program's name and command line by pid; each conversation's last told
    async function name(pids) {
        const unknown = [...new Set(pids)].filter(pid => !names.has(pid));
        if (!unknown.length) return;
        const script = `Get-CimInstance Win32_Process -Filter "${unknown.map(pid => `ProcessId=${pid}`).join(" OR ")}" | ForEach-Object { "$($_.ProcessId)\`t$($_.Name)\`t$($_.CommandLine)" }`;
        for (const line of (await run("powershell", ["-NoProfile", "-NonInteractive", "-Command", script]) ?? "").split(/\r?\n/)) {
            const [pid, exe, ...cmd] = line.split("\t");
            if (/^\d+$/.test(pid)) names.set(+pid, { name: exe, cmd: cmd.join("\t").trim() });
        }
        for (const pid of unknown) if (!names.has(pid)) names.set(pid, { name: "", cmd: "" }); // ended already, or not this user's to read
    }
    return async chat => {
        const [before, here] = await Promise.all([start, now()]);
        if (!before || !here) return "";
        const fresh = new Map([...here].filter(([key, l]) => !before.has(key) && !own.includes(l.port)));
        const was = last.get(chat) ?? new Map();
        const began = [...fresh].filter(([key]) => !was.has(key)).map(([, l]) => l), ended = [...was].filter(([key]) => !fresh.has(key)).map(([, l]) => l);
        last.set(chat, fresh);
        for (const l of ended) if (![...here.values()].some(h => h.pid === l.pid)) names.delete(l.pid); // a pid Windows may give another program
        await name(began.map(l => l.pid));
        return told(began.map(l => ({ ...l, ...names.get(l.pid) })), ended);
    };
}
