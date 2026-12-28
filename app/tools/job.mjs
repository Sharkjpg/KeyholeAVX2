// The host's job, which the commands of the tool Bash run in: what a command leaves running in the background, a web
// server or a browser and its helpers, ends with the host, where it ran on after the app had closed; and by it a server that
// a command started is known from one that the person did (`servers`, for host/left.mjs). On Windows it is one of the
// system's (engine/src/cli/job.rs), and a command killed at its time limit or by a stop takes all it started with it. Off
// Windows it is the commands' process groups, since tools/run.mjs starts each command in one of its own. The engine is not in
// it: its stop is app/engine/serve.mjs's.
import { execFile, spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { WINDOWS, engineExe } from "../common.mjs";

/** The job the host's commands run in, held by the engine's program (`job keep`) for as long as the host runs:
 *  its standard input closes with the host, or with `end` when the host quits, and Windows then ends every process
 *  in the job. `servers(open)`: of the programs `open` that listen, each { port, pid } (tools/listening.mjs), those that a
 *  command left there are ended; gives their ports. Null where the engine's program is not built. Off Windows `groups`. */
export function toolJob(exe = engineExe()) {
    if (!WINDOWS) return groups();
    if (!fs.existsSync(exe)) return null;
    const name = `Local\\keyhole-tools-${process.pid}-${Date.now()}`;
    // In the engine's own folder: a process's folder cannot be deleted or renamed while it runs there.
    const keeper = spawn(exe, ["job", "keep", name], { cwd: path.dirname(exe), stdio: ["pipe", "ignore", "ignore"], windowsHide: true });
    keeper.on("error", () => {}); // without its keeper, a command still runs in a job of its own (`job run`)
    keeper.stdin.on("error", () => {});
    keeper.unref();
    keeper.stdin.unref?.(); // the host's own end closes it; nothing here keeps the host running
    return { exe, name, end: () => keeper.stdin.end(), servers: open => new Promise(resolve => {
        if (!open.length) return resolve([]);
        execFile(exe, ["job", "end", name, ...new Set(open.map(l => String(l.pid)))], { cwd: path.dirname(exe), windowsHide: true, timeout: 10000 }, (e, said) => {
            const ended = new Set(String(said ?? "").split(/\s+/).filter(Boolean).map(Number));
            resolve([...new Set(open.filter(l => ended.has(l.pid)).map(l => l.port))]);
        });
    }) };
}

/** The same on Linux, by the commands' process groups: `leaves`, told of each command that has ended by its process id, keeps
 *  those in which something still runs. `servers` finds by itself which of their processes listen, and on which ports, and ends
 *  each with what it started; `end` ends them all. (A group's number is given to no new process while the group is there: a
 *  process of that number is another program's, and the group is gone.) */
function groups() {
    const left = new Set(), text = file => { try { return fs.readFileSync(file, "utf8"); } catch { return ""; } };
    const there = pid => { try { process.kill(-pid, 0); return !fs.existsSync(`/proc/${pid}`); } catch { return false; } };
    const kill = pid => { try { process.kill(pid, "SIGKILL"); } catch {} };
    /** The processes of these groups, each { pid, parent, group }: PID (NAME) STATE PPID PGRP ... in its stat. */
    const members = these => fs.readdirSync("/proc").filter(name => /^\d+$/.test(name)).map(name => {
        const [, parent, group] = text(`/proc/${name}/stat`).split(") ").at(-1).split(" ").map(Number);
        return { pid: +name, parent, group };
    }).filter(p => these.includes(p.group));
    /** The ports that listen, by the name their socket has among a process's open files. */
    const listening = () => new Map(["tcp", "tcp6"].flatMap(name => text(`/proc/net/${name}`).split("\n").slice(1)).map(line => line.trim().split(/\s+/))
        .filter(f => f[3] === "0A").map(f => [`socket:[${f[9]}]`, parseInt(f[1].split(":").at(-1), 16)]));
    const files = pid => { try { return fs.readdirSync(`/proc/${pid}/fd`).map(fd => { try { return fs.readlinkSync(`/proc/${pid}/fd/${fd}`); } catch { return ""; } }); } catch { return []; } };
    return {
        leaves(pid) { if (there(pid)) left.add(pid); },
        async servers() {
            const here = members([...left].filter(there)), open = listening(), ended = new Set(), ports = new Set();
            for (const { pid } of here) {
                const its = files(pid).map(name => open.get(name)).filter(Boolean);
                its.forEach(port => ports.add(port));
                for (const tree = its.length ? [pid] : []; tree.length;) {
                    const one = tree.pop();
                    if (!ended.has(one)) tree.push(...here.filter(p => p.parent === one).map(p => p.pid));
                    ended.add(one);
                }
            }
            ended.forEach(kill);
            return [...ports].sort((a, b) => a - b);
        },
        end() { [...left].filter(there).forEach(pid => kill(-pid)); },
    };
}
