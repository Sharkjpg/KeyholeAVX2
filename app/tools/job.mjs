// The host's job on Windows, which the commands of the tool Bash run in (`run`, engine/src/cli/job.rs): what a
// command leaves running in the background, a web server or a browser and its helpers, ends with the host, where it
// ran on after the app had closed; and a command killed at its time limit or by a stop takes all it started with it.
// The engine is not in it: its stop is app/engine/serve.mjs's.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { WINDOWS, engineExe } from "../common.mjs";

/** The job the host's commands run in, held by the engine's program (`job keep`) for as long as the host runs:
 *  its standard input closes with the host, or with `end` when the host quits, and Windows then ends every process
 *  in the job. Null where it cannot be: not Windows, or no engine's program built. */
export function toolJob(exe = engineExe()) {
    if (!WINDOWS || !fs.existsSync(exe)) return null;
    const name = `Local\\keyhole-tools-${process.pid}-${Date.now()}`;
    // In the engine's own folder: a process's folder cannot be deleted or renamed while it runs there.
    const keeper = spawn(exe, ["job", "keep", name], { cwd: path.dirname(exe), stdio: ["pipe", "ignore", "ignore"], windowsHide: true });
    keeper.on("error", () => {}); // without its keeper, a command still runs in a job of its own (`job run`)
    keeper.stdin.on("error", () => {});
    keeper.unref();
    keeper.stdin.unref?.(); // the host's own end closes it; nothing here keeps the host running
    return { exe, name, end: () => keeper.stdin.end() };
}
