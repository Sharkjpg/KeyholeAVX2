// This PC as Windows tells it, for the app's panels (the side bar and the Engine screen): its parts (the GPU the engine
// runs on with its memory, the CPU, RAM), read once when the app opens, and what the engine's process holds of RAM and
// VRAM now, read every few seconds while it runs (app.mjs). Counts only. A figure that cannot be had is null (another
// system, counters under other names on a Windows in another language, a process that has just ended): the panels then
// say what the engine's own log says.
import { spawn } from "node:child_process";
import os from "node:os";

const WINDOWS = process.platform === "win32";
/** The display adapters' class in the registry: each adapter's name and its memory, as the driver gives them. */
const ADAPTERS = "HKLM\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";

/** A short program's standard output, "" if it could not run; ended after 10 s. */
function output(program, args) {
    return new Promise(resolve => {
        const child = spawn(program, args, { windowsHide: true, stdio: ["ignore", "pipe", "ignore"] });
        let out = "";
        child.stdout.setEncoding("utf8").on("data", chunk => (out += chunk));
        child.on("error", () => resolve(""));
        child.on("close", () => resolve(out));
        setTimeout(() => child.kill(), 10000).unref();
    });
}

/** The fields of a line of CSV in quotes, as tasklist and typeperf write them. */
const fields = line => line.match(/"([^"]*)"/g)?.map(f => f.slice(1, -1)) ?? [];

/** This PC's parts: the CPU (its name and threads), RAM's bytes, and the GPU with the most memory, the one the engine
 *  takes (its name and bytes; null where the registry does not say). */
export async function parts() {
    const cpus = os.cpus(), cpu = { name: (cpus[0]?.model ?? "").replace(/\s+/g, " ").trim(), threads: cpus.length };
    let gpu = null;
    if (WINDOWS) {
        // Each adapter's key, then its values: the name and the memory are read in two queries and matched by key.
        const [names, sizes] = await Promise.all(["DriverDesc", "HardwareInformation.qwMemorySize"].map(value => output("reg", ["query", ADAPTERS, "/s", "/v", value])));
        const byKey = (text, rule) => {
            const out = {};
            let key = "";
            for (const line of text.split(/\r?\n/)) {
                if (/^HKEY_/.test(line)) key = line.trim();
                else if (key && rule.test(line)) out[key] = rule.exec(line)[1];
            }
            return out;
        };
        const name = byKey(names, /^\s+DriverDesc\s+REG_SZ\s+(.+?)\s*$/), size = byKey(sizes, /^\s+HardwareInformation\.qwMemorySize\s+REG_QWORD\s+(0x[0-9a-fA-F]+)/);
        gpu = Object.entries(size).map(([key, hex]) => ({ name: name[key] ?? "", bytes: Number(BigInt(hex)) })).sort((a, b) => b.bytes - a.bytes)[0] ?? null;
    }
    return { cpu, gpu, ram: os.totalmem() };
}

/** What the engine's process `pid` holds now, in bytes: `ram`, its working set (tasklist: the experts it locked and all
 *  else it holds in RAM); `vram`, its dedicated VRAM, and `card`, the GPU's in all programs (the counters Task Manager
 *  shows, through typeperf, which takes about a second); `used` and `total`, this PC's RAM in use and in all. */
export async function usage(pid) {
    const [listed, counted] = !WINDOWS || !pid ? ["", ""] : await Promise.all([
        output("tasklist", ["/FI", `PID eq ${pid}`, "/FO", "CSV", "/NH"]),
        output("typeperf", [`\\GPU Process Memory(pid_${pid}_*)\\Dedicated Usage`, "\\GPU Adapter Memory(*)\\Dedicated Usage", "-sc", "1"])]);
    const row = fields(listed.trim().split(/\r?\n/)[0] ?? ""), ram = row[1] === String(pid) && /\d/.test(row[4] ?? "") ? +row[4].replace(/\D/g, "") * 1024 : null;
    // typeperf: the counters' names on one line, their values on the next (the first of each: the format, the time).
    const [names, values] = counted.split(/\r?\n/).filter(line => line.startsWith('"')).slice(0, 2).map(fields);
    let vram = null, card = null;
    (names ?? []).forEach((name, i) => {
        const v = parseFloat(values?.[i]);
        if (!Number.isFinite(v)) return;
        if (name.includes("\\GPU Process Memory(pid_")) vram = (vram ?? 0) + v; // its part on each adapter it uses
        else if (name.includes("\\GPU Adapter Memory(")) card = Math.max(card ?? 0, v); // the busiest adapter: the engine's
    });
    return { ram, vram, card, used: os.totalmem() - os.freemem(), total: os.totalmem() };
}
