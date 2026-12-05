// The Keyhole app on the real engine, without a window: the host in app mode, driven through its own API as its page
// drives it. It starts the engine in one mode, has the model answer one short message, stops it, starts it in a second
// mode by a restart, and stops it again; after each stop it checks that the engine's process is gone, and it prints
// what the engine's log said at each step (counts and seconds).
//
//   node app/tests/e2e-app.mjs [--modes qwen,qwen-exact] [--models DIR] [--context N] [--seconds N] [--claude]
//
// --claude: after the first reply, Claude Code is opened on the engine through the app's call and given one prompt.
//
// It loads the model: run it as one job of rig.sh from the root of a checkout with the engine built. Inside that job
// the rig is already held, so the scripts are told so (KEYHOLE_RIG_HELD=1). --models: the folder that holds the
// model folders (KEYHOLE_MODELS), for a checkout that has none of its own. The settings and the conversations go to a
// scratch folder under the system's temporary one; the working folder is an empty one there.
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { KEYHOLE } from "../common.mjs";
import { start } from "../host/start.mjs";
import { gitBash } from "../tools/run.mjs";
import { store } from "../settings.mjs";
import { apply, call, empty, listen } from "../web/state.js";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const args = process.argv.slice(2), option = (name, otherwise) => (args.includes(name) ? args[args.indexOf(name) + 1] : otherwise);
const repo = KEYHOLE;
const [first, second] = option("--modes", "qwen,qwen-exact").split(","), context = +option("--context", 32768), deadline = Date.now() + 1000 * +option("--seconds", 160);
const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-e2e-app-")), work = path.join(home, "work");
fs.mkdirSync(work);
process.env.KEYHOLE_RIG_HELD = "1";
if (option("--models", "")) process.env.KEYHOLE_MODELS = option("--models");
const log = path.join(repo, "results", "cache", "code.log");
const alive = pid => !!pid && spawnSync("tasklist", ["/FI", `PID eq ${pid}`, "/NH"], { encoding: "utf8" }).stdout.includes(String(pid));
const lines = () => (fs.existsSync(log) ? fs.readFileSync(log, "utf8").split(/\r?\n/).filter(line => /^loaded in|^  VRAM:|^  RAM:|^serving|^msg_\d+: \d+ prompt|^the engine was stopped|^error|^Error|panicked|^wgpu error|Not enough memory/.test(line)) : []);

process.chdir(work);
// With --claude, Claude Code is opened through the app's own call, with no window: its terminal is Git's bash running
// code.sh as the app's terminal would, given `-p` (one prompt, then it ends), and what it prints is kept.
let claudeSaid = "";
const opens = ({ script, effort, folder, env }) => {
    const child = spawn(gitBash(), [script, "--effort", effort, "-p", "Say the word ready, and nothing else."], { cwd: folder, env, stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
    child.stdout.setEncoding("utf8").on("data", chunk => (claudeSaid += chunk));
    child.stderr.setEncoding("utf8").on("data", chunk => (claudeSaid += chunk));
    return child;
};
const host = await start({ engine: "http://127.0.0.1:" + (process.env.KEYHOLE_PORT || 8080), ctx: 0, effort: "medium", log, bash: gitBash(), chats: path.join(home, "chats"), quiet: true,
    app: { repo, bash: gitBash(), settings: store(path.join(home, "settings", "settings.json")), opens } });
const state = empty();
listen(host.url, host.token, e => apply(state, e)).catch(() => {});
const post = (route, body) => call(host.url, host.token, route, body);
const until = async (test, what) => {
    while (!test(state)) {
        if (state.app?.phase === "ended") throw new Error(`the engine ended by itself while waiting for ${what}; the app says: ${state.app.why}`);
        if (Date.now() > deadline) throw new Error(`out of time waiting for ${what}: ${state.app?.phase}, ${state.status?.state}; ${state.app?.why ?? ""}`);
        await sleep(100);
    }
};
const t0 = Date.now(), at = () => `${((Date.now() - t0) / 1000).toFixed(1)} s`;
let failed = 0;
const check = (ok, words) => { failed += !ok; console.log(`${ok ? "ok  " : "FAIL"} ${words}`); };
try {
    await until(s => s.app?.modes, "the modes");
    for (const [step, mode] of [["start", first], ["restart", second]]) {
        const asked = Date.now(), before = state.app.engine;
        const answer = await post(step === "start" ? "/api/app/start" : "/api/app/restart", { mode, context, effort: "medium", folder: work });
        if (answer.status !== 200) throw new Error(`${step}: ${answer.error}`);
        await until(s => s.app.phase === "ready" && s.status.ready && s.app.ran?.mode === mode, `${mode} to answer`);
        console.log(`\n${at()}: ${mode} answers, ${((Date.now() - asked) / 1000).toFixed(1)} s after the ${step}; the engine's process ${state.app.engine}`);
        for (const line of lines()) console.log("  log: " + line);
        if (step === "restart") check(!alive(before), `the first engine's process ${before} is gone (it was listed ${(state.app.teardown / 1000).toFixed(1)} s after its script had ended)`);
        if (step === "start") {
            const sent = Date.now();
            await post("/api/send", { text: "Say the word ready, and nothing else." });
            await until(s => !s.busy && s.chat.items.some(item => item.t === "text" || item.kind === "error"), "the reply");
            console.log(`  the reply, ${((Date.now() - sent) / 1000).toFixed(1)} s: ${JSON.stringify(state.chat.items.filter(item => item.t === "text").map(item => item.text).join(" ").slice(0, 80))}`);
            check(state.chat.items.some(item => item.t === "text"), "the chat works on the app's engine");
            if (args.includes("--claude")) {
                const opened = Date.now(), before = lines().filter(line => /^msg_/.test(line)).length;
                const answer = await post("/api/app/claude");
                if (answer.status !== 200) throw new Error("Claude Code: " + answer.error);
                await until(s => s.app.claude.open, "Claude Code to be open");
                check((await post("/api/send", { text: "and you?" })).status === 409, "the chat sends nothing while Claude Code is open");
                await until(s => !s.app.claude.open, "Claude Code to end");
                const requests = lines().filter(line => /^msg_/.test(line)).length - before;
                console.log(`  Claude Code, ${((Date.now() - opened) / 1000).toFixed(1)} s, ${requests} requests in the engine's log: ${JSON.stringify(claudeSaid.trim().slice(0, 120))}`);
                check(requests > 0 && /ready/i.test(claudeSaid), "Claude Code answered on the app's engine");
            }
        }
    }
    const last = state.app.engine, asked = Date.now();
    await post("/api/app/stop");
    await until(s => s.app.phase === "idle", "the stop");
    console.log(`\n${at()}: stopped in ${((Date.now() - asked) / 1000).toFixed(1)} s, its process gone (listed ${(state.app.teardown / 1000).toFixed(1)} s after its script had ended)`);
    for (const line of lines().slice(-2)) console.log("  log: " + line);
    check(!alive(last), `the engine's process ${last} is gone when the app says it stopped`);
} catch (e) {
    failed++;
    console.log(`FAIL at ${at()}: ${e.message}`);
    for (const line of lines()) console.log("  log: " + line);
}
host.quit();
await host.ended;
console.log(`\n${failed ? failed + " FAILED" : "all ok"} in ${at()}`);
process.chdir(os.tmpdir());
fs.rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
process.exit(failed ? 1 : 0);
