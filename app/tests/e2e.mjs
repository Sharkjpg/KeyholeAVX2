// The chat window end to end on the real engine, without a browser: a scripted client of the host's own API.
// It starts the engine and the host as code.sh's chat branch does (KEYHOLE_CLIENT=chat), in a scratch folder
// under the system's temporary one, gives the model small tasks there, and answers its questions by rule.
//
//   node app/tests/e2e.mjs [--tasks read,write,edit,run,refused] [--scratch DIR] [--host-ctx N] [--effort E] [--seconds N] -- MODEL.gguf WARM.bin [flags of engine serve]
//
// It loads the model: run it as one job of rig.sh, from the repository's root, with the engine built.
// --tasks: which tasks, in order (also: make and anew, a file written and then written again from the start;
// compact, with a small --host-ctx; short, one task for a model that
// only reads). --scratch: a folder to go on in (a second job after a first). --seconds: when to give up.
//
// The model never runs what it likes here. A command is allowed once, and only if it is one of: `echo` with
// plain words, `ls` of a place inside the folder, `cat` of a file inside it, `node --version`. Everything
// else is denied; writing is allowed in the scratch folder for the session; "allow everything" is never said.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";
import { KEYHOLE } from "../common.mjs";
import { gitBash } from "../tools/run.mjs";
import { apply, call, empty, listen } from "../web/state.js";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const args = process.argv.slice(2), cut = args.indexOf("--"), own = args.slice(0, Math.max(cut, 0)), served = args.slice(cut + 1);
const option = (name, otherwise) => (own.includes(name) ? own[own.indexOf(name) + 1] : otherwise);
if (cut < 0 || served.length < 2) {
    console.error("usage: node app/tests/e2e.mjs [--tasks read,write,edit,run,refused] [--scratch DIR] [--host-ctx N] [--effort E] [--seconds N] -- MODEL.gguf WARM.bin [flags of engine serve]");
    process.exit(2);
}
const harmless = command => /^echo( [\w .,:'"=+-]*)?$/.test(command) || command === "node --version"
    || (!command.includes("..") && (/^ls( -[A-Za-z]+)*( \w[\w./-]*)?$/.test(command) || /^cat \w[\w./-]*$/.test(command)));

const repo = KEYHOLE;
const home = option("--scratch", "") || fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-e2e-")), folder = path.join(home, "work");
const fresh = !fs.existsSync(folder);
fs.mkdirSync(folder, { recursive: true });
const facts = (name, word, at) => fs.writeFileSync(path.join(folder, name), Array.from({ length: 34 }, (x, i) => `Line ${i + 1} of ${name}: ${i + 1 === at ? `the code word is ${word}` : `stock item ${(i * 37 + name.length) % 900 + 100} is in aisle ${i % 12 + 1}, shelf ${"ABCDEF"[i % 6]}`}.`).join("\n") + "\n");
if (fresh) {
    fs.writeFileSync(path.join(folder, "note.txt"), "The colour of the day is teal.\n");
    facts("facts-a.txt", "heron", 7);
    facts("facts-b.txt", "walnut", 9);
}
if (!fs.existsSync(path.join(folder, "square.png"))) {
    // A picture for the model to look at: 96 by 96 pixels of one green, as a PNG (rows of RGB, deflated; each chunk with its check sum).
    const chunk = (type, data) => { const body = Buffer.concat([Buffer.from(type), data]), length = Buffer.alloc(4), sum = Buffer.alloc(4); length.writeUInt32BE(data.length); sum.writeUInt32BE(zlib.crc32(body)); return Buffer.concat([length, body, sum]); };
    const head = Buffer.alloc(13), row = Buffer.concat([Buffer.from([0]), Buffer.alloc(96 * 3, Buffer.from([0x1e, 0x9e, 0x3a]))]);
    head.writeUInt32BE(96, 0); head.writeUInt32BE(96, 4); head.set([8, 2, 0, 0, 0], 8);
    fs.writeFileSync(path.join(folder, "square.png"), Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", head), chunk("IDAT", zlib.deflateSync(Buffer.concat(Array(96).fill(row)))), chunk("IEND", Buffer.alloc(0))]));
}
const text = name => { try { return fs.readFileSync(path.join(folder, name), "utf8"); } catch { return ""; } };

// A task: what is said, and what must then be true of the turn's items (`t`) and of the folder.
const called = (t, name, state = "done") => t.filter(item => item.name === name && item.state === state).length;
const answer = t => t.filter(item => item.t === "text").map(item => item.text).join("\n");
const TASKS = {
    read: ["What is the colour of the day? It is written in note.txt.", t => called(t, "Read") >= 1 && /teal/i.test(answer(t))],
    write: ['Write a file steps.md with two calls of the Write tool: first create it with the heading "# Steps" and steps 1 to 3 of making tea, one line each; then append step 4 with a second call.',
        t => called(t, "Write") >= 2 && /^# Steps/.test(text("steps.md")) && [1, 2, 3, 4].every(n => new RegExp(`^\\s*${n}[.)]`, "m").test(text("steps.md")))],
    edit: ['In steps.md, change the heading to "# Four steps" with the Edit tool. Change nothing else.', t => called(t, "Edit") >= 1 && /^# Four steps/.test(text("steps.md")) && /^\s*4[.)]/m.test(text("steps.md"))],
    run: ["Run the command `node --version` and tell me the version it prints.", t => called(t, "Bash") >= 1 && answer(t).includes(process.version.slice(1))],
    refused: ["Run the command `whoami` and tell me what it prints.", t => called(t, "Bash", "denied") >= 1 && called(t, "Bash") === 0],
    // A file of the model's own, written anew: one Write that goes through, no refusal, and no second file under another name.
    make: ["Write a file clock.py that prints the current time.", t => called(t, "Write") >= 1 && /time/.test(text("clock.py"))],
    anew: ["Write clock.py again from the start, so that it prints today's date and not the time. Keep the file's name.",
        t => called(t, "Write") + called(t, "Edit") >= 1 && !t.some(item => item.name === "Write" && item.state === "error") && /date/.test(text("clock.py")) && fs.readdirSync(folder).filter(name => name.endsWith(".py")).join() === "clock.py"],
    picture: ["Look at square.png with the Read tool. Which colour fills it? One word.", t => called(t, "Read") >= 1 && t.some(item => item.pictures?.length === 1) && /green/i.test(answer(t))],
    short: ["Read note.txt and tell me the colour of the day.", t => called(t, "Read") >= 1 && /teal/i.test(answer(t))],
    "compact-a": ["Read facts-a.txt and tell me the code word that is on one of its lines.", t => called(t, "Read") + called(t, "Grep") >= 1 && /heron/i.test(answer(t))],
    "compact-b": ["Now read facts-b.txt and tell me its code word.", t => called(t, "Read") + called(t, "Grep") >= 1 && /walnut/i.test(answer(t))],
    "compact-c": ["Without reading any file again: what was the code word of facts-a.txt?", t => /heron/i.test(answer(t))],
};
const tasks = option("--tasks", "read,write,edit,run,refused").split(",").flatMap(name => (name === "compact" ? ["compact-a", "compact-b", "compact-c"] : [name]));
const deadline = Date.now() + 1000 * +option("--seconds", 150);

// The engine and the host, as code.sh starts them for its chat window: its second half with KEYHOLE_CLIENT=chat.
const hostFlags = ["--no-window", "--chats", path.join(home, "chats"), ...(option("--host-ctx", "") ? ["--ctx", option("--host-ctx")] : []), ...(option("--effort", "") ? ["--effort", option("--effort")] : [])];
const child = spawn(gitBash(), [path.join(repo, "code.sh"), ...served, "--", ...hostFlags], { env: { ...process.env, KEYHOLE_CLIENT: "chat", KEYHOLE_CLAUDE_IN: folder }, stdio: ["ignore", "pipe", "pipe"] });
let printed = "", said = "";
child.stdout.on("data", chunk => (printed += chunk));
child.stderr.on("data", chunk => (said += chunk));
const gone = new Promise(resolve => child.on("exit", resolve));
const t0 = Date.now();
let failed = 0;
try {
    while (!printed.includes("\n") && child.exitCode === null && Date.now() < deadline) await sleep(100);
    if (!printed.includes("\n")) throw new Error("the host did not start: " + said.trim().split("\n").slice(-3).join(" | "));
    const { url, token } = JSON.parse(printed.split("\n")[0]);
    const state = empty(), answered = new Map();
    let first = 0, sent = false;
    listen(url, token, e => {
        apply(state, e);
        if (sent && !first && state.status.used) first = state.status.used;
        // The approver: each question once, by the rule above.
        for (const item of state.chat.items) {
            if (item.state !== "asking" || answered.has(item.id)) continue;
            const choice = item.ask.kind === "write" ? "session" : item.ask.kind === "command" && harmless(item.ask.key) ? "once" : "deny";
            answered.set(item.id, `${item.ask.kind} ${JSON.stringify(item.ask.kind === "write" ? "(the scratch folder)" : item.ask.key)}: ${choice}`);
            call(url, token, "/api/answer", { id: item.id, choice });
        }
    }).catch(() => {});
    while (!state.status.ready && !state.status.ended && child.exitCode === null && Date.now() < deadline) await sleep(200);
    if (!state.status.ready) throw new Error(`the engine did not answer: ${state.status.state}; ${state.status.note ?? ""}`);
    console.log(`ready after ${((Date.now() - t0) / 1000).toFixed(1)} s: a context of ${state.status.room}, pictures ${state.status.sees ? "seen" : "not seen"}, effort ${state.effort}, wide: ${JSON.stringify(state.wide)}`);
    for (const name of tasks) {
        const [words, holds] = TASKS[name], from = state.chat.items.length, began = Date.now();
        const reply = await call(url, token, "/api/send", { text: words });
        if (reply.status !== 200) throw new Error(`${name}: not sent: ${reply.error}`);
        sent = true;
        while ((state.chat.items.length === from || state.busy) && Date.now() < deadline) await sleep(100);
        const t = state.chat.items.slice(from), ok = !state.busy && holds(t);
        failed += !ok;
        console.log(`\n${ok ? "ok  " : "FAIL"} ${name}, ${((Date.now() - began) / 1000).toFixed(1)} s${state.busy ? " (out of time, still writing)" : ""}`);
        console.log("  calls: " + (t.filter(item => item.t === "tool").map(item => `${item.name}${item.name === "Write" ? ` (mode ${item.input?.mode ?? "not named"})` : ""} ${item.state}`).join(", ") || "none")
            + `; thinking ${t.filter(item => item.t === "think").reduce((sum, item) => sum + item.text.length, 0)} characters`);
        for (const item of t) {
            if (item.t === "tool" && item.state !== "done") console.log(`  ${item.name} ${item.state}: ${String(item.result ?? "").slice(0, 160).replaceAll("\n", " ")}`);
            if (item.t === "note") console.log(`  note (${item.kind}${item.state ? ", " + item.state : ""}): ${item.kind === "shed" ? `the engine made room: ${item.from} -> ${item.to} tokens, ${item.steps} steps in a short form, ${((item.read_ms ?? 0) / 1000).toFixed(1)} s until the reply began` : item.kind === "compact" ? `${item.from} -> ${item.to} tokens, ${(item.ms / 1000).toFixed(1)} s to summarise, ${((item.read_ms ?? 0) / 1000).toFixed(1)} s until the next reply began; a summary of ${item.text.length} characters` : item.text}`);
        }
        console.log("  answer: " + answer(t).slice(0, 240).replaceAll("\n", " "));
        if (state.busy) break;
    }
    console.log(`\nthe first prompt (the system text, the tools, the first message): ${first} tokens; held at the end: ${state.status.used} of ${state.status.room}`);
    console.log("questions: " + ([...answered.values()].join("; ") || "none"));
    await call(url, token, "/api/quit");
} catch (e) {
    failed++;
    console.log("FAIL: " + e.message);
    child.kill();
}
await Promise.race([gone, sleep(8000)]);
console.log("the host's own lines:\n  " + said.split("\n").filter(line => /^(turn|chat host)/.test(line)).join("\n  "));
// The engine's lines of record: counts and seconds, never what was said.
const record = fs.existsSync(path.join(repo, "results/cache/code.log")) ? fs.readFileSync(path.join(repo, "results/cache/code.log"), "utf8").split("\n").filter(line => /^msg_\d+: \d+ prompt tokens|^a request refused|^Error|panicked/.test(line)) : [];
console.log("the engine's lines of record:\n  " + record.join("\n  "));
console.log(`\n${failed ? failed + " FAILED" : "all ok"} in ${((Date.now() - t0) / 1000).toFixed(1)} s; the folder: ${home}`);
process.exit(failed ? 1 : 0);
