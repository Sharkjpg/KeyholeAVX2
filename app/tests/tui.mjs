// The check of Keyhole in a terminal (app/tui): `node app/tests/tui.mjs [--pictures DIR]`. No model and no terminal: the real host with the scripted engine, a stand-in for the screen, and keys as a
// terminal sends them. With --pictures each screen is written as a page (HTML), to be looked at in a browser. Everything happens in folders of its own under the system's temporary one.
import assert from "node:assert";
import { spawn } from "node:child_process";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { KEYHOLE } from "../common.mjs";
await import("./pc32.mjs"); // the PC the pictures are of: 32 GB of RAM and a 16 GB card
const { engine } = await import("./fake.mjs"), { MODEL_FILES, removed, scratch, sparse } = await import("./scratch.mjs"), { sleep } = await import("./side.mjs");
const { start } = await import("../host/start.mjs"), { store } = await import("../settings.mjs"), { gitBash } = await import("../tools/run.mjs"), { face } = await import("../tui/main.mjs");
const { asks } = await import("../tui/ask.mjs"), { call } = await import("../web/state.js"), { clean, cut, pad, size, words, wrap } = await import("../tui/text.mjs"), { keys } = await import("../tui/keys.mjs"), { box } = await import("../tui/box.mjs"), { prose } = await import("../tui/prose.mjs"), { code } = await import("../tui/theme.mjs"), { Cells } = await import("../tui/cells.mjs"), { page } = await import("./tui-picture.mjs");

const into = process.argv.includes("--pictures") ? process.argv[process.argv.indexOf("--pictures") + 1] : "";
if (into) fs.mkdirSync(into, { recursive: true });
const picture = (name, lines, width) => into && fs.writeFileSync(path.join(into, `${name}.html`), page(lines, width));

/** A terminal of `columns` by `rows` for a host: its keys, what it shows, and a wait for words on it. */
function screenOf(host, columns = 100, rows = 34, more = {}) {
    const input = Object.assign(new EventEmitter(), { setRawMode() {}, resume() {}, pause() {} }), output = Object.assign(new EventEmitter(), { columns, rows, written: "", write(t) { this.written += t; } });
    const f = face(host, { input, output, depth: 24, home: os.homedir(), ...more }), type = text => input.emit("data", Buffer.from(text)), shown = () => f.draw().map(words).join("\n");
    const until = async (test, what) => { for (let i = 0; i < 500; i++, await sleep(20)) if (typeof test === "string" ? shown().includes(test) : test(f.state)) return; throw new Error(`waited in vain for ${what ?? JSON.stringify(test)}:\n${shown()}`); };
    return { ...f, input, output, type, shown, until, picture: name => picture(name, f.draw(), columns) };
}

// 1. Words on a terminal: measured by columns, wrapped between words, cut with a sign, and with nothing in them that a terminal obeys.
assert.deepStrictEqual([size([["日本", ""]]), size([["e\u0301👍", ""]]), words(cut([["a long line", ""]], 6)), words(pad([["ab", ""]], 4))], [4, 3, "a lon…", "ab  "]);
assert.deepStrictEqual(wrap([["one two ", ""], ["three four", "bold"]], 9).map(words), ["one two ", "three ", "four"]);
assert.deepStrictEqual(wrap([["abcdefghij", ""]], 4, { exact: true }).map(words), ["abcd", "efgh", "ij"]);
assert.strictEqual(clean("a\x1b]0;title\x07b\x1b[2J\u202ec\td\r\ne"), "a·]0;title·b·[2J·c    d\ne");
assert.deepStrictEqual([code("orange bold", 24), code("#010203 on#040506", 24), code("orange", 0), code("filled", 0)], ["\x1b[0;1;38;2;255;122;69;48;2;11;14;19m", "\x1b[0;38;2;1;2;3;48;2;4;5;6m", "\x1b[0m", "\x1b[0;1;7m"]);
{ // Cells: what is put later lies over what was there, a sign of two columns is never cut in half, and nothing stands outside.
    const c = new Cells(6, 2);
    c.put(0, 0, "日本", "bold"); c.put(1, 0, "x"); c.ground(0, 1, 6, 1, "strip"); c.right(6, 1, [["ab", "dim"]]); c.put(5, 0, "yz"); c.put(-1, 1, "·");
    assert.deepStrictEqual(c.lines(), [[[" ", "bold"], ["x", ""], ["本", "bold"], [" y", ""]], [["    ", " strip"], ["ab", "dim strip"]]]);
    c.put(0, 0, "a\x1b[2J\n"); // whatever was not cleaned before
    assert.strictEqual(words(c.lines()[0]), "a·[2J·");
}
assert.deepStrictEqual(prose("# Title\n\n- **one** `two`\n- three\n\n```js\nconst a = 1;\n```", 40).map(words), ["Title", "", "• one two", "• three", "", "  js", "  ▏ const a = 1;"]);
// Keys, a paste in one piece, an Esc by itself, and a key that comes in two halves.
{
    const got = [], k = keys(x => got.push(x));
    for (const part of ["hé", "\x1b[", "A\x1b[1;5C", "\x1b[200~two\nlines", "\x1b[201~\r", "\x1b"]) k.feed(part);
    await sleep(80);
    assert.deepStrictEqual(got, [{ text: "hé" }, { key: "up" }, { key: "ctrl-right" }, { paste: "two\nlines" }, { key: "enter" }, { key: "esc" }]);
    const b = box();
    b.put("one 👍🏽 two"); b.key("ctrl-w"); b.key("back"); b.key("back"); b.put("!"); b.key("home"); b.put(">");
    assert.deepStrictEqual([b.text, b.lines(4, 5)], [">one !", { rows: [">one", " !"], cursor: [0, 1] }]);
    const empty = box(); // Home on a first line that is empty stays on it
    empty.put("\nabc"); empty.key("home"); empty.key("left"); empty.key("home"); empty.put("x");
    assert.strictEqual(empty.text, "x\nabc");
    const long = box(), since = Date.now(); // a minified file pasted, and two words behind it
    long.put("x".repeat(50_000) + " fix  this"); long.key("ctrl-left"); long.key("ctrl-w");
    assert.ok(long.text === "x".repeat(50_000) + " this" && Date.now() - since < 2000, `${Date.now() - since} ms`);
}

{ // A step beside this PC's own figure is one that the setting takes, on every card: each check throws where it is not.
    const { ADVANCED, described } = await import("../settings.mjs"), { fits } = await import("../fit.mjs"), { stepped } = await import("../tui/settings.mjs");
    for (const gb of [8, 12, 16, 24]) for (const item of described({ fast: true }).filter(i => i.min != null)) for (const by of [-1, 1])
        ADVANCED[item.key].check(stepped({ settings: { [item.key]: item.default }, fits: fits({ ram: 32 * 2 ** 30, gpu: { bytes: gb * 2 ** 30 } }) }, item, "Qwen4-35B-A3B-UD-IQ4_XS", by));
}
{ // The longest context that a card of 12 GB holds of Muse Glimmer, with its draft model beside it and without.
    const { CONTEXTS, contexts } = await import("../settings.mjs"), { fitsAt } = await import("../fit.mjs"), { FILES } = await import("../models/catalog.mjs"), { contextOf } = await import("../tui/models.mjs");
    const file = FILES.find(f => f.id === "Muse-Glimmer-1.5-30B-Uncensored-GSQ-RCO-IQ3_XXS"), word = file.modes[0].word, at = fitsAt({ ram: 32 * 2 ** 30, gpu: { bytes: 12 * 2 ** 30 } }, CONTEXTS);
    assert.deepStrictEqual([true, false].map(drafts => contextOf({ contextsOf: { [word]: contexts(word) }, fitsAt: at, starts: { [word]: { drafts } } }, { kind: "model", word, file }, 1048576)), [524288, 1048576]);
}
// Two commands of one reply are asked about one right behind the other: a key held down, or typed ahead, that comes before the second was drawn answers nothing.
{
    const sent = [], q = asks((route, { id, choice }) => sent.push([id, choice]), () => {}), on = (id, k) => q.key(state(id), k, box()), state = id => ({ chat: { id: "c", items: [{ id, state: "asking", name: "Bash", input: { command: `echo ${id}` }, ask: { kind: "command", key: id, session: true } }] } });
    q.draw(state("one"), 60, 10);
    await sleep(520);
    for (const key of ["y", "a"]) { on("one", { text: key }); on("two", { text: key }); on("two", { text: key }); }
    assert.deepStrictEqual(sent, [["one", "once"]]);
    q.draw(state("two"), 60, 10);
    await sleep(520);
    on("two", { text: "y" });
    assert.deepStrictEqual(sent, [["one", "once"], ["two", "once"]]);
}

const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-tui-")), project = path.join(home, "my-game"), was = process.cwd();
fs.mkdirSync(project);
let host = null, second = null, done = false;
const box1 = await scratch("keyhole-tui-app-");
try {
    // 2. A chat with its tools, on an engine that says what a script says: thinking, a reply, a file written once it is allowed, a command refused.
    process.chdir(project);
    const fake = await engine();
    host = await start({ engine: fake.url, ctx: 32768, effort: "medium", log: "", bash: gitBash(), chats: path.join(home, "chats"), quiet: true, look: null });
    const t = screenOf(host, 100, 46);
    await t.until("It can read and change files", "the engine to answer");
    const game = "const speed = 120;\n\nfunction tick() {\n  move(); // one step\n  setTimeout(tick, speed);\n}\n";
    fake.script.push({ blocks: [{ thinking: "The snake moves on a timer. A file first, then the faster timer." }, { text: "I'll write the game's loop first:" }, { name: "Write", input: { file_path: path.join(project, "game.js"), content: game } }] },
        { blocks: [{ name: "Edit", input: { file_path: path.join(project, "game.js"), old_string: "const speed = 120;", new_string: "let speed = 120;\nconst faster = () => (speed = Math.max(60, speed - 4));" } }] },
        { blocks: [{ name: "Bash", input: { command: "rm -rf build && node game.js" } }] },
        { blocks: [{ text: "Done. Each apple now takes **4 ms** off the timer, down to 60:\n\n| apples | ms a step |\n|---|---|\n| 0 | 120 |\n| 5 | 100 |\n| 15 | 60 |\n\nRun it with `node game.js`." }] });
    t.type("make the snake faster each apple\r"); t.type("\t"); // a question that comes while another screen is open is told there
    await t.until("The model asks you something: esc goes to the chat.");
    t.type("\x1b");
    await t.until("Let the model create and change files in this folder?");
    t.type("y"); // on its way before the question came: answers nothing
    await sleep(50);
    assert.ok(t.state.chat.items.some(i => i.state === "asking"));
    await sleep(550);
    t.picture("3-question");
    assert.ok(/y .*yes, once.*a .*always.*n .*no/.test(t.shown()), t.shown());
    t.type("a");
    await t.until("Run this command?");
    assert.deepStrictEqual([fs.readFileSync(path.join(project, "game.js"), "utf8").includes("faster"), t.shown().includes("rm -rf build && node game.js")], [true, true]);
    t.type("\t"); assert.strictEqual(t.view(), "engine"); t.type("\x1b"); await sleep(60); assert.strictEqual(t.view(), "chat"); // another screen first, and the question still stands
    await sleep(550);
    t.type("n");
    await t.until(s => !s.busy && s.chat.items.at(-1)?.t === "text", "the turn's end");
    const all = t.shown();
    for (const part of ["▌ make the snake faster each apple", "◇ thought", "● write game.js ──", "─ 6 lines ─╮", "● edit game.js ──", "─ +2 −1 ─╮", "+ let speed = 120;", "● run rm -rf build && node game.js ──", "─ not run ─╮", "apples │ ms a step", "Each apple now takes 4 ms off"]) assert.ok(all.includes(part), `${part} is not in\n${all}`);
    t.picture("4-chat");
    t.type("\x0f"); // everything unfolded
    assert.ok(t.shown().includes("The snake moves on a timer.") || t.shown().includes("one step"), t.shown());
    t.type("\x0f");
    // What a command or a file holds reaches the terminal as words alone.
    fake.script.push({ blocks: [{ text: "odd \x1b]0;owned\x07 words" }] });
    t.type("say it\r");
    await t.until("odd ·]0;owned· words");
    // Nor does a path that it asks to read, or a name that no tool has.
    fake.script.push({ blocks: [{ name: "Read", input: { file_path: path.join(path.dirname(project), "else\x1b]0;owned\x07\nwhere", "notes.txt") } }] }, { blocks: [{ name: "Re\x1b]0;owned\x07ad", input: {} }] }, { blocks: [{ text: "None of it." }] });
    t.type("read it\r");
    await t.until("Read this, outside the working folder?");
    assert.ok(t.shown().includes("else·]0;owned·"), t.shown());
    await sleep(550);
    t.type("n");
    await t.until("None of it.");
    assert.ok(!/\x1b\]0;owned|\n/.test(t.output.written));
    // A long command is shown to its end before it can be allowed.
    fake.script.push({ blocks: [{ name: "Bash", input: { command: Array.from({ length: 60 }, (_, i) => `echo line ${i}`).join("\n") } }] }, { blocks: [{ text: "Fine." }] });
    t.type("run many\r");
    await t.until("↓ shows the rest first");
    await sleep(550);
    t.type("y");
    await sleep(100);
    assert.ok(t.state.chat.items.some(i => i.state === "asking"), "allowed before it was seen whole");
    t.type("\x1b[6~\x1b[6~\x1b[6~\x1b[6~\x1b[6~\x1b[6~");
    await t.until("echo line 59");
    t.type("y");
    await t.until("Fine.");
    // A long paste comes in pieces, whose borders fall inside letters of two bytes and more: here each byte by itself.
    const pasted = "مرحبا، 日本 ✓ ";
    for (const byte of Buffer.from(`\x1b[200~${pasted.repeat(3)}\x1b[201~`)) t.input.emit("data", Buffer.from([byte]));
    assert.ok(t.shown().includes(pasted.repeat(3)), t.shown());
    t.type("\x15");
    // Esc stops a reply; Ctrl+C twice leaves.
    fake.script.push({ slow: 200, blocks: [{ text: "a b c d e f g h i j k l m n o p q r s t u v w x y z ".repeat(20) }] });
    t.type("talk\r");
    await t.until("a b c");
    t.type("\x1b");
    await t.until(s => !s.busy, "the reply to stop");
    const closes = host.ended;
    t.type("\x03");
    await t.until("Press it again to leave");
    t.type("\x03");
    await closes;
    await sleep(50);
    assert.ok(t.output.written.endsWith("\x1b[?1049l"), "the terminal is not as it was");
    host = null;

    // 3. The app: its models, a start from the first screen with its choices, the chat and the engine's panels beside it on a wide terminal, the other screens, and the chat opened again.
    const story = path.join(box1.home, "story.md");
    fs.writeFileSync(story, "Here is a small cache:\n\n```python\nclass Cache:\n    def __init__(self, room=128):\n        self.room = room  # entries\n        self.held = {}\n```\n\nIt keeps the newest entries and lets the oldest go.");
    Object.assign(process.env, { FAKE_STORY: story, FAKE_LOAD_MS: "900" });
    sparse(path.join(box1.home, "models"), MODEL_FILES);
    const settings = store(box1.settings);
    settings.set({ models: path.join(box1.home, "models"), mode: "qwen4-35b-iq4xs" });
    process.chdir(box1.work);
    fs.mkdirSync(path.join(box1.home, "chats"));
    fs.writeFileSync(path.join(box1.home, "chats", "older000-00000001.json"), JSON.stringify({ v: 1, id: "older000-00000001", title: "An older chat", created: 1, updated: 1, folder: box1.other, messages: [{ role: "user", content: [{ type: "text", text: "hello" }] }], items: [{ t: "user", text: "hello" }], undo: {} }));
    second = await start({ engine: `http://127.0.0.1:${box1.port}`, ctx: 0, effort: "medium", log: box1.log, bash: gitBash(), chats: path.join(box1.home, "chats"), quiet: true, app: { repo: box1.repo, bash: gitBash(), settings, engine: box1.engine, others: async () => 840e6 } });
    // The line to the host can be cut, as Node's fetch does after five minutes without an event (Windows, no engine running).
    const fetched = globalThis.fetch;
    let cut = null;
    globalThis.fetch = async (url, how) => {
        const res = await fetched(url, how);
        if (!String(url).endsWith("/api/events")) return res;
        const from = res.body.getReader();
        return new Response(new ReadableStream({ start(to) { cut = () => { from.cancel().catch(() => {}); to.error(new TypeError("terminated")); }; }, async pull(to) { const { done, value } = await from.read(); if (done) to.close(); else to.enqueue(value); } }));
    };
    let stops = null;
    const a = screenOf(second, 122, 36, { folder: box1.work, file: box1.log, ended: runs => (stops = runs) }), sized = (columns, rows) => { Object.assign(a.output, { columns, rows }); a.output.emit("resize"); };
    await a.until("on this PC");
    await a.until("best here");
    cut();
    await sleep(100);
    assert.ok(!a.output.written.endsWith("\x1b[?1049l"), "the picture closed where the line to the host was cut"); // and all that follows comes over the line that took its place
    assert.ok(/▌ Qwen4 35B +UD-IQ4_XS .*best here/.test(a.shown()), a.shown());
    // Its effort and context, a key each; what is searched for; a setting. Nothing of it starts anything.
    const chosen = () => a.draw().flatMap(l => l.filter(([, s]) => s.startsWith("filled")).map(([w]) => w.trim()));
    assert.deepStrictEqual(chosen(), ["Models", "high", "auto", "Start"]);
    a.type("e"); a.type("c"); a.type("c");
    assert.deepStrictEqual(chosen(), ["Models", "xhigh", "64k", "Start"]);
    a.picture("1-models");
    a.type("c"); a.type("c"); a.type("/flash-next iq4"); // whose model takes 128k at most: that is what it would start with, and the choice stays for the others
    assert.deepStrictEqual(chosen().slice(-2), ["128k", "Start"]);
    a.type("\x1b"); await sleep(60);
    assert.deepStrictEqual(chosen().slice(-2), ["256k", "Start"]);
    a.type("C"); a.type("C");
    a.type("/nemo iq3_xxs");
    assert.ok(/▌ NemoChonk Nano +GSQ-RCO-IQ3_XXS/.test(a.shown()) && !a.shown().includes("Flash-Next"), a.shown());
    a.type("\x1b"); await sleep(60);
    a.type("a/experts-iq4_nl"); // made here from another file: nothing of it is offered to download
    assert.ok(a.shown().includes("not made") && !a.shown().includes("Download") && !a.shown().includes("enter download"), a.shown());
    a.type("\r"); await a.until("It is made on this PC from the 8-bit file: keyhole-cli pull qwen4-35b-q4 does it, or the window.");
    a.type("\x1b"); await sleep(60); a.type("a");
    a.type("s");
    await a.until("RAM for experts");
    const knob = () => /▌ (.+?) +‹ (.+?) ›/.exec(a.shown())?.slice(1);
    for (let i = 0; i < 60 && knob()?.[0] !== "Drafting head"; i++) a.type("\x1b[B");
    a.picture("2-settings");
    assert.deepStrictEqual(knob(), ["Drafting head", "on"]);
    a.type("\x1b[C"); await a.until(s => s.app.settings.head === false, "the switch off"); a.type("d"); await a.until(s => s.app.settings.head === true, "its default again");
    for (let i = 0; i < 60 && knob()?.[0] !== "RAM for experts"; i++) a.type("\x1b[A");
    a.type("12\r"); await a.until(s => s.app.settings.ramGb === 12, "a figure typed"); a.type("1.2.3\r"); await a.until("1.2.3 is not a figure."); assert.strictEqual(a.state.app.settings.ramGb, 12); a.type("\x1b"); await sleep(60); a.type("d"); await a.until(s => s.app.settings.ramGb == null, "auto again");
    a.type("\x1b"); await sleep(60);
    a.type("\r");
    await a.until(s => ["starting", "loading"].includes(s.app.phase), "the start");
    a.type("write a cache in python\r"); a.type("and keep it small\r"); // sent once the model is there, both
    a.picture("3-loading");
    a.type("\t"); a.type("x"); await a.until(s => s.status?.ready, "the model"); a.type("x"); // that they are sent takes the question of the first x away: the second one asks it again
    assert.ok(a.shown().includes("Press x again to stop the engine."), a.shown()); a.type("\x1b");
    await a.until("lets the oldest go.");
    await a.until(s => !s.busy, "the reply's end");
    assert.deepStrictEqual([a.state.effort, a.state.app.ran.context, a.state.chat.items[0].text], ["xhigh", 65536, "write a cache in python\n\nand keep it small"]);
    await sleep(1200);
    for (const part of ["Writing", "Memory", "Experts", "This PC", "3,589 VRAM", "ctrl+e effort", "/64k"]) assert.ok(a.shown().includes(part), `${part} is not in\n${a.shown()}`);
    // Another effort from the next message on, and back.
    a.type("\x05"); await a.until("Low effort from your next message on."); a.type("/effort xhigh\r"); await a.until("Xhigh effort, as it was.");
    a.type("/mo"); await a.until("choose another model"); a.picture("5-chat-wide"); a.type("\x1b"); await sleep(60); a.type("\x15");
    a.type("\t"); await a.until("This reply"); a.picture("6-engine-wide");
    a.type("\t\t"); await a.until("The engine's log"); assert.ok(a.shown().includes("loaded in"), a.shown()); a.picture("7-log");
    sized(100, 34); a.type("\x1b"); await sleep(60);
    assert.ok(a.shown().includes("context ") && a.shown().includes("tab engine"), a.shown()); // the line under it says what no panel does
    a.type("\t"); assert.ok(/in VRAM/.test(a.shown()) && a.shown().includes("Memory"), a.shown()); a.picture("8-engine");
    a.type("\t"); a.picture("9-models");
    a.type("\x1b"); await sleep(60); a.type("/new\r");
    await a.until(s => !s.chat.items.length, "a new chat");
    a.type("/chats\r");
    await a.until("▌ write a cache in python");
    a.type("\r");
    await a.until(s => s.chat.items.length > 0, "the chat opened again");
    assert.ok(!a.shown().includes("was held in"), a.shown());
    a.type("/chats\r"); await a.until("An older chat"); a.type("\x1b[F\r"); // one that was held in another folder says so
    await a.until(() => /This chat was held in \S.*other work: the tools work in .*work now\./.test(a.shown()), "where that chat was held");
    // On a small terminal nothing stands outside it, on any screen.
    for (const [w, h] of [[80, 24], [46, 20], [24, 9]]) { sized(w, h); for (let i = 0; i < 4; i++) { const lines = a.draw(); assert.ok(lines.length === h && lines.every(l => size(l) <= w), `${w} x ${h}, ${a.view()}`); if (w > 24) picture(`s-${w}-${a.view()}`, lines, w); a.type("\t"); } }
    // Pressed twice, x stops the engine and Delete a file, for as long as the question that the first press asked stands: here the words of an engine that ends by itself take its place.
    const file = path.join(box1.home, "models", "Qwen4-35B-A3B-UD-GGUF", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"), to = screen => { while (a.view() !== screen) a.type("\t"); };
    sized(122, 36); to("engine");
    a.type("x"); assert.ok(a.shown().includes("Press x again to stop the engine."), a.shown()); a.type("x");
    await a.until(s => s.app.phase === "idle", "the engine's stop");
    assert.ok(!a.shown().includes("x stop the engine"), a.shown());
    to("chat"); assert.ok(a.shown().split("\n").at(-1).includes("tab next screen") && !/VRAM|Not started/.test(a.shown().split("\n").at(-1)), a.shown()); // the keys, and nothing of an engine that is gone
    process.env.FAKE_END_MS = "400";
    to("models"); a.type("\r");
    await a.until(s => s.app.phase === "loading", "another start");
    to("models"); a.type("\x1b[3~"); assert.ok(a.shown().includes("Press delete once more."), a.shown());
    await a.until("the device was lost");
    assert.ok(a.shown().split("\n")[0].includes("no model is running"), a.shown()); // nor is the one that ended by itself named as if it loaded
    a.type("\x1b[3~"); assert.ok(a.shown().includes("Press delete once more."), a.shown());
    await call(second.url, second.token, "/api/app/settings", { set: { look: "light" } }); // the app's events go on, as a download's do, and that engine's words are not said again with each
    await sleep(150);
    assert.ok(a.shown().includes("Press delete once more.") && fs.existsSync(file), a.shown());
    a.type("\x1b[3~"); await a.until("is deleted.");
    assert.ok(!fs.existsSync(file));
    // Left with an engine that runs: the terminal is given back at once, and what it still waits for can be said there.
    delete process.env.FAKE_END_MS;
    assert.ok(chosen().includes("Start"), a.shown()); // the other file that is here: nothing is downloaded
    a.type("\r"); await a.until(s => s.status?.ready, "the last start");
    a.quit();
    await second.ended;
    assert.strictEqual(stops, true);
    globalThis.fetch = fetched;
    second = null;

    // 4. The program itself, in a process and a folder of its own: where a failure that nothing caught ends it, the terminal is as it was, and the failure is said there and kept in the log.
    const away = path.join(home, "Keyhole"), data = path.join(home, "data"), main = pathToFileURL(path.join(away, "app", "tui", "main.mjs")).href, got = { out: "", err: "" };
    await fs.promises.cp(path.join(KEYHOLE, "app"), path.join(away, "app"), { recursive: true, filter: f => !/[\\/]app[\\/](tests|native|release)([\\/]|$)/.test(f) });
    fs.mkdirSync(path.join(data, "Keyhole"), { recursive: true });
    fs.writeFileSync(path.join(data, "Keyhole", "settings.json"), JSON.stringify({ v: 2, updates: false })); // it asks nothing outside this PC
    const program = spawn(process.execPath, ["--input-type=module", "-e", `const { terminal } = await import(${JSON.stringify(main)}); process.stdin.on("data", typed => { if (String(typed) === "!") throw new Error("on purpose"); }); process.exitCode = await terminal();`],
        { cwd: home, env: { ...process.env, LOCALAPPDATA: data, XDG_DATA_HOME: data }, windowsHide: true }), over = new Promise(resolve => program.on("close", resolve));
    for (const name of ["out", "err"]) program[`std${name}`].setEncoding("utf8").on("data", text => (got[name] += text));
    for (let i = 0; i < 500 && !got.out.includes("\x1b[?1049h"); i++) await sleep(20);
    program.stdin.write("!");
    assert.deepStrictEqual([await over, got.out.endsWith("\x1b[?1049l"), /^Error: on purpose\n/.test(got.err), fs.readFileSync(path.join(away, "results", "cache", "app.log"), "utf8").includes("nothing caught: Error: on purpose")], [1, true, true, true], got.err);
    done = true;
} finally {
    host?.quit(); second?.quit();
    process.chdir(was);
    await sleep(300);
    await removed(home); await removed(box1.home);
}
console.log(done ? "ok" : "failed");
process.exit(done ? 0 : 1);
