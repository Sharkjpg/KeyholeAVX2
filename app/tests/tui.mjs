// The check of Keyhole in a terminal (app/tui): `node app/tests/tui.mjs [--pictures DIR]`. No model and no terminal: the real host with the scripted engine, a stand-in for the screen, and keys as a
// terminal sends them. With --pictures each screen is written as a page (HTML), to be looked at in a browser. Everything happens in folders of its own under the system's temporary one.
import assert from "node:assert";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
await import("./pc32.mjs"); // the PC the pictures are of: 32 GB of RAM and a 16 GB card
const { engine } = await import("./fake.mjs"), { MODEL_FILES, removed, scratch, sparse } = await import("./scratch.mjs"), { sleep } = await import("./side.mjs");
const { start } = await import("../host/start.mjs"), { store } = await import("../settings.mjs"), { gitBash } = await import("../tools/run.mjs"), { face } = await import("../tui/main.mjs");
const { clean, cut, pad, size, words, wrap } = await import("../tui/text.mjs"), { keys } = await import("../tui/keys.mjs"), { box } = await import("../tui/box.mjs"), { prose } = await import("../tui/prose.mjs"), { code } = await import("../tui/theme.mjs"), { Cells } = await import("../tui/cells.mjs"), { page } = await import("./tui-picture.mjs");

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
    assert.ok(!t.output.written.includes("\x1b]0;owned"));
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
    second = await start({ engine: `http://127.0.0.1:${box1.port}`, ctx: 0, effort: "medium", log: box1.log, bash: gitBash(), chats: path.join(box1.home, "chats"), quiet: true, app: { repo: box1.repo, bash: gitBash(), settings, engine: box1.engine, others: async () => 840e6 } });
    const a = screenOf(second, 122, 36, { folder: box1.work, file: box1.log }), sized = (columns, rows) => { Object.assign(a.output, { columns, rows }); a.output.emit("resize"); };
    await a.until("on this PC");
    await a.until("best here");
    assert.ok(/▌ Qwen4 35B +UD-IQ4_XS .*best here/.test(a.shown()), a.shown());
    // Its effort and context, a key each; what is searched for; a setting. Nothing of it starts anything.
    const chosen = () => a.draw().flatMap(l => l.filter(([, s]) => s.startsWith("filled")).map(([w]) => w.trim()));
    assert.deepStrictEqual(chosen(), ["Models", "high", "auto", "Start"]);
    a.type("e"); a.type("c"); a.type("c");
    assert.deepStrictEqual(chosen(), ["Models", "xhigh", "64k", "Start"]);
    a.picture("1-models");
    a.type("/nemo iq3_xxs");
    assert.ok(/▌ NemoChonk Nano +GSQ-RCO-IQ3_XXS/.test(a.shown()) && !a.shown().includes("Flash-Next"), a.shown());
    a.type("\x1b"); await sleep(60);
    a.type("s");
    await a.until("RAM for experts");
    const knob = () => /▌ (.+?) +‹ (.+?) ›/.exec(a.shown())?.slice(1);
    for (let i = 0; i < 60 && knob()?.[0] !== "Drafting head"; i++) a.type("\x1b[B");
    a.picture("2-settings");
    assert.deepStrictEqual(knob(), ["Drafting head", "on"]);
    a.type("\x1b[C"); await a.until(s => s.app.settings.head === false, "the switch off"); a.type("d"); await a.until(s => s.app.settings.head === true, "its default again");
    for (let i = 0; i < 60 && knob()?.[0] !== "RAM for experts"; i++) a.type("\x1b[A");
    a.type("12\r"); await a.until(s => s.app.settings.ramGb === 12, "a figure typed"); a.type("d"); await a.until(s => s.app.settings.ramGb == null, "auto again");
    a.type("\x1b"); await sleep(60);
    a.type("\r");
    await a.until(s => ["starting", "loading"].includes(s.app.phase), "the start");
    a.type("write a cache in python\r"); // sent once the model is there
    a.picture("3-loading");
    await a.until("lets the oldest go.");
    await a.until(s => !s.busy, "the reply's end");
    assert.deepStrictEqual([a.state.effort, a.state.app.ran.context], ["xhigh", 65536]);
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
    // On a small terminal nothing stands outside it, on any screen.
    for (const [w, h] of [[80, 24], [46, 20], [24, 9]]) { sized(w, h); for (let i = 0; i < 4; i++) { const lines = a.draw(); assert.ok(lines.length === h && lines.every(l => size(l) <= w), `${w} x ${h}, ${a.view()}`); if (w > 24) picture(`s-${w}-${a.view()}`, lines, w); a.type("\t"); } }
    a.quit();
    await second.ended;
    second = null;
    done = true;
} finally {
    host?.quit(); second?.quit();
    process.chdir(was);
    await sleep(300);
    await removed(home); await removed(box1.home);
}
console.log(done ? "ok" : "failed");
process.exit(done ? 0 : 1);
