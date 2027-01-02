// Keyhole in a terminal: the whole app with another face. The host is the app's own (host/start.mjs: the conversation, the tools and what they may do, the engine, the models and settings), and
// this is its page, drawn as text: it hears the same events and makes the same calls (web/state.js). So a chat begun in the window goes on here, and the other way round.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { StringDecoder } from "node:string_decoder";
import { format } from "node:util";
import { DATA, KEYHOLE } from "../common.mjs";
import { start } from "../host/start.mjs";
import { fetched } from "../host/updates.mjs";
import { appOpen, closed, keepLog, lastRun, tilde } from "../logs.mjs";
import { store } from "../settings.mjs";
import { SIGNS } from "../terminal.mjs";
import { gitBash } from "../tools/run.mjs";
import { efforts, readsAgain } from "../web/figures.js";
import { apply, call, empty, listen } from "../web/state.js";
import { asks } from "./ask.mjs";
import { box as editor } from "./box.mjs";
import { Cells } from "./cells.mjs";
import { beside, chat } from "./chat.mjs";
import { engine } from "./engine.mjs";
import { conversation } from "./items.mjs";
import { keys } from "./keys.mjs";
import { log, logOf } from "./log.mjs";
import { shining } from "./logo.mjs";
import { contextOf, contextsOf, effortsOf, groups, keysOf, modelOf, models, next, rowsOf, thinks } from "./models.mjs";
import { figures, pace as pacer } from "./now.mjs";
import { screen as display } from "./screen.mjs";
import { SETTINGS_KEYS, settings as settingsScreen, settingsOf, stepped } from "./settings.mjs";
import { clean } from "./text.mjs";
import { depthOf } from "./theme.mjs";
import { SCREENS, foot, place, top } from "./top.mjs";

const COMMANDS = [["/model", "choose another model"], ["/new", "a new chat"], ["/chats", "open an earlier chat"], ["/effort", "how hard it thinks: /effort low"], ["/engine", "what the engine does, in graphs"], ["/log", "the engine's log"], ["/folder", "work in another folder: /folder PATH"], ["/stop", "stop the engine, and keep Keyhole open"], ["/quit", "stop the engine and leave"]];
const CHAT_KEYS = [["enter", "send"], ["esc", "stop"], ["/", "commands"], ["tab", "next screen"], ["ctrl+o", "all of it"], ["ctrl+c", "leave"]], ENGINE_KEYS = [["tab", "next screen"], ["esc", "back to the chat"], ["x", "stop the engine"], ["ctrl+c", "leave"]], LOG_KEYS = [["↑↓", "scroll"], ["end", "the newest"], ["tab", "next screen"], ["esc", "back to the chat"], ["ctrl+c", "leave"]];
const ADD_KEYS = [["enter", "add the GGUF file with this path"], ["esc", "back"]];
const SCROLLS = { up: 1, down: -1, "page-up": 10, "page-down": -10 };

/** The terminal's face on a host that runs; `file`: the engine's log. `quit()` ends it. Gives its parts, for the checks: what it drew last, and its keys. */
export function face(host, { input, output, file = "", depth = depthOf(process.env), home = os.homedir(), folder = process.cwd(), ended = () => {} }) {
    const state = empty(), show = display(output, depth), box = editor(), talk = conversation(), pace = pacer(), read = logOf(file), post = (route, body) => call(host.url, host.token, route, body).then(r => { if (r.status !== 200) say(r.error); return r; });
    let view = "models", opened = Date.now(), known = false, whole = false, hint = "", hinted = 0, sure = 0, due = null, drawn = 0, last = [], asked = null;
    let at = 0, everything = false, search = null, adding = null, draft = null, knobs = null; // the Models screen: the chosen row, what is listed and searched for, the path of a file of one's own being typed, a start's choices, and the settings over it
    const back = { chat: { up: 0, most: null }, log: { up: 0, most: null } }; // how far each is scrolled back
    const questions = asks(post, () => soon());
    /** The word to the person goes, and with it a question that the same key pressed again answers (`sure`: Delete, x): one that nobody sees any more takes no answer. */
    const unsay = () => { hint = ""; if (typeof sure === "string") sure = 0; };
    const say = words => { unsay(); hint = words ? clean(String(words)) : ""; hinted = Date.now(); soon(); };
    /** Draws it in `wait` ms at the latest: at once after a key, and some twelve times a second while a reply comes, since the processor computes a part of the model. */
    const soon = (wait = 80) => { const when = Date.now() + wait; if (due && when >= drawn) return; clearTimeout(due); drawn = when; due = setTimeout(draw, wait); };
    const running = () => (known && !state.app) || ["waiting", "starting", "loading", "ready"].includes(state.app?.phase); // a host without the app has an engine of its own
    const go = to => { if (to !== view) opened = Date.now(); view = to; knobs = null; if (to === "models") { at = 0; search = adding = null; draft = null; } soon(); };
    const drafted = () => (draft ??= { effort: state.app?.settings?.effort, effortFor: state.app?.settings?.effortFor ?? "", context: state.app?.settings?.context ?? 0 });
    /** The choices for a start of the row: of the contexts one that it takes. */
    const draftFor = row => { const d = drafted(); return row && row.kind !== "chat" ? { ...d, context: contextOf(state.app, row, d.context) } : d; };
    const listed = () => groups(state, { everything, search: search ?? "" });
    /** The words of the efforts that the running model has. */
    const words = () => { const ran = state.app?.ran; return ran ? efforts(ran.like) : []; };

    function draw() {
        clearTimeout(due); due = null;
        const c = new Cells(show.width, show.height), f = figures(state, pace), runs = running();
        let cursor = null, keysNow = CHAT_KEYS, told = null;
        if (hint && Date.now() - hinted > 8000) unsay();
        if (!known) c.line(3, 3, [["opening…", "dim"]]);
        else if (view === "chat") {
            const typed = /^\/\S*$/.test(box.text) ? COMMANDS.filter(([name]) => name.startsWith(box.text)) : [], shape = chat(c, { state, f, talk, box, asks: questions, commands: typed, efforts: words(), ...back.chat, whole, plain: !depth, runs, since: opened });
            cursor = shape.cursor; back.chat = { up: shape.up, most: shape.most };
            if (runs && !beside(c, runs)) told = f;
        } else if (view === "engine") { const said = read(), { phase, why, advice } = state.app ?? {}; engine(c, { f, tail: said.length ? said : state.app?.tail ?? [], runs, ended: phase === "ended" ? { why, advice } : null }); keysNow = runs ? ENGINE_KEYS : ENGINE_KEYS.filter(([key]) => key !== "x"); }
        else if (view === "log") { back.log = log(c, { lines: read(), ...back.log }); keysNow = LOG_KEYS; }
        else {
            const all = listed(), rows = rowsOf(all), row = rows[(at = Math.max(0, Math.min(at, rows.length - 1)))];
            if (knobs) { settingsScreen(c, { app: state.app, ...knobs }); keysNow = SETTINGS_KEYS; }
            else { models(c, { state, all, chosen: row, draft: draftFor(row), everything, search, adding, since: opened }); keysNow = adding != null ? ADD_KEYS : keysOf(row, search); }
        }
        const asks_ = known && questions.of(state)?.id; // a question the model's work waits on: heard once, and told on every other screen
        if (asks_ && asks_ !== asked) show.bell();
        asked = asks_;
        top(c, state, view, home);
        foot(c, { keys: keysNow, hint: hint || (asked && view !== "chat" ? "The model asks you something: esc goes to the chat." : ""), f: told });
        last = c.lines();
        show.draw(last, cursor);
    }

    let waiting = "", before = null; // a message written before the model was there; the effort the chat was read with, while another is chosen
    async function send(words) {
        if (!running()) { go("models"); box.set(words); return say("Choose a model first: your message waits."); }
        if (!state.status?.ready) { waiting = waiting ? `${waiting}\n\n${words}` : words; return say("Sent as soon as the model is loaded."); } // a second one goes with the first
        back.chat.up = 0;
        if ((await post("/api/send", { text: words })).status !== 200) box.set(words);
    }
    async function think(word) {
        const was = state.effort, { like } = state.app.ran;
        if ((await post("/api/app/settings", { set: { effort: word, effortFor: like } })).status !== 200) return;
        before ??= was; draft = null;
        say(`${word[0].toUpperCase()}${word.slice(1)} effort${word === before ? ", as it was." : ` from your next message on. ${readsAgain(state.status?.used ?? 0, state.status?.counts?.peakRead)}`}`.trim());
    }
    async function order(words_) {
        const [name, ...rest] = words_.trim().split(/\s+/), given = rest.join(" "), screen = { "/model": "models", "/models": "models", "/chats": "models", "/engine": "engine", "/log": "log" }[name];
        if (name === "/quit" || name === "/exit") return quit();
        if (screen) { go(screen); if (name === "/chats") at = Math.max(0, rowsOf(listed()).findIndex(r => r.kind === "chat")); return soon(); }
        if (name === "/new") { back.chat.up = 0; return void (await post("/api/new")); }
        if (name === "/stop") return void (await post("/api/app/stop"));
        if (name === "/effort") { const all = words(); return !all.length ? say("No model is running: the Models screen has its effort.") : all.includes(given) ? think(given) : say(`/effort takes ${all.join(", ")}; it is ${state.effort} now.`); }
        if (name === "/folder") {
            if (!given) return say(`It works in ${state.folder}. /folder PATH takes another.`);
            const seen = await post("/api/app/folder", { folder: path.resolve(state.folder, given.replace(/^~(?=$|[\\/])/, home)) });
            return seen.status === 200 && running() ? say("The folder is taken at a start: /stop first, then choose the model again.") : seen.status === 200 ? ((folder = seen.folder), say(`The next start works in ${folder}.`)) : undefined;
        }
        return send(words_); // a skill's name (host/skills.mjs), or a word that begins so
    }
    async function choose(row) {
        if (!row) return;
        if (row.kind === "chat") {
            back.chat = { up: 0, most: null };
            if ((await post("/api/open", { id: row.chat.id })).status !== 200) return;
            go("chat");
            const n = Math.max(12, Math.floor((show.width - 49) / 2)); // the letters of each folder on the last line, where both are to stand
            if (row.chat.folder && row.chat.folder !== state.folder) say(`This chat was held in ${place(row.chat.folder, home, n)}: the tools work in ${place(state.folder, home, n)} now.`); // as the window says over it
            return;
        }
        const { app } = state, d = draftFor(row), same = running() && app.ran?.mode === row.word;
        if (row.file.made && !row.item?.here) return say(`It is ${row.file.made}: keyhole-cli pull ${row.word} does it, or the window.`);
        if (!row.file.own && !row.item?.here) return void (await post("/api/app/download", { file: row.file.id }));
        if (app.starts?.[row.word]?.error) return say(app.starts[row.word].error);
        if (same && d.context === app.settings.context) return go("chat");
        const made = { mode: row.word, folder, effort: d.effort, effortFor: d.effortFor, context: d.context };
        if ((await post(running() ? "/api/app/restart" : "/api/app/start", made)).status === 200) { back.chat = { up: 0, most: null }; go("chat"); }
    }

    /** A file of one's own added by its path, as typed or pasted, and chosen: the engine reads its header and says which model it is (app.mjs, `own-add`). */
    async function add(typed) {
        const file = typed.trim().replace(/^(["'])(.*)\1$/, "$2").replace(/^~(?=$|[\\/])/, home);
        if (!file) return;
        say("The engine reads its header…");
        const added = await post("/api/app/own-add", { file: path.resolve(state.folder || folder, file) });
        if (added.status !== 200) return; // `post` has said why
        say("It is on the list. Enter starts it.");
        at = Math.max(0, rowsOf(listed()).findIndex(r => r.word === added.word));
    }
    /** The keys of the Models screen. */
    function pick(k) {
        if (adding != null) {
            if (k.key === "enter") { const typed = adding; adding = null; return void add(typed); }
            if (k.key === "esc") adding = null; else if (k.key === "back") adding = [...adding].slice(0, -1).join(""); else if (k.text || k.paste) adding += clean(k.text ?? k.paste).replace(/\n/g, " ");
            return;
        }
        if (k.text?.length > 1 && [...k.text].length > 1) return [...k.text].forEach(text => pick({ text })); // typed faster than they came: each is a key of its own
        const all = rowsOf(listed()), row = all[at], typed = k.text ?? "", key = typed.toLowerCase(), model = row && row.kind !== "chat", moves = { up: -1, down: 1, "page-up": -10, "page-down": 10, home: -all.length, end: all.length }[k.key];
        if (moves) { at = Math.max(0, Math.min(all.length - 1, at + moves)); return; }
        if (k.key === "enter") return void choose(row);
        if (search != null) {
            if (k.key === "esc") search = null; else if (k.key === "back") search = search.slice(0, -1); else if (k.text || k.paste) search += clean(k.text ?? k.paste).replace(/\n/g, " "); else return;
            at = 0;
            return;
        }
        if (k.key === "esc") { if (running() || state.chat.items.length) go("chat"); }
        else if (key === "q") quit(); else if (key === "/") { search = ""; at = 0; } else if (key === "a") { everything = !everything; at = 0; } else if (key === "+") adding = "";
        else if (key === "e" && model) {
            const d = drafted(), to = next(effortsOf(row), thinks(row, d), [], typed === "E" ? -1 : 1), app = state.app, live = running() && app.ran?.mode === row.word;
            if (live) think(to); else draft = { ...d, effort: to, effortFor: modelOf(row) };
        } else if (key === "c" && model) { const d = draftFor(row), { all: open, off } = contextsOf(state.app, row, d); draft = { ...d, context: next(open, d.context, off, typed === "C" ? -1 : 1) }; }
        else if (key === "s" && model) knobs = { list: settingsOf(state.app, modelOf(row)), at: 0, typed: "", word: modelOf(row), id: row.file.id, name: row.file.own ? row.name : row.file.id };
        else if (key === "p" && row?.item?.job) post("/api/app/pause", { file: row.file.id });
        else if (k.key === "delete" && row?.file?.own) {
            if (sure === row.word) { sure = 0; post("/api/app/own-delete", { id: row.file.own.id }).then(r => r.status === 200 && say(`${row.name} is off the list; its file stays.`)); } else { say(`Take ${row.name} off the list? Its file stays where it is. Press delete once more.`); sure = row.word; return; }
        } else if (k.key === "delete" && row?.kind === "model" && row.item?.here) {
            if (sure === row.file.id) { sure = 0; post("/api/app/delete", { file: row.file.id }).then(r => r.status === 200 && say(`${row.file.id} is deleted.`)); } else { say(`Delete ${row.file.id}, ${(row.item.size / 1e9).toFixed(1)} GB? Press delete once more.`); sure = row.file.id; return; }
        }
    }
    /** The keys of the settings over it. */
    function tune(k) {
        const { list, at: n, typed, id } = knobs, item = list[n], set = v => { knobs = { ...knobs, typed: "" }; post("/api/app/settings", { set: { [item.key]: v } }); }, moves = { up: -1, down: 1, "page-up": -8, "page-down": 8 }[k.key];
        if (k.key === "esc") knobs = typed ? { ...knobs, typed: "" } : null;
        else if (moves) knobs = { ...knobs, typed: "", at: Math.max(0, Math.min(list.length - 1, n + moves)) };
        else if (!item) return;
        else if (k.key === "left" || k.key === "right" || (k.text === " " && item.kind === "bool")) set(stepped(state.app, item, id, k.key === "left" ? -1 : 1));
        else if (k.key === "enter") { if (typed && !Number.isFinite(+typed)) say(`${typed} is not a figure.`); else if (typed) set(+typed); else if (item.kind === "bool") set(stepped(state.app, item, id, 1)); }
        else if (k.key === "back") knobs = { ...knobs, typed: typed.slice(0, -1) };
        else if (/^[\d.]+$/.test(k.text ?? "") && item.min != null) knobs = { ...knobs, typed: (typed + k.text).slice(0, 9) };
        else if (k.text === "d") set(item.default === undefined ? null : item.default);
    }
    /** The keys of the chat. */
    function write(k) {
        const scroll = back.chat, page = Math.max(4, show.height - 10);
        if (k.key === "esc") { if (state.busy) post("/api/stop"); else scroll.up = 0; }
        else if (k.key === "ctrl-e") { const all = words(); if (all.length) think(next(all, state.effort)); }
        else if (k.key === "ctrl-o") { whole = !whole; scroll.most = null; }
        else if (k.key === "page-up" || k.key === "page-down") scroll.up = Math.max(0, scroll.up + (k.key === "page-up" ? page : -page));
        else if ((k.key === "up" || k.key === "down") && !box.text) scroll.up = Math.max(0, scroll.up + (k.key === "up" ? 3 : -3)); // the wheel comes as these too
        else if (k.key === "up" || k.key === "down") box.key(k.key === "up" ? "ctrl-p" : "ctrl-n");
        else if (k.key === "enter") {
            if (box.text.endsWith("\\")) { box.key("back"); box.key("newline"); } // a line that ends in \ goes on, as in a shell
            else if (box.text.trim()) { if (state.busy && !box.text.startsWith("/")) say("A reply is being written: esc stops it."); else { const said = box.take(); said.startsWith("/") ? order(said) : send(said); } }
        } else if (k.key) box.key(k.key); else box.put(k.paste ?? k.text);
    }
    function key(k) {
        if (k.key === "ctrl-l") { show.again(); return soon(); }
        if (k.key === "ctrl-c" || k.key === "ctrl-d") {
            if (view === "chat" && state.busy && k.key === "ctrl-c") return void post("/api/stop");
            if (view === "chat" && box.text && k.key === "ctrl-c") { box.take(); return soon(); }
            if (Date.now() - sure < 2000) return quit();
            sure = Date.now();
            return say("Press it again to leave: the engine stops with Keyhole.");
        }
        if (hint) hint = "";
        if (typeof sure === "string" && k.key !== "delete" && !(sure === "stop" && /^x$/i.test(k.text ?? ""))) sure = 0; // another key than the one it asked for
        soon(10);
        if (view === "chat" && questions.key(state, k, box)) return;
        if (k.key === "tab" || k.key === "back-tab") {
            const typed = view === "chat" && /^\/\S*$/.test(box.text) && COMMANDS.find(([name]) => name.startsWith(box.text)), i = SCREENS.findIndex(([name]) => name === view);
            return typed ? box.set(typed[0] + " ") : go(SCREENS[(i + (k.key === "tab" ? 1 : SCREENS.length - 1)) % SCREENS.length][0]);
        }
        if (view === "chat") return write(k);
        if (view === "models") return state.app ? (knobs ? tune(k) : pick(k)) : k.key === "esc" && go("chat");
        if (k.key === "esc") return go("chat");
        if (view === "log") { if (SCROLLS[k.key]) back.log.up = Math.max(0, back.log.up + SCROLLS[k.key] * (k.key.startsWith("page") ? Math.max(1, Math.floor(show.height / 12)) : 3)); else if (k.key === "end") back.log.up = 0; else if (k.key === "home") back.log = { up: Infinity, most: null }; }
        else if ((k.text ?? "").toLowerCase() === "x" && running()) { if (sure === "stop") { sure = 0; post("/api/app/stop"); } else { say("Press x again to stop the engine."); sure = "stop"; } }
    }

    const stop = new AbortController(), hear = keys(key);
    /** An event of the host's. */
    function heard(e) {
        const was = state.status?.ready, phase = state.app?.phase, n = apply(state, e);
        if (e.type === "state") { talk.touch(); if (!known && !e.app) view = "chat"; known = true; } else if (n !== undefined) talk.touch(n);
        if (e.type === "busy" && !e.busy) { show.bell(); show.title("Keyhole"); } else if (e.type === "busy") { show.title("● Keyhole"); before = null; }
        if (!was && state.status?.ready && waiting) { const said = waiting; waiting = ""; unsay(); send(said); }
        if (state.app?.phase === "ended" && phase !== "ended" && state.app.why) say(state.app.why); // once: what is said after it stands until it goes by itself
        soon();
    }
    /** The host's events until it has quit. Node's fetch cuts a stream on which nothing came for five minutes, and on Windows nothing does while no engine runs: then it is asked for
     *  again, and begins with all that there is. An event that fails to be taken is a line of the log, and the next ones may do. */
    async function follow() {
        for (let some = true; some && !stop.signal.aborted;) {
            some = false; // of this stream: one that gives nothing is a host's that has gone
            try { return await listen(host.url, host.token, e => { try { heard(e); } catch (error) { console.error(error); } some = true; }, stop.signal); } catch {}
        }
    }
    follow().finally(over);
    const ticking = setInterval(() => { pace.look(state); if (state.busy || running() || hint || state.app?.models?.some(m => m.job)) soon(); }, 500);
    const spinning = setInterval(() => { if (state.busy || (running() && !state.status?.ready) || (depth && (view === "models" || (view === "chat" && !state.chat.items.length)) && shining(opened))) soon(); }, 90);
    const letters = new StringDecoder("utf8"), fed = chunk => hear.feed(letters.write(chunk)); // a long paste comes in pieces (of 1,024 bytes on Windows), whose borders fall inside letters too
    const sized = () => { show.again(); talk.touch(); back.chat.most = back.log.most = null; soon(); };
    input.setRawMode?.(true); input.on("data", fed); input.resume(); output.on?.("resize", sized);
    show.open(); show.title("Keyhole");
    let leaving = false, given = false;
    function quit() { if (!leaving) { leaving = true; say("Stopping the engine…"); draw(); host.quit(); } }
    /** The terminal given back, once; `ended` hears whether an engine is still to stop, for which the host goes on. */
    function over() {
        if (given) return;
        given = true;
        const runs = running();
        clearInterval(ticking); clearInterval(spinning); clearTimeout(due); stop.abort();
        input.off("data", fed); output.off?.("resize", sized); input.setRawMode?.(false); input.pause?.(); show.close(); ended(runs);
    }
    return { state, key, draw: () => { draw(); return last; }, quit, close: over, view: () => view };
}

/** The app in this terminal, until it is left: its exit status. */
export async function terminal() {
    const cache = path.join(KEYHOLE, "results", "cache"), appLog = path.join(cache, "app.log"), file = path.join(cache, "code.log"), mark = path.join(cache, "app.running"), from = process.cwd();
    if (await appOpen(mark)) { console.error("Keyhole is open already, in its window or another terminal: close it there first, since one engine fits the graphics card."); return 1; }
    fs.mkdirSync(cache, { recursive: true });
    const kept = keepLog(appLog), out = fs.createWriteStream(appLog).on("error", () => {}), write = (...words) => out.write(tilde(format(...words)) + "\n"), own = { log: console.log, error: console.error, warn: console.warn };
    Object.assign(console, { log: write, error: write, warn: write }); // what the host says goes to its log, as the window's does, and not over the picture
    const crashed = lastRun(mark, kept), settings = store(path.join(DATA, "settings.json")), bash = gitBash("");
    let shown = null;
    /** The terminal is the person's again, with its own picture, its cursor and its keys, and what is said goes there; `e`: a failure to say. */
    const back = e => { shown?.close(); Object.assign(console, own); if (e) console.error(tilde(e.stack ?? String(e))); };
    process.on("exit", () => back()); // whatever ends the process, a second signal too
    process.on("unhandledRejection", e => write("a failure nothing caught:", e?.stack ?? e));
    process.on("uncaughtException", e => { // the process ends, as the window's host does (logs.mjs, `steady`): what it was changing may be left half changed
        try { fs.appendFileSync(appLog, tilde(`the app ends on a failure that nothing caught: ${e?.stack ?? e}`) + "\n"); } catch {}
        back(e);
        process.exit(1);
    });
    const host = await start({ engine: `http://127.0.0.1:${settings.get().port}`, ctx: 0, effort: settings.get().effort, log: file, bash, chats: path.join(DATA, "chats"), window: false, pane: false,
        app: { repo: KEYHOLE, bash, settings, fetch: fetched, crashed } }).catch(e => { back(e); return null; });
    if (!host) return 1;
    shown = face(host, { input: process.stdin, output: process.stdout, folder: from, file, ended: runs => { if (runs) own.error("Stopping the engine…"); } }); // up to 25 s where chats are kept on the drive
    for (const sign of SIGNS) process.on(sign, host.quit);
    await host.ended;
    closed(mark); // what the host still says goes to its log too, not into the terminal that is the person's again
    setTimeout(() => process.exit(0), 300).unref(); // a connection kept open for a next call holds the process no longer
    return 0;
}
