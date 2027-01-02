// A question the model's work waits on: may it run this command, write this file, read there; or one of its own, with answers to pick. As on the page (web/ui/question.js), nothing is allowed
// before its whole subject has been on the screen (a command, an address, a file's or folder's path; what a write would put in the file stands below it), and no key counts in the first half second, so that one already on its way answers nothing.
import { change } from "./items.mjs";
import { code } from "./prose.mjs";
import { clean, lines, wrap } from "./text.mjs";

const WAIT = 500;
function about(item) {
    const { kind, key, session, real, path, secret, server, tool, text } = item.ask, a = item.input ?? {};
    if (kind === "command") return { title: "Run this command?", subject: n => code(a.command ?? "", "sh", n), more: "this exact command for the session" };
    if (kind === "site") return { title: `${{ Look: "Show the model a page of", Show: "Show a page of" }[item.name] ?? "Read from"} ${key}?`, subject: n => wrap([[clean(a.url ?? a.path ?? a.file_path), ""]], n, { exact: true }), more: `${key} for the session` };
    if (kind === "read") return { title: secret ? "Read this? By its name, it may hold passwords or keys" : session || path ? "Read this, outside the working folder?" : "Read this?",
        subject: n => lines([[clean(path ? path + (real ? `\n(through a link: ${real})` : "") : (item.name === "Read" ? a.file_path ?? a.path : a.path) ?? key), ""]]).flatMap(l => wrap(l, n, { exact: true })), more: secret ? "this file for the session" : `reading in ${key} for the session` };
    if (kind === "tool") return { title: `Call ${tool}, a tool of the MCP server ${server}?`, subject: n => lines([[clean(text), ""]]).flatMap(l => wrap(l, n, { exact: true })), more: "this exact call for the session" };
    const file = clean(a.file_path ?? a.path), what = n => (item.name === "Edit" ? change({ line: 1, old: String(a.old_string ?? ""), new: String(a.new_string ?? "") }, file, n) : code(a.content ?? "", file, n));
    return session ? { title: "Let the model create and change files in this folder?", subject: n => wrap([[clean(key), ""]], n, { exact: true }), besides: n => [[], [[file.toLowerCase().startsWith(clean(key).toLowerCase()) ? file.slice(clean(key).length).replace(/^[\\/]/, "") : file, "bold"]], ...what(n)], more: "every file in it for the session" } : { title: "Write this file?", subject: n => wrap([[file, ""]], n, { exact: true }), besides: n => [[], ...what(n)], more: "" };
}

/** The questions, one at a time: the first call that asks. `post(route, body)` answers. */
export function asks(post, again) {
    let of = "", since = 0, top = 0, seen = false, reach = 0, picked = new Set();
    const now = state => state.chat.items.find(i => i.state === "asking" && i.ask);
    const answer = (item, choice) => post("/api/answer", { id: item.id, choice });
    /** Another question than the last one stands now, whether it is drawn or a key comes first: nobody has seen it, and its half second begins. */
    const meet = (state, item) => { const id = `${state.chat.id} ${item.id}`; if (of !== id) { [of, since, top, reach, seen, picked] = [id, Date.now(), 0, 0, false, new Set()]; setTimeout(again, WAIT + 20); } };
    return {
        of: now,
        /** What its frame holds: a `title`, a line `right` of it, and the `body`, at most `high` lines of `n` columns, the last of them its keys. */
        draw(state, n, high) {
            const item = now(state);
            meet(state, item);
            const live = Date.now() - since >= WAIT, key = (k, words, on = true) => [[` ${k} `, on && live ? "filled" : "faint"], [` ${words}   `, on && live ? "" : "faint"]];
            if (item.ask.kind === "choose") {
                const { question, options = [], multiple } = item.ask;
                return { title: "The model asks", body: [...wrap([[clean(question), "bold"]], n), ...options.flatMap((o, i) => wrap([[` ${i + 1} `, live ? "filled" : "faint"], [multiple ? (picked.has(i) ? " [x] " : " [ ] ") : " ", "teal"], [clean(o), ""]], n, { hang: [["    ", ""]] })),
                    [...(multiple ? key("enter", "send what is picked", picked.size > 0) : []), ...key("esc", "skip"), ["or type your own answer", "dim"]]] };
            }
            const { title, subject, besides, more } = about(item), must = subject(n), all = besides ? [...must, ...besides(n)] : must, room = Math.max(1, high - 1 - (item.ask.why ? 1 : 0));
            reach = Math.max(0, all.length - room);
            top = Math.min(top, reach);
            if (top + room >= must.length) seen = true;
            return { title, right: reach ? [[`${top + 1} to ${Math.min(all.length, top + room)} of ${all.length} lines`, "dim"]] : null, body: [...all.slice(top, top + room),
                ...(item.ask.why ? [[[clean(item.ask.why), "dim"]]] : []),
                [...key("y", "yes, once", seen), ...(item.ask.session && more ? key("a", `always: ${more}`, seen) : []), ...key("n", "no"), ...(seen ? [] : [["↓ shows the rest first", "warn"]])]] };
        },
        /** A key pressed while it stands; true where it took it. */
        key(state, k, box) {
            const item = now(state);
            if (!item) return false;
            meet(state, item);
            const live = Date.now() - since >= WAIT;
            if (["up", "down", "page-up", "page-down"].includes(k.key) && item.ask.kind !== "choose") { top = Math.max(0, Math.min(reach, top + { up: -1, down: 1, "page-up": -10, "page-down": 10 }[k.key])); return true; }
            if (k.key === "esc") { if (live) answer(item, "deny"); return true; }
            if (item.ask.kind === "choose") {
                const i = box.text ? -1 : "123456789".indexOf(k.text ?? " "), option = item.ask.options?.[i], send = text => post("/api/choose", { id: item.id, text });
                if (option !== undefined && live) { if (item.ask.multiple) picked.has(i) ? picked.delete(i) : picked.add(i); else send(option); return true; }
                if (k.key === "enter" && live) { if (box.text.trim()) send(box.take().trim()); else if (picked.size) send([...picked].sort().map(p => item.ask.options[p]).join("; ")); return true; }
                return false;
            }
            const choice = { y: "once", a: item.ask.session ? "session" : null, n: "deny" }[(k.text ?? "").toLowerCase()];
            if (choice && live && (seen || choice === "deny")) answer(item, choice);
            return !["ctrl-c", "ctrl-o", "tab", "back-tab"].includes(k.key); // nothing typed here goes into a message; the other screens stay a Tab away
        },
    };
}
