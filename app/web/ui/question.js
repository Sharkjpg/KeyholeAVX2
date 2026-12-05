// The question a call waits on. The subject is shown whole before any button that allows it can be pressed; no
// button has the focus, and no key typed elsewhere presses one.
import { base, el, exact, number } from "./dom.js";
import { page, post, redraw } from "./page.js";

// A question is known by its conversation and its call's id: the engine numbers its calls anew at each start, so the
// same id in another conversation is another question, whose subject has not been shown and whose buttons wait.
const shown = new Set(); // the questions whose subject has been shown whole
const asked = new Map(); // when each question came to the page

export function question(item) {
    const state = page.state, { kind, key, session } = item.ask, a = item.input ?? {}, id = `${state.chat.id} ${item.id}`;
    const wide = !session && state.wide; // in a wide folder each read and write is asked, with no answer for the session
    const [title, subject, once, forSession] = {
        command: ["Run this command?", a.command, "Run once", "Allow this exact command for the session"],
        site: ["Read from this site?", a.url, "Read once", `Allow ${key} for the session`],
        read: [session ? "Read this, outside the working folder?" : "Read this?", (item.name === "Read" ? a.file_path ?? a.path : a.path) ?? key, "Read once", `Allow reading in ${base(key)} for the session`],
        write: session ? ["Let the model create and change files in this folder?", key, "Only this file", "Allow for the session"] : ["Write this file?", a.file_path ?? a.path, "Write once", ""],
        tool: [`Call ${item.ask.tool}, a tool of the MCP server ${item.ask.server}, with these arguments?`, item.ask.text, "Call once", "Allow this exact call for the session"],
    }[kind];
    const text = String(subject ?? ""), long = text.split("\n").length > 12 || text.length > 1200, whole = !long || shown.has(id);
    const answer = choice => () => post("/api/answer", { id: item.id, choice });
    const again = () => state.chat.items.includes(item) && redraw.place(state.chat.items.indexOf(item));
    // The buttons come alive half a second after the question appears: a click that was on its way to something
    // else cannot answer it. And "Allow everything" takes a second click, as deleting a conversation does.
    const fresh = !asked.has(id);
    if (fresh) asked.set(id, Date.now());
    const live = Date.now() - asked.get(id) >= 500;
    if (!live) setTimeout(again, 510 - (Date.now() - asked.get(id)));
    const twice = choice => e => {
        if (e.target.dataset.sure) return answer(choice)();
        [e.target.dataset.sure, e.target.textContent] = ["1", "Stop all questions?"];
        setTimeout(() => { delete e.target.dataset.sure; e.target.textContent = "Allow everything"; }, 3000);
    };
    const button = (label, choice, more = "") => el("button", { type: "button", class: "btn small " + more, disabled: !live || (!whole && choice !== "deny"), onclick: choice === "all" ? twice(choice) : answer(choice) }, label);
    return el("div", { class: "ask" + (fresh ? " arrived" : ""), role: "group", "aria-label": title },
        el("p", { class: "ask-title" }, title),
        el("pre", { class: "exact" + (whole ? "" : " clipped") }, exact(text)),
        !whole && el("button", { type: "button", class: "btn small", onclick: () => { shown.add(id); again(); } }, `Show all ${number(text.split("\n").length)} lines before you answer`),
        wide && el("p", { class: "ask-why" }, `The working folder is wide (${state.wide}), so each read and write is asked.`),
        // In the order of their safety: the one call, Deny beside it, the session's; everything apart, at the end.
        el("div", { class: "ask-buttons" },
            button(once, "once", "primary"),
            button("Deny", "deny", "deny"),
            session && button(forSession, "session"),
            kind !== "write" && button("Allow everything", "all", "risky apart")),
        kind === "command" && el("p", { class: "ask-why" }, "“For the session” allows this exact text again, whatever the files it runs hold by then. “Allow everything” stops all questions: a command can do anything you can do on this PC."),
        kind === "tool" && el("p", { class: "ask-why" }, "“For the session” allows this tool again with these exact arguments. The server's tool does whatever the server does with them, on this PC and beyond it. “Allow everything” stops all questions, also those before commands."),
        kind !== "command" && kind !== "write" && kind !== "tool" && el("p", { class: "ask-why" }, "“Allow everything” stops all questions, also those before commands."));
}
