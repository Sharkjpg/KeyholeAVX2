// The page of Keyhole's app: what the host holds, shown, and the person's words and answers sent back. It is this
// repository's own code and loads nothing else. The parts are in ui/ (the frame, the conversation, the message box,
// the engine's panel) and screens/ (the engine, the models, the settings); this file starts them and hands them the
// host's events.
import { apply, call, listen } from "./state.js";
import { drawAgain } from "./ui/again.js";
import { composer, drawComposer, focusBox } from "./ui/composer.js";
import { el } from "./ui/dom.js";
import { forget, jobWords, running, seconds } from "./ui/items.js";
import { drawLine, soon } from "./ui/line.js";
import { change, chatHead, drawHead, drawLog, log, place, runningRows, strips, trim } from "./ui/log.js";
import { divider, heard, live, pane, unsaved } from "./pane/pane.js";
import { page, post, redraw } from "./ui/page.js";
import { underWay } from "./screens/benchmark-view.js";
import { drawRail, rail } from "./ui/rail.js";
import { drawScreens, screen } from "./ui/screens.js";
import { drawSide, side } from "./ui/side.js";
import { strip } from "./ui/strip.js";
import { drawTop, top } from "./ui/top.js";
import { viewer } from "./ui/viewer.js";

// The token: the host gives it to the first page that asks after its start, and to no other. It is kept for this
// window's reloads, and it is in no address. A page that comes second has no key and says so.
try { page.token = sessionStorage.getItem("keyhole") ?? ""; } catch {}
if (!page.token) {
    const claimed = await call("", "", "/api/claim").catch(() => ({}));
    page.token = claimed.token ?? "";
    page.gone = page.token ? "" : claimed.status === 403 ? "This window's key was already taken. Close it and open Keyhole again." : "Keyhole's host does not answer. Close this window and open Keyhole again.";
    try { sessionStorage.setItem("keyhole", page.token); } catch {}
}

const said = el("div", { class: "said", "aria-live": "polite" });
// The frame: the left bar, the middle, and the right bar; with the preview pane open (pane/pane.js), the divider and the
// pane between the middle and the right bar, which then folds to its strip.
document.body.append(top, el("div", { class: "frame" }, rail, el("main", { class: "main" }, chatHead, strips, log, composer, screen), divider, pane, side, strip), said, viewer);
redraw.rail = drawRail;
redraw.focus = focusBox;

// The host's events. A reply's text comes many times a second: what it touched is brought up to date once a frame,
// a block that only grew in place, the line of a turn's end put under its node, anything else by a new node for that
// item. The bars and the screens are drawn again for every event but those of the conversation's items.
const touched = new Map();
function flush() {
    const now = [...touched];
    touched.clear(); // first: with an item left in it no frame is asked for again, and nothing more would be drawn
    change(() => { trim(); for (const [n, how] of now) place(n, how); drawAgain(); });
    live(); // a file the model writes, shown in the pane as it comes
    drawTop(); // the engine's word follows the conversation's items too: a question, a note on making room
}
/** An item to draw again at the next frame; `how` it changed: "grew" (its text), "job" (how its background job stands), "end" (the line of its
 *  turn's end came) or "whole" (anything else), gathered until then (log.js, `place`). */
const touch = (n, how) => {
    if (!touched.size) requestAnimationFrame(flush);
    touched.set(n, (touched.get(n) ?? new Set()).add(how));
};
function on(e) {
    // The hardware's loads and the engine's memory, twice a second while the engine runs (app.mjs): into the app's view,
    // for the panels alone.
    if (e.type === "hw") { apply(page.state, e); drawScreens(); drawSide(); return; }
    // The engine's last log lines (app.mjs): sent alone instead of the app's whole state.
    if (e.type === "tail") { apply(page.state, e); drawScreens(); return; }
    // How far a measurement's run is, ten times a second (app/bench.mjs): the Benchmark tab takes it with its next step.
    if (e.type === "bench") { apply(page.state, e); return; }
    const st = page.state, n = apply(st, e), asking = e.type === "patch" && e.patch.state === "asking";
    heard(e); // the preview pane: files changed, a call ended, another conversation
    if (e.type === "state") { drawHead(); drawRail(); drawLog(); drawComposer(); redraw.marks?.(); if (document.activeElement === document.body) focusBox(); }
    else if (n !== undefined) {
        if (e.type === "patch" && e.patch.state) e.patch.state === "running" ? running.set(st.chat.items[n].id, Date.now()) : running.delete(st.chat.items[n].id); // a call's start, kept while it runs
        if (e.type === "again") forget(n);
        const only = e.type === "patch" ? Object.keys(e.patch).join() : "";
        touch(n, e.type === "delta" ? "grew" : ["end", "job"].includes(only) ? only : "whole");
        if (asking) said.textContent = "The model asks for your permission.";
        return soon();
    } else if (e.type === "busy") {
        drawRail(); drawComposer();
        if (!e.busy) {
            said.textContent = "The reply has ended.";
            // A thinking that a stop or a failure cut off has no time of its own: it said "Thinking…" while the turn ran.
            st.chat.items.forEach((item, i) => item.t === "think" && item.ms == null && touch(i, "whole"));
        }
    }
    else if (e.type === "status") { redraw.blank(); drawComposer(); }
    else if (e.type === "chats") { drawRail(); drawHead(); }
    else if (e.type !== "turn" && e.type !== "last") { drawHead(); drawRail(); drawComposer(); } // allow, app
    if (e.type !== "turn" && !touched.size) drawAgain(); // items yet to be drawn: with them, at the next frame
    drawTop();
    drawScreens(); // before the right bar, which folds away over a screen: the first state chooses the screen the window opens on
    drawSide();
    soon();
}
drawTop(); drawHead(); drawRail(); drawLog(); drawComposer(); drawSide(); drawLine();
focusBox();

// Once a second: the seconds of a model that is loading and of each command that runs. Four times a second while a
// turn runs: its seconds in the status line, so that they step evenly. Of a measurement the top bar says the speed on
// every screen, and no event draws that. With none of these the bars and the screens are drawn by their events alone.
setInterval(() => {
    const st = page.state, rows = runningRows(), jobs = document.querySelectorAll(".tool.job-live");
    const loading = st.app && ["waiting", "starting", "loading"].includes(st.app.phase);
    if (!loading && !st.busy && !rows.length && !jobs.length && !underWay(st.app?.bench?.job)) return;
    drawTop();
    drawScreens();
    drawSide();
    for (const node of rows) node.querySelector(".went").textContent = seconds({ id: node.dataset.id });
    for (const node of jobs) { const job = st.chat.items.find(i => i.id === node.dataset.id)?.job; if (job) node.querySelector(".went").textContent = jobWords(job); } // a background job's seconds
}, 1000);
setInterval(() => page.state.busy && drawLine(), 250);
// Esc stops a reply; a question is answered by its buttons alone. An Esc that closes a picture shown whole, or that
// ends the typing of a character through the system's input method, is that alone.
document.addEventListener("keydown", e => { if (e.key === "Escape" && page.state.busy && !viewer.open && !e.isComposing && !e.defaultPrevented) post("/api/stop"); });

// Closing the window with an edit of a file not saved (pane/code.js) asks first. A browser's window (the Edge window) asks
// in its own words, at the page's beforeunload. Keyhole.exe's window asks the page itself when its close button is pressed
// (`keyholeClosing`, app/native/src/window.rs): the window is told to wait while the pane asks the person (save, drop, keep
// editing; host/shell.mjs, `{"closing": "asking"}`), and to close once the page lets it (`{"close": true}`).
addEventListener("beforeunload", e => { if (unsaved()) { e.preventDefault(); e.returnValue = ""; } });
window.keyholeClosing = async () => {
    if (unsaved()) post("/api/close", { asking: true });
    if (await redraw.mayLeave?.() ?? true) post("/api/close");
};

// An event the page fails to draw is said in its console, and the stream goes on: the next one may draw.
const taken = e => { try { on(e); } catch (error) { console.error(error); } };
if (page.token) listen("", page.token, taken).catch(() => {}).then(() => {
    page.gone = "The connection to Keyhole is gone: its host has ended. Close this window and open Keyhole again: its Start page then offers the log of what happened.";
    // Nothing is known of the engine any more, and no screen of the app's could do anything: the chat comes back, where the line above is in view.
    Object.assign(page.state, { busy: false });
    Object.assign(page.state.status, { ready: false, ended: true, state: "No connection", now: "", speed: "" });
    drawHead(); drawComposer(); drawLine(); redraw.blank();
    redraw.go("");
});
