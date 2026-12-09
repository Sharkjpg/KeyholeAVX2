// The top bar: the mark and the name; what runs (the model, its mode's word, the effort, the context), which opens the
// Engine screen; Claude Code on the same engine, where this PC has it; and the engine's state with its lamp and, while
// it reads a prompt or writes, its speed. On its left, the button that folds both side bars, the left to its signs and
// the right to a strip, as the preview pane folds them (styles/pane.css), kept for the next time. In a narrow window, the
// buttons that bring back the left bar (the conversations) and the right one (the engine).
import { engineState } from "../facts.js";
import * as F from "../figures.js";
import { el, fill, sign } from "./dom.js";
import { page, post, redraw } from "./page.js";

const chip = el("button", { type: "button", class: "running-chip", title: "The engine: what runs, and the choices of its start", onclick: () => redraw.go("engine") });
const claudeWords = el("span", { class: "claude-words" });
const claude = el("button", { type: "button", class: "btn small claude", hidden: true,
    onclick: async () => { const answer = await post("/api/app/claude"); if (answer.status !== 200) { page.hint = `Claude Code was not opened: ${answer.error}.`; redraw.composer(); } } },
    sign("terminal", 14), claudeWords);
// The state is a polite live region: a screen reader says its word as it changes. The speed beside it changes twice a
// second while the engine reads or writes, so it is kept out of what is said (the side bar has it as a figure).
const lamp = el("span", { class: "lamp" }), word = el("span", { class: "state" }), rate = el("span", { class: "rate", "aria-hidden": "true" });
const state = el("div", { class: "top-state", role: "status" }, lamp, word, rate);
const kept = (() => { try { return localStorage.getItem("keyhole.folded") === "1"; } catch { return false; } })();
document.body.classList.toggle("folded", kept);
const fold = el("button", { type: "button", class: "icon-btn fold", onclick: () => {
    const now = !document.body.classList.contains("folded");
    document.body.classList.toggle("folded", now);
    document.body.classList.remove("show-side", "show-rail"); // a bar brought over the chat goes with the change
    try { localStorage.setItem("keyhole.folded", now ? "1" : "0"); } catch {}
    drawTop();
} }, sign("fold"));
export const top = el("header", { class: "top" },
    el("button", { type: "button", class: "icon-btn menu", "aria-label": "Show or hide the conversations", onclick: () => document.body.classList.toggle("show-rail") }, sign("rail")),
    fold,
    el("div", { class: "brand" }, sign("keyhole", 18), "Keyhole"),
    chip, el("div", { class: "grow" }), claude, state,
    el("button", { type: "button", class: "icon-btn side-toggle", "aria-label": "Show or hide the engine's panel", onclick: () => document.body.classList.toggle("show-side") }, sign("side")));

const k = n => (n % 1024 ? n.toLocaleString("en-US") : `${n / 1024}k`);

/** What runs, in a few words: the model, the mode's word, the effort and the context, from the app's start or the log. */
export function running(st) {
    const ran = st.app?.ran, c = st.status.counts ?? {};
    const named = F.startOf(st.app, ran?.mode);
    if (ran) return [named?.file ?? F.MODEL(ran.mode), named?.mode ?? ran.mode, st.effort, k(ran.context)];
    if (st.status.model) return [st.status.model, c.exact ? "exact" : "never waits", st.effort, st.status.room && k(st.status.room)].filter(Boolean);
    return [];
}

export function drawTop() {
    const st = page.state, { what, shape, now } = engineState(st), idle = st.app && ["idle", "ended", "stopping"].includes(st.app.phase);
    // The fold: pressed while the bars are folded; while the preview pane is open they are folded by it, and it waits.
    const bars = document.body.classList, pane = bars.contains("pane-open") && !bars.contains("on-screen"), folded = bars.contains("folded");
    fold.setAttribute("aria-pressed", String(folded || pane));
    fold.disabled = pane;
    fold.setAttribute("aria-label", folded ? "Unfold the side bars" : "Fold the side bars");
    fold.title = pane ? "The side bars are folded while the preview pane is open" : folded ? "Unfold the side bars" : "Fold the side bars to their signs";
    const words = running(st);
    fill(chip, words.length && !idle ? words.flatMap((w, i) => [i > 0 && el("span", { class: "dot", "aria-hidden": "true" }, "·"), w]) : "No engine running");
    lamp.className = "lamp " + (idle ? (st.app.phase === "ended" ? "stop" : "idle") : shape);
    word.textContent = idle ? (st.app.phase === "ended" ? "Stopped by itself" : st.app.phase === "stopping" ? "Stopping" : "Not running") : what;
    const speed = ["Reading", "Writing"].includes(st.status.state) ? /^[\d.]+/.exec(st.status.speed ?? "")?.[0] : "";
    rate.textContent = speed ? `${speed} tok/s` : "";
    state.title = `${word.textContent}${now ? `: ${now}` : ""}`;
    // Claude Code: a terminal of its own, in the working folder, on this engine, once the engine is ready.
    const found = st.app?.claude ?? {}, ready = st.app?.phase === "ready";
    claude.hidden = !found.found;
    claude.disabled = !ready || st.busy || !!found.open;
    claudeWords.textContent = found.open ? "Claude Code is open" : "Open in Claude Code";
    claude.setAttribute("aria-label", claudeWords.textContent); // its name, also where a narrow window shows its sign alone
    claude.title = found.open ? "Claude Code is open in its terminal" : !ready ? "When the engine is ready" : "Claude Code in a terminal of its own, in the working folder, on this engine";
}
redraw.top = drawTop; // the preview pane and the screens change what the fold can do
