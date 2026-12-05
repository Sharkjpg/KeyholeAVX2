// The right bar: the engine, by its own figures (the log's lines, which the host reads, and the app's state), in the
// order they are looked at: now (the state, the speed, the head's passes and kept drafts); what runs, a fact a line;
// the context window; the memory the engine holds of VRAM and RAM, with where the model's experts sit; where the last
// replies' picks came from; the session; and this PC's parts. What a load tells is there from the load on, before any
// reply. It moves by itself and takes no focus. A switch on top shows, in its place, the files this conversation wrote,
// edited and read (files-list.js); while the preview pane is open the bar folds to a strip (strip.js), which brings it
// back over the pane on either tab.
import { engineState, memory, pcParts } from "../facts.js";
import * as F from "../figures.js";
import { el, fill, number } from "./dom.js";
import { drawFiles, filesBox } from "./files-list.js";
import { memoryRows, memorySource, partsList } from "./memory.js";
import { page, redraw } from "./page.js";
import { drawStrip } from "./strip.js";
import { running } from "./top.js";

// The switch: Engine (with its lamp) and Files (with how many files the conversation changed), as tabs; the arrow keys
// go from one to the other. The choice is kept for the next time.
const engineBox = el("div", { class: "side-engine", role: "tabpanel", id: "side-engine", "aria-labelledby": "side-tab-engine", tabIndex: -1 });
const tabLamp = el("span", { class: "lamp", "aria-hidden": "true" }), badge = el("span", { class: "num side-badge" });
const tab = (name, ...words) => el("button", { type: "button", role: "tab", id: `side-tab-${name}`, class: "side-tab", "aria-controls": `side-${name}`, onclick: () => choose(name, true),
    onkeydown: e => { if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) { e.preventDefault(); choose(name === "engine" ? "files" : "engine", true); } } }, words);
const tabs = { engine: tab("engine", tabLamp, "Engine"), files: tab("files", "Files", badge) };
export const side = el("aside", { class: "side", "aria-label": "The engine and the files" },
    el("div", { class: "side-switch", role: "tablist", "aria-label": "The side bar shows" }, tabs.engine, tabs.files), engineBox, filesBox);
let which = (() => { try { return localStorage.getItem("keyhole.side.tab") === "files" ? "files" : "engine"; } catch { return "engine"; } })();
function choose(name, focus) {
    which = name;
    try { localStorage.setItem("keyhole.side.tab", name); } catch {}
    drawSide();
    if (focus) tabs[name].focus();
}
/** The side bar over the preview pane, on one tab; again on the same tab, folded back to the strip. */
redraw.showSide = name => {
    const bars = document.body.classList;
    if (bars.contains("show-side") && which === name) return bars.remove("show-side");
    choose(name);
    bars.add("show-side");
    (name === "files" ? filesBox : engineBox).focus({ preventScroll: true });
};
function drawSwitch() {
    for (const [name, t] of Object.entries(tabs)) { t.setAttribute("aria-selected", String(name === which)); t.tabIndex = name === which ? 0 : -1; }
    engineBox.hidden = which !== "engine";
    filesBox.hidden = which !== "files";
    const st = page.state, n = st.files?.changed.length ?? 0, idle = st.app && ["idle", "ended", "stopping"].includes(st.app.phase);
    tabLamp.className = "lamp " + (idle ? (st.app.phase === "ended" ? "stop" : "idle") : engineState(st).shape);
    badge.textContent = n ? String(n) : "";
    tabs.files.setAttribute("aria-label", n ? `Files, ${n} changed` : "Files");
    drawStrip();
    if (which === "files") drawFiles();
}
const pct = (x, digits = 0) => `${(100 * x).toFixed(digits)}%`;
const k = n => (n >= 1024 ? `${Math.round(n / 1024)}k` : number(n));

const section = (title, aside, ...body) => el("section", { class: "panel" }, el("div", { class: "panel-head" }, el("h2", {}, title), aside && el("span", { class: "panel-aside" }, aside)), body);
const legend = (cls, words) => el("span", {}, el("i", { class: "key " + cls, "aria-hidden": "true" }), words);
/** A bar of parts on one scale: each [class, share 0..1]. */
const bar = (parts, label) => el("div", { class: "bar", role: "img", "aria-label": label }, parts.filter(([, x]) => x > 0).map(([cls, x]) => el("i", { class: cls, style: `width: ${Math.min(100, 100 * x).toFixed(2)}%` })));

/** A line through the last requests' speeds, on its own scale. */
function spark(rates) {
    if (rates.length < 2) return el("div", { class: "spark none" });
    const lo = Math.min(...rates), hi = Math.max(...rates), span = Math.max(hi - lo, 1);
    const points = rates.map((r, i) => `${((240 * i) / (rates.length - 1)).toFixed(1)},${(32 - (30 * (r - lo)) / span).toFixed(1)}`).join(" ");
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    for (const [name, value] of Object.entries({ viewBox: "0 0 240 34", preserveAspectRatio: "none", class: "spark", role: "img", "aria-label": `The last ${rates.length} replies' speeds, from ${lo.toFixed(0)} to ${hi.toFixed(0)} tokens a second` })) svg.setAttribute(name, value);
    const line = svg.appendChild(document.createElementNS("http://www.w3.org/2000/svg", "polyline"));
    line.setAttribute("points", points);
    return svg;
}

/** The context window: how much of it the conversation holds now, on a bar that warms as it fills (past three
 *  quarters the engine sheds old steps or the app summarises, past nine tenths a reply has little room). */
function meter(used, room) {
    const share = Math.min(1, used / room), level = share >= 0.9 ? "full" : share >= 0.75 ? "high" : "";
    return section("Context", `${Math.round(100 * share)}%`,
        el("div", { class: "bar meter " + level, role: "meter", "aria-valuemin": "0", "aria-valuemax": String(room), "aria-valuenow": String(used), "aria-label": "The context window held" },
            el("i", { class: "used", style: `width: ${(100 * share).toFixed(2)}%` })),
        el("div", { class: "legend" }, el("span", {}, el("b", { class: "num" }, number(used)), ` of ${number(room)} tokens`), el("span", { class: "faint" }, `${number(Math.max(0, room - used))} left`)));
}

/** Nothing runs: what to do, and this PC in a line. */
function idle(app) {
    const lines = app.checks?.lines, bad = lines?.filter(l => l.ok === false) ?? [];
    return [section("Engine", null, el("div", { class: "card" }, el("p", { class: "card-title" }, app.phase === "ended" ? "The engine stopped by itself" : "No engine running"),
        app.phase === "ended" && app.why && el("p", { class: "said-words" }, app.why),
        el("p", { class: "muted" }, app.phase === "ended" ? "Its log's last word is above; start it again when you like." : "Start it to chat or to serve Claude Code. The model loads in about half a minute."),
        el("button", { type: "button", class: "btn primary", onclick: () => redraw.go("engine") }, app.phase === "ended" ? "Start again" : "Start the engine"))),
        lines && section("This PC", `${lines.length - bad.length} of ${lines.length} fine`, bad.length ? el("ul", { class: "plain" }, bad.map(l => el("li", { class: "bad-line" }, el("b", {}, l.what), ": ", l.says)))
            : el("p", { class: "muted" }, "Everything Keyhole needs is here."))];
}

let idleFor = ""; // what the card of an engine not running was drawn from: it has a button, which keeps its focus while that holds
export function drawSide() {
    const st = page.state, s = st.status, c = s.counts ?? {}, app = st.app, load = app?.load ?? s.load;
    // With no engine running the Start page has the room: the bar folds away, and a stop says so in the top bar. On the
    // Engine screen it folds away too: the screen shows all it says, larger.
    // With no engine running the bar stays beside the chat, for its Files and the Engine tab's word on starting one; over the
    // app's other screens (the Start page among them) it folds away, as over the Engine screen always.
    const off = !!app && ["idle", "ended"].includes(app.phase), screen = !!app && (redraw.shown?.() === "engine" || (off && !!redraw.shown?.()));
    document.body.classList.toggle("no-side", screen);
    drawSwitch();
    if (off) {
        const key = JSON.stringify([app.phase, app.why, app.checks?.lines]);
        if (key !== idleFor) { // drawn again (a look at this PC has ended): the card's button keeps the focus it had
            const had = engineBox.contains(document.activeElement);
            idleFor = key;
            fill(engineBox, idle(app));
            if (had) engineBox.querySelector(".btn.primary")?.focus();
        }
        return;
    }
    idleFor = "";
    if (screen || which !== "engine") return;
    const { what, shape } = engineState(st), words = running(st), loading = app && ["waiting", "starting", "loading"].includes(app.phase), mode = app?.ran?.mode;
    const since = loading ? Math.round((Date.now() - app.since) / 1000) : 0;
    // The file's type: for a start the app made, from the catalog's name of the file (the mode's word alone named every
    // unsloth file Q8_0); for an engine started from a terminal, the type its log's name of the file ends with.
    const quant = F.typeOf(F.startOf(app, mode)) || (/\((IQ4_NL|Q8_0|MXFP4|Q4_K_M)\)/.exec(s.model ?? "")?.[1] ?? "");
    const head = c.head ? c.head.replace(/^on, up to (\d+) drafts a pass$/, "on, $1 drafts") : app?.ran && /^qwen(-exact)?$|^qwen4-35b/.test(mode) ? "starting" : "";
    const state = el("span", { class: "panel-state" }, el("span", { class: "lamp " + shape }), loading ? `loading, ${since} s` : load && what === "Ready" ? `ready, loaded in ${load.seconds.toFixed(1)} s` : what.toLowerCase());
    const writing = s.state === "Writing", rate = writing ? parseFloat(s.speed) : c.rate;
    const turn = st.turn, inReply = turn?.written ?? c.wrote;
    const tiers = s.tiers, held = memory(st), parts = pcParts(st);
    // Before the first reply, the speed the records give this mode (figures.js), in place of a figure of this session's.
    const expect = !rate && !c.requests && !(inReply > 0) && F.MODES[mode]?.tps;
    const b = text => el("b", { class: "num" }, text);
    // What runs, a fact a line: no chips that wrap.
    const facts = [["Model", words[0] ?? "Starting"], ["Mode", F.startOf(st.app, mode)?.mode ?? F.MODES[mode]?.name ?? mode ?? (c.exact ? "Exact" : s.ready ? "Never waits" : "")],
        ["File", [quant, c.lora && `LoRA ${c.lora}`].filter(Boolean).join(", ")], ["Head", head], ["Context", s.room ? `${k(s.room)}, effort ${st.effort}` : ""],
        ["Vision", s.ready ? (s.sees ? "on" : "off") : ""]].filter(([, value]) => value);
    fill(engineBox,
        // Now: the state, the speed big (the reply being written, else the last), the line through the last replies' speeds.
        el("section", { class: "panel now" }, state,
            el("div", { class: "speed" }, el("span", { class: "big num" }, rate ? rate.toFixed(1) : "–"), el("span", { class: "muted" }, writing ? "tok/s, writing" : rate ? "tok/s, last reply" : "tok/s"), spark(c.rates ?? [])),
            el("div", { class: "facts-line" },
                expect && el("span", { class: "faint" }, `no reply yet; this mode: ${expect}`),
                c.pass?.perPass && el("span", {}, b(c.pass.perPass.toFixed(1)), " tokens a pass"),
                c.pass?.kept != null && el("span", {}, b(pct(c.pass.kept)), " drafts kept"),
                inReply > 0 && el("span", {}, b(number(inReply)), st.busy ? " in this reply" : " in the last reply"),
                s.state === "Reading" && s.speed && el("span", {}, b(number(Math.round(parseFloat(s.speed)))), " tok/s reading the prompt"))),
        el("dl", { class: "running-list", "aria-label": "What runs" }, facts.map(([name, value]) => el("div", { title: name === "Mode" && mode ? mode : null }, el("dt", {}, name), el("dd", {}, value)))),
        s.room && meter(s.used ?? 0, s.room),
        held && section("Memory", memorySource(held), memoryRows(held)),
        tiers && section("Picks, last replies", c.stood != null ? `stood in ${c.stood.toFixed(1)}%` : null,
            bar([["vram", tiers[0] / 100], ["ram", tiers[1] / 100], ["ssd", tiers[2] / 100]], `Picks: VRAM ${tiers[0]}%, RAM ${tiers[1]}%, the drive ${tiers[2]}%`),
            el("div", { class: "legend" }, legend("vram", `VRAM ${tiers[0]}%`), legend("ram", `RAM ${tiers[1]}%`), legend("ssd", `drive ${tiers[2]}%`))),
        c.requests > 0 && section("This session", null, el("div", { class: "facts-line" },
            el("span", {}, b(number(c.requests)), c.requests === 1 ? " request" : " requests"), el("span", {}, b(k(c.written)), " tokens written"),
            c.session && el("span", {}, b(c.session.toFixed(1)), " tok/s", c.peakWrite ? [", at best ", b(c.peakWrite.toFixed(1))] : ""),
            c.read && el("span", {}, b(number(Math.round(c.read))), " tok/s reading", c.peakRead ? [", at best ", b(number(Math.round(c.peakRead)))] : ""))),
        parts.length > 0 && section("This PC", null, partsList(parts)),
        s.note && el("p", { class: "notice bad" }, el("b", {}, "The log says: "), el("span", { class: "said-words" }, s.note)));
}
redraw.side = drawSide; // the screens' router folds the bar away at once when the Engine screen is shown
