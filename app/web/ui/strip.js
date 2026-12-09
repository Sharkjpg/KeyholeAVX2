// The side bar folded to a strip while the preview pane is open, or the top bar's fold holds it folded: the engine's lamp with its speed (the prompt being read,
// the reply being written, else the last reply's), and the
// Files with how many this conversation changed. Each brings the side bar back over the pane or the chat on its own tab (side.js); a
// click outside it, or Esc, folds it again. Its buttons are built once and changed in place, so they keep the focus.
import { engineState } from "../facts.js";
import { el, sign } from "./dom.js";
import { page, redraw } from "./page.js";

const lamp = el("span", { class: "lamp", "aria-hidden": "true" }), rate = el("span", { class: "num strip-rate", "aria-hidden": "true" });
const engine = el("button", { type: "button", class: "strip-engine", onclick: () => redraw.showSide?.("engine") }, lamp, rate);
const badge = el("span", { class: "num strip-badge", "aria-hidden": "true" });
const files = el("button", { type: "button", class: "strip-files", onclick: () => redraw.showSide?.("files") }, sign("file", 17), badge);
export const strip = el("nav", { class: "side-strip", "aria-label": "The side bar, folded while the pane is open" }, engine, files);

export function drawStrip() {
    const st = page.state, s = st.status ?? {}, c = s.counts ?? {}, idle = st.app && ["idle", "ended", "stopping"].includes(st.app.phase), { what, shape } = engineState(st);
    const now = ["Reading", "Writing"].includes(s.state) && parseFloat(s.speed) > 0, speed = now ? parseFloat(s.speed) : c.rate, n = st.files?.changed.length ?? 0;
    lamp.className = "lamp " + (idle ? (st.app.phase === "ended" ? "stop" : "idle") : shape);
    rate.textContent = !idle && speed ? String(Math.round(speed)) : "";
    const word = idle ? (st.app.phase === "ended" ? "stopped by itself" : "not running") : what.toLowerCase();
    engine.setAttribute("aria-label", `The engine: ${word}${!idle && speed ? `, ${speed.toFixed(1)} tokens a second${now ? "" : " in the last reply"}` : ""}`);
    engine.title = "The engine";
    badge.textContent = n ? String(n) : "";
    files.setAttribute("aria-label", `Files, ${n} changed`);
    files.title = "The files of this chat";
}
