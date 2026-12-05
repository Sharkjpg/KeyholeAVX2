// The engine's memory and this PC's parts, as the side bar (ui/side.js) and the Engine screen (screens/engine.js) draw
// them, from facts.js's `memory` and `pcParts`: VRAM and RAM, each its figure over a bar of the engine's part and the
// other programs' on the scale of the whole (what is left of the bar is free), what each part is, and a line on the
// experts it holds; and the parts, a line each. GB here are Windows' (2^30 bytes), as Task Manager shows them.
import { el, number } from "./dom.js";

const gb = x => x.toFixed(1);
const key = (cls, words) => el("span", {}, el("i", { class: "key " + cls, "aria-hidden": "true" }), words);

/** One memory's row: its name and the engine's part of the whole (the card's, this PC's; without the card's size, the
 *  engine's budget); the bar; the engine's, the other programs' and the free part in words, where Windows counted
 *  them; and the line `under` it. */
function row(name, part, under) {
    const whole = part.total ?? part.budget, free = part.others != null && part.total ? Math.max(0, part.total - part.engine - part.others) : null;
    const share = x => `${Math.max(0, Math.min(100, (100 * x) / whole)).toFixed(2)}%`;
    const said = [`the engine ${gb(part.engine)} GB`, part.others != null && `other programs ${gb(part.others)} GB`, free != null && `${gb(free)} GB free`].filter(Boolean).join(", ");
    return el("div", { class: "mem" },
        el("div", { class: "mem-head" }, el("b", {}, name), el("span", {}, el("b", { class: "num" }, gb(part.engine)), whole ? ` of ${gb(whole)} GB` : " GB")),
        whole && el("div", { class: "bar mem-bar", role: "img", "aria-label": `${name}: ${said} of ${gb(whole)} GB` },
            el("i", { class: "engine", style: `width: ${share(part.engine)}` }), part.others != null && el("i", { class: "others", style: `width: ${share(part.others)}` })),
        part.others != null && el("div", { class: "legend" }, key("engine", `engine ${gb(part.engine)}`), key("others", `others ${gb(part.others)}`), free != null && el("span", { class: "faint" }, `${gb(free)} free`)),
        under && el("div", { class: "mem-under" }, under));
}

/** VRAM's and RAM's rows from `m` (facts.js, `memory`); `wide` on the Engine screen, which has the room to say more. */
export function memoryRows(m, wide = false) {
    const e = m.experts, v = m.vram, r = m.ram;
    const vramWords = e ? [`${number(e.vram)} experts`, e.stay != null && `${number(e.stay)} once the context is full`, wide && v?.positions && `the keys of ${number(v.positions)} positions${v.kv16 ? " in 16 bits" : ""}`].filter(Boolean).join(", ")
        : "loading…";
    const ramWords = e ? [el("span", { class: e.locked ? "" : "bad" }, `${number(e.ram)} experts${e.locked ? ", locked" : ", not locked: Windows may page them out"}`),
        e.drive > 0 ? `; ${number(e.drive)} on the drive` : wide ? `; none on the drive (room for ${number(e.room)})` : "; none on the drive"] : "loading…";
    const alone = (name, words) => el("div", { class: "mem" }, el("div", { class: "mem-head" }, el("b", {}, name)), el("div", { class: "mem-under" }, words));
    return [v ? row("VRAM", v, vramWords) : e && alone("VRAM", vramWords), r ? row("RAM", r, ramWords) : e && alone("RAM", ramWords)];
}

/** Where the figures come from, in a few words: Windows' counts every 5 s, or the load's own line. */
export const memorySource = m => (m.vram?.live ? "Windows' counts, every 5 s" : m.ram?.live ? "RAM: Windows' counts" : "the load's line");

/** This PC's parts (facts.js, `pcParts`), a line each. */
export const partsList = rows => el("dl", { class: "parts" }, rows.map(p => el("div", { class: p.bad ? "bad" : "" }, el("dt", {}, p.name), el("dd", {}, p.text))));
