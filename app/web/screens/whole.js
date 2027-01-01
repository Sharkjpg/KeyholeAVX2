// Where a model without experts lies (Muse Glimmer), by app/fit/dense.mjs's reckoning for this PC (`f`, a file's figures) and its card (`gpu`, app/pc.mjs): in
// VRAM, its context's keys and values beside it; and what the card has no room for in RAM, a long context's older part first, then blocks of the model. The
// Start page's row and the Engine screen's card while a load fills it (`wholeSpread`), a file's cell in the Models screen's table (`vramCell`), its block in
// the panel (`wholeBlock`) and its words on a pick (`wholeWords`). GB here are of 2^30 bytes, as a card's size is said and as Task Manager counts them.
import { el, number } from "../ui/dom.js";
import { bar } from "./models-shared.js";

const GIB = 2 ** 30, gb = bytes => (bytes / GIB).toFixed(1), cardOf = gpu => `${Math.round(gpu.bytes / GIB)} GB`;
/** Whether these figures are a model's that belongs whole in VRAM. */
export const isWhole = f => f?.whole != null;
/** How it lies here, in a sentence, whether that is good news, and what follows from it, or "": too little of this PC for it at any context, or at this one; the
 *  card's room held by other programs now; a part of the model in RAM; a part of the context there, which costs a chat more once it is that long (each token slows
 *  a chat a little; one whose keys are read in RAM, several times as much); or all of it in VRAM. */
function says(f) {
    if (f.short > 0) return [`Too large for this card: it needs ${f.short} GB more VRAM.`, false, ""];
    if (f.more > 0) return [f.loadsAt ? `Too long a context for this PC: ${number(f.loadsAt)} tokens is the longest that fits.` : `Too large for this PC: it needs ${f.more} GB more RAM.`, false, ""];
    if (!f.inCard) return [`Other programs hold ${gb(f.others)} GB of the card now: close some first, or the start finds no room.`, false, ""];
    if (f.moved > 0) return [`Fits this PC with ${gb(f.moved)} GB of the model in RAM.`, false, "Each GB there slows replies down."];
    if (f.slowsAt > 0) return ["Fits this PC.", true, `A chat slows down faster past ${number(f.slowsAt / 1024)}k tokens.`];
    return ["Fits this card: all of it lies in VRAM.", true, ""];
}
/** A file's fit in a few words, for a pick. */
export const wholeWords = f => (f?.fits == null ? "" : f.short > 0 ? `needs ${f.short} GB more VRAM` : f.more > 0 ? `needs ${f.more} GB more RAM` : f.moved > 0 ? `${gb(f.moved)} GB of it in RAM` : "all of it in VRAM");

/** The card's memory in one bar, `part` of it filled (a load under way): the model (with its draft model where the start has it, `drafts`), its context's keys and values
 *  (hatched) and what other programs hold; beside it on the same scale what lies in RAM, of the model and of the context; each with its GB under it; and how it fits. */
export function wholeSpread(f, gpu, { drafts = true, part = 1 } = {}) {
    const inVram = [["sp-vram", f.whole, part], ["sp-leaves", f.keys, part], ["sp-others", f.others ?? 0, 1]], inRam = [["sp-ram", f.moved, part], ["sp-old", f.old, part]], [words, good, then] = says(f);
    const all = of => of.reduce((n, [, bytes]) => n + bytes, 0), tokens = f.old > 0 ? `the last ${number(f.inCard)} tokens of its context` : "its context";
    const strip = (size, parts, said) => el("div", { class: "spread-bar", style: `flex-grow: ${(size / GIB).toFixed(2)}`, role: "img", "aria-label": said },
        parts.map(([cls, bytes, share]) => bytes > 0 && el("span", { class: cls, style: `width: ${((100 * bytes * share) / size).toFixed(2)}%` })));
    const item = (key, name, bytes) => el("span", {}, el("i", { class: `key ${key}`, "aria-hidden": "true" }), `${name} `, el("b", {}, `${gb(bytes)} GB`));
    return el("div", { class: "spread", "data-name": "spread" },
        el("div", { class: "spread-bars" },
            strip(Math.max(gpu.bytes, all(inVram)), inVram, `Of the card's ${cardOf(gpu)}: the model ${gb(f.whole)} GB, ${tokens} ${gb(f.keys)} GB${f.others != null ? `, other programs ${gb(f.others)} GB` : ""}`),
            all(inRam) > 0 && strip(all(inRam), inRam, `In RAM: ${[f.moved > 0 && `${gb(f.moved)} GB of the model`, f.old > 0 && `all ${number(f.full)} tokens of its context, ${gb(f.old)} GB`].filter(Boolean).join("; ")}`)),
        el("div", { class: "spread-legend" }, item("vram", f.moved > 0 ? "Model in VRAM" : drafts ? "Model, draft model" : "Model", f.whole), item("leaves", f.old > 0 ? "Context in VRAM" : "Context", f.keys), f.others != null && item("others", "Other programs", f.others),
            f.moved > 0 && item("ram", "Model in RAM", f.moved), f.old > 0 && item("old", "Context in RAM", f.old)),
        el("p", { class: "spread-source" }, el("span", { class: good ? "fit good" : "fit warm" }, words), ` ${then || (good && f.others != null ? `${gb(f.free)} GB of the card's ${cardOf(gpu)} stay free.` : "")}`));
}

/** A file's cell in the table: the VRAM that a start of it takes on this PC's card, as a bar of the card and in words, and the RAM. */
export function vramCell(f, gpu) {
    if (!gpu || f.fits == null) return el("span", { class: "faint" }, "–");
    const [words, , then] = says(f), title = [words, then, `It is reckoned at a context of ${number(f.full)}.`].filter(Boolean).join(" "), taken = f.whole + f.keys, ram = f.moved + f.old;
    if (!f.fits) return el("span", { class: "fit warm", title }, wholeWords(f));
    return el("span", { class: "ram-fit", title }, bar("ram-bar", [taken / gpu.bytes, f.inCard ? "in-vram" : "in-ram"]),
        el("span", { class: "ram-words" }, el("span", { class: "in-ram" }, `${gb(taken)} of ${cardOf(gpu)}`), ram > 0 && el("span", { class: "in-ram" }, `+ ${gb(ram)} GB RAM`)));
}

/** A file's block in the panel: how it fits this PC, what it takes of the card and of RAM, and how long a context it can have here. */
export function wholeBlock(f, gpu) {
    if (!gpu || f.fits == null) return null;
    const [words, good, then] = says(f), taken = f.whole + f.keys, line = (what, amount) => el("span", { class: "line" }, el("span", {}, what), el("span", { class: "num" }, amount));
    return el("div", { class: "panel-fit" }, el("b", { class: good ? "fit good" : "fit warm" }, words), then && el("span", { class: "note" }, then),
        line(`VRAM at ${number(f.full)} tokens`, `${gb(taken)} of ${cardOf(gpu)}`), bar("bar-of", [taken / gpu.bytes, f.fits && f.inCard ? "in-vram" : "in-ram"]),
        line("Of it for the context", `${gb(f.keys)} GB`), f.moved > 0 && line("RAM for the model", `${gb(f.moved)} GB`), f.old > 0 && line("RAM for the context", `${gb(f.old)} GB`),
        f.wholeAt > 0 && line("Longest context in VRAM", number(f.wholeAt)), f.loadsAt > f.wholeAt && line(f.wholeAt > 0 ? "Longest, partly in RAM" : "Longest context here", number(f.loadsAt)));
}
