// What the screens are drawn with, on cells (cells.mjs): frames, graphs, bars and choices.
import { LINE, mix, ramp } from "./theme.mjs";
import { cut, size } from "./text.mjs";

/** A frame with round corners: its `title` in the upper edge with a sign before it (`icon`), the pieces `right` at that edge's end, `foot` in the lower one. `glow`: the colour that its
 *  edge has at the corner it begins at, fading along it; the frame one is in, or that is alive. */
export function frame(c, x, y, w, h, { title = "", icon = "", right = null, foot = null, glow = "" } = {}) {
    if (w < 4 || h < 2) return;
    const edge = (i, r) => (glow ? mix(glow, LINE, (i / w) * 1.15 + (r / h) * 0.9) : "line");
    for (let i = 1; i < w - 1; i++) { c.put(x + i, y, "─", edge(i, 0)); c.put(x + i, y + h - 1, "─", edge(i, h)); }
    for (let r = 1; r < h - 1; r++) { c.put(x, y + r, "│", edge(0, r)); c.put(x + w - 1, y + r, "│", edge(w, r)); }
    for (const [sign, i, r] of [["╭", 0, 0], ["╮", w - 1, 0], ["╰", 0, h - 1], ["╯", w - 1, h - 1]]) c.put(x + i, y + r, sign, edge(i, r));
    const named = title ? [[" ", ""], ...(icon ? [[`${icon} `, glow || "dim"]] : []), [title, glow ? "bold" : "bold soft"], [" ", ""]] : [], end = right?.length ? [[" ", ""], ...right, [" ", ""]] : [], both = size(named) + size(end) + 5 <= w;
    if (title) c.line(x + 2, y, named, w - 4 - (both ? size(end) : 0));
    if (end.length && (both || !title)) c.right(x + w - 2, y, cut(end, w - 4));
    if (foot?.length) c.right(x + w - 2, y + h - 1, cut([[" ", ""], ...foot, [" ", ""]], w - 4));
}

const LEFT = [0x40, 0x04, 0x02, 0x01], RIGHT = [0x80, 0x20, 0x10, 0x08];
/** Figures as an area of dots, two a column and four a line, the newest at its right end; `top` is the figure that fills it, `stops` its colours from the ground up. */
export function area(c, x, y, w, h, list, top, stops) {
    const seen = list.slice(-2 * w), lacks = 2 * w - seen.length, colours = Array.from({ length: h }, (_, up) => ramp(stops, h > 1 ? (up + 0.5) / h : 1));
    for (let i = 0; i < w; i++) for (let up = 0; up < h; up++) {
        let bits = 0;
        for (const [k, dots] of [[0, LEFT], [1, RIGHT]]) {
            const v = seen[2 * i + k - lacks];
            if (!(v > 0)) continue;
            const high = Math.max(1, Math.round((Math.min(v, top) / top) * h * 4)) - up * 4;
            for (let d = 0; d < Math.min(4, high); d++) bits |= dots[d];
        }
        if (bits) c.put(x + i, y + h - 1 - up, String.fromCharCode(0x2800 + bits), colours[up]);
    }
}
/** Figures as one line of columns. */
export const spark = (c, x, y, w, list, top, stops) => list.slice(-w).forEach((v, i, all) => { const t = Math.max(0, Math.min(1, v / top)); c.put(x + w - all.length + i, y, "▁▂▃▄▅▆▇█"[Math.min(7, Math.floor(t * 8))], ramp(stops, 0.25 + t * 0.75)); });
/** A bar: its `parts`, [share, colours] each, on a track; a part that is there has a column at least. */
export function bar(c, x, y, w, parts) {
    for (let i = 0; i < w; i++) c.put(x + i, y, "▆", "#18202a");
    let at = 0;
    for (const [share, stops] of parts) { const to = share > 0 ? Math.min(w, Math.max(at + 1, Math.round(at + share * w))) : at; for (let i = at; i < to; i++) c.put(x + i, y, "▆", ramp(stops, i / w)); at = to; }
}
/** Shares of a whole as squares in lines of `w`: each part's [share, colours], the first ones first. */
export function squares(c, x, y, w, h, parts) {
    const all = w * h;
    let at = 0;
    for (const [share, stops] of parts) { const to = Math.min(all, share > 0 ? Math.max(at + 1, Math.round(at + share * all)) : at); for (let i = at; i < to; i++) c.put(x + (i % w), y + Math.floor(i / w), "■", ramp(stops, 1 - ((i - at) / Math.max(1, to - at)) * 0.75)); at = to; }
}
/** Choices side by side, all in sight, the chosen one filled; `off` holds those that cannot be taken. As pieces. */
export const choices = (list, on, off = []) => list.flatMap(name => (name === on ? [["▐", "orange"], [name, "filled"], ["▌", "orange"]] : [[` ${name} `, off.includes(name) ? "faint" : "soft"]]));
/** A place or a button's words, filled where it is the one. */
export const pill = (words, on) => (on ? [["▐", "orange"], [` ${words} `, "filled"], ["▌", "orange"]] : [[`  ${words}  `, "dim"]]);
/** Keys and what they do, as far as `n` columns go: whole ones. */
export function keysLine(list, n) {
    const out = [];
    for (const [key, does] of list) { const next = [[key, "orange"], [` ${does}   `, "dim"]]; if (size([...out, ...next]) - 3 > n) break; out.push(...next); }
    return out.length ? [...out.slice(0, -1), [out.at(-1)[0].trimEnd(), "dim"]] : out;
}
