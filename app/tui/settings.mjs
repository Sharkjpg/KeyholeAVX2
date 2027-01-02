// The settings of a start, as the window's Settings screen has them (app/settings.mjs, `described`), for the model chosen on the Models screen: switches, choices and numbers. Folders, files and the
// further switches are set in the window.
import { dense, exactAlone } from "../web/figures.js";
import { frame } from "./paint.mjs";
import { ORANGE } from "./theme.mjs";
import { number, wrap } from "./text.mjs";

const takes = (item, word) => !item.only || item.only.words.includes(word);
/** Those that a start of `word` takes, group by group. */
export function settingsOf(app, word) {
    const all = (app.schema ?? []).filter(i => takes(i, word) && (i.kind === "bool" || i.kind === "choice" || i.min != null));
    return [...new Set(all.map(i => i.group))].flatMap(group => all.filter(i => i.group === group));
}
/** The value a setting has while it is not set, where a number says it. */
const auto = (app, item, id) => ({ ramGb: app.fits?.byFile?.[id]?.ram, vramGb: app.fits?.byFile?.[id]?.vram })[item.key] ?? (typeof item.default === "number" ? item.default : null);
/** The value a step beside the one that is: a whole number of steps, as the app takes them, also where this PC's own figure lies between two (15.4 GB of VRAM, in steps of 0.5). */
export function stepped(app, item, id, by) {
    const now = app.settings[item.key];
    if (item.kind === "bool") return !now;
    if (item.kind === "choice") { const all = item.choices.map(([v]) => v); return all[(all.indexOf(now) + by + all.length) % all.length]; }
    const step = item.step ?? 1, from = now ?? auto(app, item, id) ?? item.min;
    return Math.max(item.min, Math.min(item.max, Number((Math.round(from / step + by) * step).toFixed(4))));
}
const shown = (app, item, id) => {
    const now = app.settings[item.key];
    if (item.kind === "bool") return now ? "on" : "off";
    if (item.kind === "choice") return item.choices.find(([v]) => v === now)?.[1] ?? String(now);
    const by = auto(app, item, id), say = n => `${item.plain ? n : number(n) === String(n) || n >= 1000 ? number(n) : n}${item.unit ? ` ${item.unit}` : ""}`;
    return now == null ? (by != null ? `auto: ${say(by)}` : item.by ?? "auto") : say(now);
};

/** Draws them; `at` the chosen one, `typed` the figures being typed into it. */
export function settings(c, { app, list, at, typed, word, id, name }) {
    const W = Math.min(c.w, 110), x = Math.floor((c.w - W) / 2), H = c.h - 2, item = list[at], says = item ? wrap([[(dense(word) && item.saysWhole) || (exactAlone(word) && item.saysAlone) || item.says || "", "dim"]], W - 6).slice(0, Math.max(3, Math.min(7, Math.floor(H / 4)))) : [], room = H - 3 - says.length, body = [];
    let chosen = 0;
    list.forEach((i, n) => { if (i.group !== list[n - 1]?.group) { if (body.length) body.push(null); body.push(y => c.put(x + 3, y, i.group, "faint")); } if (n === at) chosen = body.length; body.push(y => {
        const on = n === at, moved = JSON.stringify(app.settings[i.key] ?? null) !== JSON.stringify(i.default ?? null), value = on && typed ? [[typed, "bold"], ["▏", "orange"]] : on ? [["‹ ", "orange"], [shown(app, i, id), moved ? "amber bold" : "bold"], [" ›", "orange"]] : [[shown(app, i, id), moved ? "amber" : "dim"]];
        if (on) { c.ground(x + 1, y, W - 2, 1, "chosen"); c.put(x + 1, y, "▌", "orange"); }
        c.line(x + 3, y, [[i.label, on ? "bold" : "soft"]], W - 34);
        c.right(x + W - 2, y, value);
    }); });
    const from = Math.max(0, Math.min(chosen - Math.floor(room / 2), body.length - room));
    frame(c, x, 1, W, H, { title: "Settings", glow: ORANGE, right: [[name, "dim"]], foot: [["folders and further switches are set in the window", "faint"]] });
    body.slice(from, from + room).forEach((draw, i) => draw?.(2 + i));
    c.put(x + 1, 2 + room, "╌".repeat(W - 2), "line");
    says.forEach((l, i) => c.line(x + 3, 3 + room + i, l, W - 6));
}
export const SETTINGS_KEYS = [["↑↓", "choose"], ["←→", "change"], ["0-9", "type a figure"], ["d", "default"], ["esc", "back"]];
