// The line over every screen: the screens' names, the model that runs and the folder it works in; and the one under it: what a key does, a word to the person, or what the engine does.
import { keysLine, pill, spark } from "./paint.mjs";
import { RAMPS } from "./theme.mjs";
import { cut, number, size } from "./text.mjs";
import { turning } from "./now.mjs";

export const SCREENS = [["chat", "Chat"], ["engine", "Engine"], ["models", "Models"], ["log", "Log"]];
/** A folder short: the home folder as ~, and of a long path its last parts. */
export const place = (folder, home, n = 40) => { const p = String(folder ?? "").replace(/\\/g, "/"), h = home.replace(/\\/g, "/"), s = p.toLowerCase().startsWith(h.toLowerCase()) ? "~" + p.slice(h.length) : p; return s.length <= n ? s : "…" + s.slice(1 - n); };
export const named = id => String(id ?? "").replace(/^NemoChonk-Nano-95B-A7B-Preview/, "NemoChonk-Nano").replace(/-\d{5}-of-\d{5}$/, "");

export function top(c, state, view, home) {
    const runs = !["idle", "ended"].includes(state.app?.phase) && state.app?.ran, name = runs ? named(state.status?.model || runs.own?.name || (state.app.catalog ?? []).flatMap(m => m.files).find(f => f.modes.some(m => m.word === runs.mode))?.id || runs.mode) : state.app ? "" : named(state.status?.model), narrow = c.w < 62;
    let x = c.line(1, 0, narrow ? [["◉ ", "orange"]] : [["◉ ", "orange"], ["Keyhole  ", "bold"]]);
    for (const [key, words] of SCREENS) x = c.line(x, 0, narrow ? [[` ${words} `, key === view ? "filled" : "dim"]] : pill(words, key === view));
    const where = [[place(state.folder, home, 28), "dim"]], what = name ? [["● ", state.status?.ready ? "good" : "amber"], [name, "teal"]] : state.app ? [["no model is running", "dim"]] : [], room = c.w - x - 3;
    c.right(c.w - 1, 0, size(what) + size(where) + 3 <= room ? [...what, ["   ", ""], ...where] : size(what) <= room ? what : name ? cut(what, Math.max(0, room)) : []);
}
/** `hint`: a word to the person, in place of the keys. `f`: the engine's figures (now.mjs), told here where no panel does. */
export function foot(c, { keys, hint, f = null }) {
    const y = c.h - 1;
    if (hint) return void c.line(1, y, [[hint, "warn"]], c.w - 2);
    if (!f) return void c.line(1, y, keysLine(keys, c.w - 2));
    let x = 1;
    if (!f.ready) x = c.line(x, y, [[`${turning(f.now)} `, "orange"], [f.what, ""], [f.since ? `  ${Math.round((f.now - f.since) / 1000)} s` : "", "dim"]]);
    else {
        if (f.busy) x = c.line(x, y, [[`${turning(f.now)} `, "orange"], [f.turn?.reading ? `reading ${number(f.turn.reading)} tokens${f.turn.left ? `, ${f.turn.left} s` : ""}  ` : `${f.what.toLowerCase()}  `, ""]]);
        if (f.list.length > 1 && c.w > 70) { spark(c, x, y, 12, f.list, Math.max(...f.list), RAMPS.card); x += 13; }
        x = c.line(x, y, f.speed ? [[number(f.speed), "bold"], [" tok/s", "dim"]] : f.busy ? [] : [["ready", "good"]]);
    }
    const v = f.memory?.vram, right = [...(f.room ? [["context ", "dim"], [`${Math.round((100 * f.used) / f.room)}%`, f.used > 0.85 * f.room ? "warn" : ""]] : []), ...(v ? [["   VRAM ", "dim"], [`${v.engine.toFixed(1)} GB`, ""]] : []), ["   tab", "orange"], [" engine", "dim"]];
    if (size(right) + x + 2 <= c.w) c.right(c.w - 1, y, right);
}
