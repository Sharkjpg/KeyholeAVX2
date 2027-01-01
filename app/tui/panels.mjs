// The engine's panels: what it writes at which speed, what its memory holds, where the experts lie, and what this PC does for it. They stand beside the chat on a wide terminal and on the
// Engine screen. Each takes its place on the cells and the figures of now.mjs.
import { area, bar, frame, spark, squares } from "./paint.mjs";
import { ORANGE, RAMPS } from "./theme.mjs";
import { number } from "./text.mjs";
import { turning } from "./now.mjs";

const ONE = n => (n >= 100 ? number(n) : n.toFixed(1)), k = n => (n >= 1024 ? `${Math.round(n / 1024)}k` : String(n)), whole = n => `${Math.round(n)}%`;
/** The speed in words: of the reply under way, of the last one, or what the engine does instead. */
function speed(f) {
    if (!f.ready) return [[`${turning(f.now)} `, "orange"], [f.what, ""], [f.since ? `  ${Math.round((f.now - f.since) / 1000)} s` : "", "dim"]];
    if (f.busy && f.turn?.reading) return [[`${turning(f.now)} `, "orange"], [`reading ${number(f.turn.reading)} tokens`, ""], [f.turn.left ? `  ${f.turn.left} s` : "", "dim"]];
    if (f.speed) return [[number(f.speed), f.writing ? "sun bold" : "bold"], [" tok/s", "dim"], ...(f.writing ? [] : [["  the last reply", "faint"]])];
    return f.busy ? [[`${turning(f.now)} `, "orange"], [f.what.toLowerCase(), ""]] : [["ready", "good"]];
}
/** A round step for the figures beside a graph, some four of them. */
const tick = top => { const ten = 10 ** Math.floor(Math.log10(top / 4)); return [1, 2, 5, 10].map(n => n * ten).find(n => top / n <= 5); };
/** The graph of the writing speed; `axis`: with its figures at the left. */
export function writing(c, x, y, w, h, f, axis = false) {
    const top = Math.max(50, ...f.list) * 1.08, room = h - 2 - (axis ? 0 : 1), foot = !axis && room > 3, high = room - (foot ? 1 : 0), left = axis ? 8 : 2, wide = w - left - 2;
    frame(c, x, y, w, h, { title: f.ready && f.busy ? f.what : "Writing", glow: f.busy || !f.ready ? ORANGE : "", right: f.best && !axis ? [["best ", "dim"], [number(f.best), "soft"]] : axis ? [[`the last ${wide} s of it`, "dim"]] : null });
    if (!axis) c.line(x + 2, y + 1, speed(f), w - 4);
    if (!f.list.length) c.line(x + left, y + Math.floor(h / 2), [[wide > 60 ? "The speed of each reply is drawn here as it is written." : "drawn here as it writes", "faint"]], wide);
    area(c, x + left, y + (axis ? 1 : 2), wide, high, f.list, top, RAMPS.card);
    if (axis && f.list.length) for (let v = tick(top); v < top; v += tick(top)) { const r = high - Math.ceil((v / top) * high); c.right(x + 6, y + 1 + r, [[number(v), "faint"]]); c.put(x + 7, y + 1 + r, "┤", "faint"); }
    if (!foot || !f.turn?.written) return;
    c.line(x + 2, y + h - 2, [[number(f.turn.written), ""], [" tokens", "dim"], ...(f.counts.pass ? [["   ", ""], [f.counts.pass.perPass.toFixed(1), ""], [" a pass", "dim"]] : []), ...(f.turn.wrote > 0 ? [["   ", ""], [(f.turn.wrote / 1000).toFixed(1), ""], [" s", "dim"]] : [])], w - 4);
}
/** VRAM, RAM and the context, each as a bar: the engine's part, other programs' in grey. */
export function memory(c, x, y, w, h, f) {
    frame(c, x, y, w, h, { title: "Memory" });
    const m = f.memory, rows = [["VRAM", m?.vram, RAMPS.vram], ["RAM", m?.ram, RAMPS.ram]], step = h >= 7 ? 2 : 1, wide = w - 24;
    rows.forEach(([name, p, stops], i) => {
        c.put(x + 2, y + 1 + i * step, name, "dim");
        bar(c, x + 10, y + 1 + i * step, wide, p?.total ? [[p.engine / p.total, stops], [(p.others ?? 0) / p.total, RAMPS.others]] : []);
        c.right(x + w - 2, y + 1 + i * step, p ? [[ONE(p.engine), "bold"], [p.total ? `/${Math.round(p.total)} GB` : " GB", "dim"]] : [["–", "faint"]]);
    });
    c.put(x + 2, y + 1 + 2 * step, "context", "dim");
    bar(c, x + 10, y + 1 + 2 * step, wide, f.room ? [[f.used / f.room, RAMPS.text]] : []);
    c.right(x + w - 2, y + 1 + 2 * step, f.room ? [[f.used < 10000 ? number(f.used) : k(f.used), "bold"], [`/${k(f.room)}`, "dim"]] : [["–", "faint"]]);
}
/** Where the model lies: its experts, or the blocks of a model without any, as squares. */
export function experts(c, x, y, w, h, f) {
    const e = f.memory?.experts, b = f.memory?.whole, t = f.tiers, high = h - 3;
    frame(c, x, y, w, h, { title: b ? "The model" : "Experts", right: e && t ? [[w > 60 ? "picked from VRAM " : "from VRAM ", "dim"], [whole(t[0]), "soft"], ...(w > 60 ? [["  RAM ", "dim"], [whole(t[1]), "soft"], ...(t[2] ? [["  the drive ", "dim"], [whole(t[2]), "soft"]] : [])] : [])] : null });
    const tell = parts => c.line(x + 2, y + h - 2, parts.flatMap(([n, style, where]) => [["■ ", style], [number(n), ""], [` ${where}    `, "dim"]]), w - 4);
    if (e) {
        squares(c, x + 2, y + 1, w - 4, high, [[e.vram / e.all, RAMPS.vram], [e.ram / e.all, RAMPS.ram], [e.drive / e.all, ["#4d5864", "#4d5864"]]]);
        tell([[e.vram, "orange", w > 60 ? "in VRAM" : "VRAM"], [e.ram, "teal", w > 60 ? "in RAM" : "RAM"], ...(e.drive ? [[e.drive, "faint", w > 60 ? "on the drive" : "drive"]] : [])]);
    } else if (b) {
        const moved = b.moved ?? 0;
        squares(c, x + 2, y + 1, w - 4, high, [[1 - moved / b.blocks, RAMPS.vram], [moved / b.blocks, RAMPS.ram]]);
        tell([[b.blocks - moved, "orange", "blocks in VRAM"], ...(moved ? [[moved, "teal", "in RAM"]] : [])]);
    } else c.line(x + 2, y + 1, [["They show once the model is loaded.", "faint"]], w - 4);
}
const LOADS = [["GPU", "gpu", 100, "card", whole], ["CPU", "cpu", 100, "cpu", whole], ["drive", "drive", 0, "drive", v => `${(v / 1e9).toFixed(1)} GB/s`]];
/** The loads of this PC in the last minute, a line each. */
export function loads(c, x, y, w, h, f) {
    frame(c, x, y, w, h, { title: "This PC" });
    LOADS.forEach(([name, key, top, colours, say], i) => {
        const list = f.hw?.[key] ?? [];
        c.put(x + 2, y + 1 + i, name, "dim");
        spark(c, x + 10, y + 1 + i, w - 24, list, top || Math.max(1e9, ...list), RAMPS[colours]);
        c.right(x + w - 2, y + 1 + i, [[list.length ? say(list.at(-1) ?? 0) : "–", list.length ? "bold" : "faint"]]);
    });
}
/** The same, each a graph of its own, side by side. */
export function loadsWide(c, x, y, w, h, f) {
    const third = Math.floor((w - 2) / 3);
    LOADS.forEach(([name, key, top, colours, say], i) => {
        const list = f.hw?.[key] ?? [], at = x + i * (third + 1), wide = i === 2 ? w - 2 * (third + 1) : third;
        frame(c, at, y, wide, h, { title: name === "drive" ? "Drive" : name, right: list.length ? [[say(list.at(-1) ?? 0), "bold"]] : null });
        area(c, at + 2, y + 1, wide - 4, h - 2, list, top || Math.max(1e9, ...list), RAMPS[colours]);
    });
}
/** The reply and the session in figures. */
export function reply(c, x, y, w, h, f) {
    frame(c, x, y, w, h, { title: "This reply" });
    const n = f.counts, t = f.turn, row = ([name, v, unit = ""], i) => { c.put(x + 2, y + 1 + i, name, "dim"); c.right(x + w - 2, y + 1 + i, v == null ? [["–", "faint"]] : [[v, "bold"], [unit, "dim"]]); };
    c.line(x + 2, y + 1, speed(f), w - 4);
    const rows = [null, ["written", t?.written ? number(t.written) : null, " tokens"], ["tokens a pass", n.pass ? n.pass.perPass.toFixed(1) : null], ["drafts kept", n.pass?.kept != null ? Math.round(100 * n.pass.kept).toString() : null, "%"], ["read at", n.lastRead ? number(n.lastRead) : null, " tok/s"],
        null, ["session", n.requests ? number(n.requests) : null, n.requests === 1 ? " request" : " requests"], ["on average", n.session ? number(n.session) : null, " tok/s"], ["best", f.best ? number(f.best) : null, " tok/s"], ["best reading", n.peakRead ? number(n.peakRead) : null, " tok/s"]];
    (h - 3 >= rows.length ? rows : rows.filter(Boolean)).slice(0, h - 3).forEach((r, i) => (r ? row(r, i + 1) : i && c.put(x + 2, y + 2 + i, "╌".repeat(w - 4), "line")));
}
