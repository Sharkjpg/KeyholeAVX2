// The chat's screen: the conversation in its frame, the message box or the model's question under it, and on a wide terminal the engine's panels beside it.
import { experts, loads, memory, writing } from "./panels.mjs";
import { choices, frame } from "./paint.mjs";
import { LOGO, logo } from "./logo.mjs";
import { AMBER, ORANGE } from "./theme.mjs";
import { clean, cut, size, wrap } from "./text.mjs";

const SIDE = 42;
/** Whether the engine's panels stand beside the chat. */
export const beside = (c, runs) => runs && c.w >= 112 && c.h >= 24;
function side(c, x, f) {
    const high = c.h - 2, rest = high - 5; // the memory's always
    let y = 1;
    const small = rest >= 9 + 8 + 5, map = rest - (small ? 5 : 0) >= 9 + 7 ? Math.min(10, Math.max(7, Math.floor((rest - 5) * 0.36))) : 0, graph = rest - (small ? 5 : 0) - map;
    writing(c, x, y, SIDE, graph, f); y += graph;
    memory(c, x, y, SIDE, 5, f); y += 5;
    if (map) { experts(c, x, y, SIDE, map, f); y += map; }
    if (small) loads(c, x, y, SIDE, 5, f);
}

/** Draws it. `v`: the host's state, the figures `f`, the conversation `talk`, the `box`, the questions `asks`, the `commands` the typed word may be, how far it is scrolled back (`up`) of the `most` it could be
 *  then, and whether everything is unfolded (`whole`). Gives where the cursor stands, and the two as they are now: what is being read stays where it is while more is written. */
export function chat(c, { state, f, talk, box, asks, commands, efforts, up, most: before, whole, plain, runs, since }) {
    const panels = beside(c, runs), L = panels ? c.w - SIDE - 1 : c.w, bottom = c.h - 2, n = L - 2, asking = asks.of(state), own = asking && asking.ask.kind !== "choose";
    let low = bottom + 1, cursor = null;
    if (!own) {
        const typed = box.lines(Math.max(4, L - 5), Math.max(1, Math.min(8, Math.floor(c.h / 3)))), h = typed.rows.length + 2;
        const all = efforts.length ? [["ctrl+e", "orange"], [" effort ", "dim"], ...choices(efforts, state.effort)] : [], short = state.effort ? [["effort ", "dim"], [state.effort, "soft"]] : [];
        low -= h;
        frame(c, 0, low, L, h, { title: asking ? "your answer" : "message", icon: "❯", glow: asking ? AMBER : ORANGE, right: asking ? null : size(all) + 22 <= L ? all : size(short) + 20 <= L ? short : null });
        typed.rows.forEach((row, i) => c.put(2, low + 1 + i, row));
        if (!box.text && !asking) c.line(3, low + 1, [[!f.ready && runs ? "write already, it is sent once the model is loaded" : state.busy ? "write the next message, esc stops this one" : "ask anything, / for commands", "faint"]], L - 5);
        cursor = [low + 1 + typed.cursor[0], 2 + typed.cursor[1]];
    }
    if (asking) {
        const q = asks.draw(state, L - 4, Math.max(5, Math.floor((low - 1) * (own ? 0.72 : 0.5)))), h = q.body.length + 2;
        low -= h;
        frame(c, 0, low, L, h, { title: q.title, icon: "?", glow: AMBER, right: q.right });
        q.body.forEach((l, i) => c.line(2, low + 1 + i, l, L - 4));
    }
    const high = low - 1, room = high - 2, all = talk.lines(state, n, whole, plain), most = Math.max(0, all.length - room), at = Math.min(up && before != null ? up + Math.max(0, most - before) : up, most), s = state.status ?? {};
    frame(c, 0, 1, L, high, { title: clean(state.chats.find(x => x.id === state.chat.id)?.title || state.chat.title) || "New chat", right: f.room ? [["context ", "dim"], [`${Math.round((100 * f.used) / f.room)}%`, f.used > 0.85 * f.room ? "warn" : "soft"]] : null, foot: at ? [[`↓ ${at} more`, "orange"]] : null });
    all.slice(most - at, most - at + room).forEach((l, i) => c.line(1, 2 + i, l, n));
    if (!all.length) {
        const words = wrap([[s.ready ? "It can read and change files in this folder, and asks before it does." : runs ? "The model is loading. You can write already." : "No model is running. /model goes to the models.", "dim"]], n - 4), big = n >= LOGO.w + 4 && room >= LOGO.h + 5, y = 2 + Math.max(0, Math.floor((room - (big ? LOGO.h + 2 : 0) - words.length) / 2));
        if (big) logo(c, 1 + Math.floor((n - LOGO.w) / 2), y, since);
        words.forEach((l, i) => c.line(1 + Math.max(1, Math.floor((n - size(l)) / 2)), y + (big ? LOGO.h + 2 : 0) + i, l, n - 2));
    }
    if (commands.length) {
        const wide = Math.min(L - 2, 64), h = Math.min(commands.length + 2, high - 2), y = low - 1 - h;
        frame(c, 1, y, wide, h, { title: "commands", right: [["tab", "orange"], [" takes the first", "dim"]] });
        for (let r = 1; r < h - 1; r++) { c.put(2, y + r, " ".repeat(wide - 2)); const [name, does] = commands[r - 1]; c.line(3, y + r, cut([[name.padEnd(10), "orange"], [does, "dim"]], wide - 4)); }
    }
    if (panels) side(c, L + 1, f);
    return { cursor, up: at, most };
}
