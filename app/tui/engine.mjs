// The engine's screen: its speed as it writes, what it does to this PC, what it holds and what it says.
import { frame } from "./paint.mjs";
import { experts, loads, loadsWide, memory, reply, writing } from "./panels.mjs";
import { colours } from "./log.mjs";
import { AMBER } from "./theme.mjs";
import { clean, wrap } from "./text.mjs";

/** Draws it; `ended`: why an engine ended by itself, and what to do (`advice`), where the last one did. */
export function engine(c, { f, tail, runs, ended = null }) {
    const W = c.w, B = c.h - 2;
    if (!runs) {
        frame(c, 0, 1, W, B, { title: "Engine", glow: ended ? AMBER : "" });
        const told = ended ? [[["The engine stopped by itself.", "bold"]], [], ...(ended.advice ? [...wrap([[clean(ended.advice), ""]], W - 8), []] : []), ...wrap([["Its log's last word: ", "dim"], [clean(ended.why), "dim"]], W - 8), [], [["The Log screen has all of it, and the Models screen starts it again.", "dim"]]] : [[["No model is running. The Models screen starts one.", "dim"]]];
        return told.slice(0, B - 4).forEach((l, i) => c.line(3, 3 + i, l, W - 6));
    }
    const says = (y, h) => { if (h < 3) return; frame(c, 0, y, W, h, { title: "The engine says" }); tail.slice(-(h - 2)).forEach((l, i) => c.line(2, y + 1 + i, [[clean(l), colours(l)]], W - 4)); };
    if (W >= 104) {
        const A = Math.round(W * 0.66), right = W - A - 1, wide = B >= 24, map = B >= 20 ? Math.min(9, 7 + Math.max(0, B - 42)) : 0, load = wide ? Math.min(8, 6 + Math.max(0, Math.floor((B - 36) / 4))) : 0, log = Math.max(3, Math.min(9, B - 13 - load - map)), h = B - load - map - log;
        writing(c, 0, 1, A, h, f, true); reply(c, A + 1, 1, right, h, f);
        if (load) loadsWide(c, 0, 1 + h, W, load, f);
        if (map) { experts(c, 0, 1 + h + load, A, map, f); memory(c, A + 1, 1 + h + load, right, map, f); }
        return says(1 + h + load + map, log);
    }
    const map = B >= 22 ? 6 : 0, load = B >= 17 ? 5 : 0, log = B >= 27 ? B - 11 - map - load - 5 : 0, h = B - 5 - map - load - log;
    writing(c, 0, 1, W, h, f); memory(c, 0, 1 + h, W, 5, f);
    if (map) experts(c, 0, 6 + h, W, map, f);
    if (load) loads(c, 0, 6 + h + map, W, 5, f);
    says(6 + h + map + load, log);
}
