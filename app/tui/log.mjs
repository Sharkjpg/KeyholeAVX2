// The engine's log, whole: its last lines as they come, and back through it.
import fs from "node:fs";
import { frame } from "./paint.mjs";
import { clean, wrap } from "./text.mjs";

const MOST = 262144;
/** A line's colour by what it is: an error, the request under way, one that is done, the app's own words, or the rest. */
export const colours = line => (/panicked|^error/i.test(line) ? "bad" : /^now /.test(line) ? "amber" : /^(?:msg_|chatcmpl-)/.test(line) ? "" : /^app: /.test(line) ? "teal" : "dim");

/** The log `file`, read again only where it has grown. */
export function logOf(file) {
    let size = -1, at = 0, lines = [];
    return () => {
        try {
            const s = fs.statSync(file);
            if (s.size !== size || s.mtimeMs !== at) {
                [size, at] = [s.size, s.mtimeMs];
                const fd = fs.openSync(file, "r"), bytes = Buffer.alloc(Math.min(size, MOST));
                try { fs.readSync(fd, bytes, 0, bytes.length, size - bytes.length); } finally { fs.closeSync(fd); }
                lines = bytes.toString("utf8").split(/\r?\n/).slice(size > MOST ? 1 : 0).map(clean);
                while (lines.length && !lines.at(-1)) lines.pop();
            }
        } catch { lines = []; }
        return lines;
    };
}
let folded = { lines: null, n: 0, all: [] }; // the lines drawn last, folded for that width: most pictures are of the same ones
/** Draws it, `up` lines back from its end, of the `most` there were then; gives both as they are now. */
export function log(c, { lines, up, most: before }) {
    const n = c.w - 4, room = c.h - 4;
    if (folded.lines !== lines || folded.n !== n) folded = { lines, n, all: lines.flatMap(l => wrap([[l, colours(l)]], n, { hang: [["    ", ""]] })) };
    const { all } = folded, most = Math.max(0, all.length - room), at = Math.min(up && before != null ? up + Math.max(0, most - before) : up, most);
    frame(c, 0, 1, c.w, c.h - 2, { title: "The engine's log", right: [[`${lines.length.toLocaleString("en-US")} lines`, "dim"]], foot: at ? [[`↓ ${at} more`, "orange"]] : null });
    all.slice(most - at, most - at + room).forEach((l, i) => c.line(2, 2 + i, l, n));
    if (!all.length) c.line(3, 3, [["Nothing yet: the engine writes it from its start on.", "dim"]], n);
    return { up: at, most };
}
