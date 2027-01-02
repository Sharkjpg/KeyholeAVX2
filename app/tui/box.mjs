// The message box: what is typed, over as many lines as it needs, with its cursor, and the messages sent before.
import { clean, wide } from "./text.mjs";

const graphemes = new Intl.Segmenter("en", { granularity: "grapheme" });
export function box() {
    let text = "", at = 0, back = -1, kept = "";
    const sent = [];
    const before = () => { const from = Math.max(0, at - 40), g = [...graphemes.segment(text.slice(from, at))].at(-1); return g ? from + g.index : 0; }, after = () => at + ([...graphemes.segment(text.slice(at, at + 40))][0]?.segment.length ?? 0);
    /** Where the word before the cursor begins, the spaces behind it passed over. */
    const word = () => { let i = at; while (i && /\s/.test(text[i - 1])) i--; while (i && /\S/.test(text[i - 1])) i--; return i; };
    const put = words => { text = text.slice(0, at) + words + text.slice(at); at += words.length; };
    const set = words => { text = words; at = words.length; };
    return {
        get text() { return text; }, set, put: words => put(clean(words)),
        take() { const words = text; if (words.trim() && sent.at(-1) !== words) sent.push(words); [text, at, back] = ["", 0, -1]; return words; },
        /** A key it takes; false where it does nothing with it. */
        key(name) {
            if (name === "left") at = before(); else if (name === "right") at = after();
            else if (name === "ctrl-left") at = word();
            else if (name === "ctrl-right") { const m = /^\s*\S+/.exec(text.slice(at)); at = m ? at + m[0].length : text.length; }
            else if (name === "home") at = at && text.lastIndexOf("\n", at - 1) + 1; else if (name === "end") { const e = text.indexOf("\n", at); at = e < 0 ? text.length : e; }
            else if (name === "back") { const b = before(); text = text.slice(0, b) + text.slice(at); at = b; } else if (name === "delete") text = text.slice(0, at) + text.slice(after());
            else if (name === "ctrl-w") { const b = word(); text = text.slice(0, b) + text.slice(at); at = b; }
            else if (name === "ctrl-u") { text = text.slice(at); at = 0; } else if (name === "ctrl-k") text = text.slice(0, at);
            else if (name === "newline") put("\n");
            else if (name === "ctrl-p" || name === "ctrl-n") {
                if (back < 0) kept = text;
                back = name === "ctrl-p" ? Math.min(sent.length - 1, back + 1) : Math.max(-1, back - 1);
                set(back < 0 ? kept : sent[sent.length - 1 - back]);
            } else return false;
            return true;
        },
        /** Its lines at `n` columns, at most `most` of them, those around the cursor; and the cursor's place in them. */
        lines(n, most) {
            const rows = [];
            let cursor = [0, 0], from = 0;
            for (const line of text.split("\n")) {
                let row = "", used = 0, start = from;
                for (const g of graphemes.segment(line)) {
                    const c = wide(g.segment);
                    if (used + c > n) { rows.push(row); [row, used, start] = ["", 0, from + g.index]; }
                    if (from + g.index === at) cursor = [rows.length, used];
                    row += g.segment; used += c;
                }
                if (at === from + line.length) cursor = [rows.length, used];
                rows.push(row);
                from += line.length + 1;
            }
            const top = Math.max(0, Math.min(cursor[0] - most + 1, rows.length - most), cursor[0] >= most ? cursor[0] - most + 1 : 0);
            return { rows: rows.slice(top, top + most), cursor: [cursor[0] - top, Math.min(cursor[1], n - 1)] };
        },
    };
}
