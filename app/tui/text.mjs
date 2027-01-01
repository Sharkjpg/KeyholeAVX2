// Text on a terminal: a line is a list of pieces, each [words, style] (theme.mjs names the styles), until the screen writes it. So a line can be
// measured, cut and wrapped with no codes in it, and a check reads it as words. What the model, a file or a command wrote passes `clean` first:
// a terminal obeys codes in what it is given (it can be told to move the cursor, or to show other words than stand there), so none of theirs reaches it.

const graphemes = new Intl.Segmenter("en", { granularity: "grapheme" });
// What takes two columns: Chinese, Japanese and Korean signs, full-width forms, and pictures shown in colour.
const WIDE = /^(?:[\u1100-\u115f\u2e80-\u303e\u3041-\u33ff\u3400-\u4dbf\u4e00-\u9fff\ua000-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe30-\ufe6f\uff00-\uff60\uffe0-\uffe6]|[\u{1f300}-\u{1faff}\u{20000}-\u{3fffd}]|\p{Emoji_Presentation})|\ufe0f/u;
// Signs of one column each that are never part of another: what is typed on a keyboard, and what the frames, bars and graphs are drawn with. Most words are of these alone, and need no search for their signs.
const PLAIN = /^[\x20-\x7e\xb7\u2013\u2019\u2026\u2039\u203a\u2190-\u2193\u2212\u2500-\u25fc\u276f\u2800-\u28ff]*$/;
export const plain = words => PLAIN.test(words);
const columns = sign => (WIDE.test(sign) ? 2 : /^[\p{M}\u200b-\u200d\u2060\ufeff]+$/u.test(sign) ? 0 : 1);

/** Words with nothing in them that a terminal would obey, or that would show in another order than it stands: a tab is spaces, a line's end stays, any other control a dot. */
export const clean = words => String(words ?? "").replace(/\r\n?/g, "\n").replace(/\t/g, "    ").replace(/[\x00-\x09\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/g, "·");
/** Words as their signs, each with the columns it takes. */
export const signs = words => (PLAIN.test(words) ? [...words].map(sign => [sign, 1]) : [...graphemes.segment(words)].map(g => [g.segment, columns(g.segment)]));
/** How many columns words take. */
export const wide = words => (PLAIN.test(words) ? words.length : [...graphemes.segment(words)].reduce((n, g) => n + columns(g.segment), 0));
export const size = line => line.reduce((n, [words]) => n + wide(words), 0);
export const words = line => line.map(([w]) => w).join("");

/** Words split where `n` columns are full: [what fits, the rest]. */
function split(text, n) {
    if (PLAIN.test(text)) return [text.slice(0, n), text.slice(n)];
    let at = 0, used = 0;
    for (const g of graphemes.segment(text)) {
        const c = columns(g.segment);
        if (used + c > n) break;
        [at, used] = [g.index + g.segment.length, used + c];
    }
    return [text.slice(0, at), text.slice(at)];
}
/** A line of at most `n` columns; where it was longer, its last one is "…". */
export function cut(line, n) {
    if (size(line) <= n) return line;
    const out = [];
    let left = n - 1;
    for (const [text, style] of line) {
        const [fits, rest] = split(text, left);
        out.push([fits, style]);
        left -= wide(fits);
        if (rest) break;
    }
    return n > 0 ? [...out, ["…", "dim"]] : [];
}
/** A line of exactly `n` columns. */
export const pad = (line, n, style = "") => { const c = cut(line, n), left = n - size(c); return left > 0 ? [...c, [" ".repeat(left), style]] : c; };
/** Two lines on one of `n` columns, the second at its end; the first is cut where both do not fit. */
export const ends = (left, right, n) => { const r = cut(right, n), l = cut(left, Math.max(0, n - size(r) - 1)); return [...l, [" ".repeat(Math.max(0, n - size(l) - size(r))), ""], ...r]; };

/** A line as lines of at most `n` columns, broken between words, and inside one that is longer than a line. `hang`: what each line but the first begins with.
 *  `exact`: broken where a line is full, with every space kept: code. */
export function wrap(line, n, { hang = [], exact = false } = {}) {
    const out = [[]], most = Math.max(4, n), indent = size(hang);
    let used = 0;
    const fresh = () => { out.push([...hang]); used = indent; };
    for (const [text, style] of line) {
        for (const piece of exact ? [text] : text.match(/ +|[^ ]+/g) ?? []) {
            let rest = piece;
            if (!exact && /^ /.test(piece)) {
                if (used + piece.length <= most) { if (used > indent || out.length === 1) { out.at(-1).push([piece, style]); used += piece.length; } }
                continue;
            }
            if (!exact && used + wide(rest) > most && used > indent) fresh();
            while (rest) {
                const [fits, more] = split(rest, most - used);
                if (!fits) { if (used <= indent) break; fresh(); continue; }
                out.at(-1).push([fits, style]);
                used += wide(fits);
                if ((rest = more)) fresh();
            }
        }
    }
    return out;
}
/** A line of pieces that hold line ends, as its lines. */
export function lines(pieces) {
    const out = [[]];
    for (const [text, style] of pieces) text.split("\n").forEach((part, i) => { if (i) out.push([]); if (part) out.at(-1).push([part, style]); });
    return out;
}
export const number = n => Math.round(n).toLocaleString("en-US");
