// What the model wrote, as lines: its Markdown read by the page's own reader (web/text.js), code in the page's colours.
import { paint, parse } from "../web/text.js";
import { clean, lines, pad, size, wrap } from "./text.mjs";

const inl = (nodes, style = "") => nodes.flatMap(n => (typeof n === "string" ? [[n, style]] : n.t === "code" ? [[n.text, `code ${style}`.trim()]] : n.t === "math" ? [[n.written, `italic ${style}`.trim()]]
    : n.t === "a" ? [...inl(n.inl, `link under ${style}`.trim()), ...(words(n.inl) === n.href ? [] : [[` (${n.href})`, "dim"]])] : inl(n.inl, `${n.t === "b" ? "bold" : "italic"} ${style}`.trim())));
const words = nodes => nodes.map(n => (typeof n === "string" ? n : n.text ?? n.written ?? words(n.inl))).join("");
const flow = (pieces, n, hang) => lines(pieces).flatMap(line => wrap(line, n, hang && { hang }));

/** Code in the colours of `lang`: of each of its lines the lines of at most `n` columns that it takes; `numbered`: with its number before it. */
export const codeLines = (text, lang, n, numbered = false) => lines(paint(clean(text).replace(/\n$/, ""), lang).map(([kind, t]) => [t, kind]))
    .map((line, i) => wrap(line, numbered ? n - 5 : n, { exact: true }).map((part, k) => (numbered ? [[k ? "     " : `${String(i + 1).padStart(3)}  `, "faint"], ...part] : part)));
export const code = (text, lang, n) => codeLines(text, lang, n).flat();
function table({ head, rows }, n) {
    const all = [head, ...rows].map(row => row.map(c => inl(c))), many = head.length, most = head.map((_, i) => Math.max(1, ...all.map(r => size(r[i] ?? []))));
    const room = n - 3 * (many - 1), fair = Math.max(4, Math.floor(room / many)), total = most.reduce((a, b) => a + b, 0);
    const wides = total <= room ? most : most.map(w => Math.min(w, Math.max(fair, Math.floor((w * room) / total))));
    return all.flatMap((row, k) => {
        const cells = wides.map((w, i) => wrap(row[i] ?? [], w)), high = Math.max(...cells.map(c => c.length));
        const drawn = Array.from({ length: high }, (_, y) => cells.flatMap((c, i) => [...(i ? [[" │ ", "faint"]] : []), ...pad((c[y] ?? []).map(([t, s]) => [t, k ? s : `bold ${s}`.trim()]), wides[i])]));
        return k ? drawn : [...drawn, [[wides.map(w => "─".repeat(w)).join("─┼─"), "faint"]]];
    });
}
function block(b, n) {
    if (b.t === "p") return flow(inl(b.inl), n);
    if (b.t === "h") return flow(inl(b.inl, b.n < 3 ? "bold orange" : "bold"), n);
    if (b.t === "hr") return [[["─".repeat(Math.min(n, 40)), "faint"]]];
    if (b.t === "math") return flow([[b.written, "italic"]], n);
    if (b.t === "code") return [...(b.lang ? [[["  " + b.lang, "faint"]]] : []), ...code(b.text, b.lang, n - 4).map(line => [["  ▏ ", "faint"], ...line])];
    if (b.t === "quote") return b.blocks.flatMap(x => block(x, n - 2)).map(line => [["▎ ", "dim"], ...line.map(([t, s]) => [t, s || "grey"])]);
    if (b.t === "table") return table(b, n);
    return b.items.flatMap((item, i) => {
        const mark = b.t === "ol" ? `${(b.start ?? 1) + i}. ` : "• ";
        return item.flatMap(x => block(x, n - mark.length)).map((line, k) => [[k ? " ".repeat(mark.length) : mark, "orange"], ...line]);
    });
}
/** A reply's text as lines of at most `n` columns, a blank one between its blocks. */
export const prose = (text, n) => parse(clean(text)).flatMap((b, i) => [...(i ? [[]] : []), ...block(b, n)]);
