// Two texts compared line by line, as the preview pane's Changes view shows a change (pane/changes.js) and as the host
// counts a change's lines (host/changes.mjs). Myers' algorithm on the lines between the texts' common start and end;
// where the two differ in more than LIMIT lines, the rest of that middle is taken as taken away and put in whole, which
// is what it then is to a reader. These functions touch no document: the host runs them in Node.

const LIMIT = 1000; // the most differing lines the search looks through before it takes the rest as replaced

/** A text's lines: a last line's end makes no empty line after it; no text, or an empty one, has none. */
export const linesOf = text => {
    if (!text) return [];
    const lines = String(text).replaceAll("\r\n", "\n").split("\n");
    if (lines.length > 1 && lines.at(-1) === "") lines.pop();
    return lines;
};

/** The steps that make `b` of `a`, both lists of lines, in the order of the texts: ["=", i, j] a line both have (a's
 *  i, b's j), ["-", i, -1] a line of a's taken away, ["+", -1, j] a line of b's put in. */
export function steps(a, b) {
    let head = 0, tail = 0;
    while (head < a.length && head < b.length && a[head] === b[head]) head++;
    while (tail < a.length - head && tail < b.length - head && a[a.length - 1 - tail] === b[b.length - 1 - tail]) tail++;
    const out = [];
    for (let i = 0; i < head; i++) out.push(["=", i, i]);
    for (const step of middle(a.slice(head, a.length - tail), b.slice(head, b.length - tail), head)) out.push(step); // one at a time: a call takes some 100,000 arguments, and a file of 1 MB may have more lines
    for (let k = tail; k > 0; k--) out.push(["=", a.length - k, b.length - k]);
    return out;
}

/** Myers' shortest edit script between the parts `a` and `b`, which begin at line `at` of both texts. */
function middle(a, b, at) {
    const n = a.length, m = b.length, whole = () => [...a.map((x, i) => ["-", at + i, -1]), ...b.map((x, j) => ["+", -1, at + j])];
    if (!n || !m) return whole();
    const max = Math.min(n + m, LIMIT), v = new Int32Array(2 * max + 3), off = max + 1, trace = [];
    for (let d = 0; d <= max; d++) {
        trace.push(v.slice(off - d - 1, off + d + 2)); // the furthest points of the rounds before, for the way back
        for (let k = -d; k <= d; k += 2) {
            let x = k === -d || (k !== d && v[off + k - 1] < v[off + k + 1]) ? v[off + k + 1] : v[off + k - 1] + 1, y = x - k;
            while (x < n && y < m && a[x] === b[y]) { x++; y++; }
            v[off + k] = x;
            if (x >= n && y >= m) return back(trace, n, m, at);
        }
    }
    return whole();
}

/** The way back from the end through each round's furthest points: the steps in their order. */
function back(trace, x, y, at) {
    const out = [];
    for (let d = trace.length - 1; d > 0; d--) {
        const v = trace[d], k = x - y, get = i => v[i + d + 1]; // the round's points, from k = -d - 1 on
        const prev = k === -d || (k !== d && get(k - 1) < get(k + 1)) ? k + 1 : k - 1, px = get(prev), py = px - prev;
        while (x > px && y > py) { x--; y--; out.push(["=", at + x, at + y]); }
        if (prev === k + 1) { y--; out.push(["+", -1, at + y]); } else { x--; out.push(["-", at + x, -1]); }
    }
    while (x > 0 && y > 0) { x--; y--; out.push(["=", at + x, at + y]); }
    return out.reverse();
}

/** How many lines a change put in and took away. */
export function counts(before, after) {
    const s = steps(linesOf(before), linesOf(after));
    return { add: s.filter(x => x[0] === "+").length, del: s.filter(x => x[0] === "-").length };
}

/** A change as its hunks: the lines it touched, with up to `context` unchanged lines around them. Gives rows:
 *  { t: "hunk", a: [first, last], b: [first, last] } (lines counted from 1; [0, -1] where a side has none there),
 *  { t: "=", a, b, text }, { t: "-", a, text }, { t: "+", b, text }, and { t: "skip", n } for unchanged lines left out. */
export function hunks(before, after, context = 3) {
    const a = linesOf(before), b = linesOf(after), s = steps(a, b), rows = [];
    const changed = s.map((x, i) => (x[0] !== "=" ? i : -1)).filter(i => i >= 0);
    if (!changed.length) return a.length ? [{ t: "skip", n: a.length }] : [];
    const runs = []; // runs of changed steps near enough to share their context (a single line left out between two is not)
    for (const i of changed) {
        const run = runs.at(-1);
        if (run && i - run[1] <= 2 * context + 2) run[1] = i; else runs.push([i, i]);
    }
    let shown = 0; // the steps drawn so far
    for (const [first, last] of runs) {
        const from = Math.max(0, first - context), to = Math.min(s.length - 1, last + context), part = s.slice(from, to + 1);
        const side = k => { const lines = part.filter(x => x[k] >= 0).map(x => x[k] + 1); return lines.length ? [lines[0], lines.at(-1)] : [0, -1]; };
        if (from > shown) rows.push({ t: "skip", n: from - shown });
        rows.push({ t: "hunk", a: side(1), b: side(2) });
        for (const [mark, i, j] of part) rows.push(mark === "=" ? { t: "=", a: i + 1, b: j + 1, text: a[i] } : mark === "-" ? { t: "-", a: i + 1, text: a[i] } : { t: "+", b: j + 1, text: b[j] });
        shown = to + 1;
    }
    if (shown < s.length) rows.push({ t: "skip", n: s.length - shown });
    return rows;
}

/** A change as the text of a unified diff, for the clipboard. `before` null: the file was not there. */
export function unified(name, before, after) {
    const range = ([first, last]) => (last < first ? `${first},0` : `${first},${last - first + 1}`);
    return [`--- ${before === null ? "/dev/null" : "a/" + name}`, `+++ b/${name}`, ...hunks(before, after).flatMap(r => (r.t === "hunk" ? [`@@ -${range(r.a)} +${range(r.b)} @@`]
        : r.t === "skip" ? [] : [(r.t === "=" ? " " : r.t) + r.text]))].join("\n") + "\n";
}
