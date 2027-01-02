// A screen as cells, so that frames, graphs and words can be laid over one another: each holds a sign, its style and its ground (theme.mjs). The screen takes it as lines (screen.mjs).
import { bare, cut, plain, signs, size } from "./text.mjs";

export class Cells {
    constructor(w, h) { Object.assign(this, { w, h, rows: Array.from({ length: h }, () => Array(w).fill(null)) }); }
    /** Words from a place on, as far as there is room, each control in them a dot: all that stands on the screen comes through here. Gives the column behind them. */
    put(x, y, words, style = "") {
        const row = this.rows[y];
        if (plain(words)) for (let i = 0; i < words.length; i++) this.lay(row, x++, 1, words[i], style);
        else for (const [sign, n] of signs(bare(words))) if (n) { this.lay(row, x, n, sign, style); x += n; }
        return x;
    }
    lay(row, x, n, sign, style) {
        if (!row || x < 0 || x + n > this.w) return;
        const on = row[x]?.on ?? "";
        if (row[x]?.t === "") row[x - 1] = { ...row[x - 1], t: " " }; // the second half of a sign of two columns: its first goes too
        if (row[x + n]?.t === "") row[x + n] = { ...row[x + n], t: " " };
        row[x] = { t: sign, style, on };
        if (n === 2) row[x + 1] = { t: "", style, on };
    }
    /** A line of pieces, [words, style] each, in at most `n` columns. */
    line(x, y, pieces, n = this.w - x) { for (const [words, style] of cut(pieces, n)) x = this.put(x, y, words, style); return x; }
    /** A line that ends before the column `x`. */
    right(x, y, pieces) { return this.line(x - size(pieces), y, pieces, size(pieces)); }
    ground(x, y, w, h, on) { for (let r = y; r < y + h; r++) for (let i = x; i < x + w; i++) if (this.rows[r] && i >= 0 && i < this.w) this.rows[r][i] = { t: " ", style: "", ...this.rows[r][i], on }; }
    lines() {
        return this.rows.map(row => {
            const out = [];
            let last = null;
            for (const cell of row) {
                const t = cell?.t ?? " ", style = cell ? (cell.on ? `${cell.style} ${cell.on}` : cell.style) : "";
                if (last && last[1] === style) last[0] += t; else if (t) out.push((last = [t, style]));
            }
            return out;
        });
    }
}
