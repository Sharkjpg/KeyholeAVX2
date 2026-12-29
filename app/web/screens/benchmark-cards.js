// The Benchmark tab's card "Other graphics cards": what other PCs gave with the same file in the same test (app/cards.json), writing and reading a long
// prompt, a bar and its number each, the fastest writer first, and this PC among them.
import { el, fill, put } from "../ui/dom.js";
import { wide } from "./benchmark-work.js";

function row() {
    const name = el("th", { scope: "row" }), figures = [0, 1].map(() => { const bar = el("span", {}), got = el("span", {}); return { bar, got, node: el("td", {}, el("div", {}, el("span", { class: "benchmark-track", "aria-hidden": "true" }, bar), got)) }; });
    const node = el("tr", {}, name, figures.map(f => f.node));
    return { node, draw(r) { put(node, r.me ? "benchmark-me" : "", "className"); put(name, r.name); [r.writes, r.reads].forEach((words, i) => { put(figures[i].got, words); wide(figures[i].bar, r.shares[i]); }); } };
}

/** The card: its `node`, and `draw(cards, fast)` with what benchmark-view.js says of it; `fast`: this PC reads with Faster reading. */
export function othersCard() {
    const body = el("tbody", {}), table = el("table", { class: "benchmark-others" }, el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Card"), el("th", { scope: "col" }, "Writing"), el("th", { scope: "col" }, "Long prompt"))), body);
    const unit = el("span", { class: "card-note" }), none = el("p", { class: "muted small" });
    let rows = [];
    const node = el("section", { class: "card benchmark-cards", "aria-label": "Other graphics cards" }, el("div", { class: "card-head" }, el("h2", {}, "Other graphics cards"), unit), table, none);
    return {
        node,
        draw(c, fast) {
            put(unit, fast ? "tok/s, the same file; the others in exact mode" : "tok/s, the same file");
            put(none, c.note);
            put(table, !!c.note, "hidden");
            put(none, !c.note, "hidden");
            if (rows.length !== c.rows.length) { rows = c.rows.map(row); fill(body, rows.map(r => r.node)); }
            c.rows.forEach((r, i) => rows[i].draw(r));
        },
    };
}
