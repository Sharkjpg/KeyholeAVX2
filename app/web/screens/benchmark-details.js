// The Benchmark tab's card "Details": a token's milliseconds and its picks from VRAM in each of the three runs, or of a model without experts its loads' seconds, when
// they were measured, and the report to share (app/bench.mjs, `report`).
import { el, put } from "../ui/dom.js";
import { issueForm } from "../issue.js";
import { RUNS } from "./benchmark-view.js";
import { shareRow } from "./benchmark-share.js";

/** The card: its `node`, and `draw(details)` with what benchmark-view.js says of it. */
export function detailsCard() {
    const when = el("span", { class: "card-note", "data-name": "benchmark-when" }), share = shareRow("benchmark", "It holds this PC's parts and these numbers, no folder or name of yours.");
    const rows = Array.from({ length: 4 }, () => { const head = el("th", { scope: "row" }), cells = RUNS.map(() => el("td", {})); return { head, cells, node: el("tr", {}, head, cells) }; });
    const node = el("section", { class: "card benchmark-details", "aria-label": "Details" },
        el("div", { class: "card-head" }, el("h2", {}, "Details"), when),
        el("table", { class: "benchmark-runs" }, el("thead", {}, el("tr", {}, el("td", {}), RUNS.map(r => el("th", { scope: "col" }, r.name)))), el("tbody", {}, rows.map(r => r.node))),
        share.node);
    return {
        node,
        draw(d) {
            put(when, d.when);
            put(when, d.title, "title");
            rows.forEach((r, i) => put(r.node, i >= d.rows.length, "hidden"));
            d.rows.forEach(([name, ...cells], i) => { put(rows[i].head, name); cells.forEach((words, n) => put(rows[i].cells[n], words)); });
            share.draw(d.report && { ...d.report, ...issueForm("benchmark.md", d.report.title, [d.report.text]) });
        },
    };
}
