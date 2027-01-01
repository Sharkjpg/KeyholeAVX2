// The Benchmark tab's card "The engine at work": the map of the experts and the light in it (benchmark-map.js), the experts by tier, two bars (a token's
// milliseconds by GPU, CPU and drive, and where its experts were picked from), and a box with the text as it is written, the pieces of a prompt as they are
// read, or the verdict. The card is made once and its words are written in place, so that nothing in it moves while a run goes on. For a model without experts it has
// no map and no tiers of them, and the box takes their room.
import { el, fill, put } from "../ui/dom.js";
import { expertsMap } from "./benchmark-map.js";

const TIERS = ["vram", "ram", "drive"];
/** An element's width in percent, set where it is another. */
export const wide = (node, share) => { const width = `${share.toFixed(1)}%`; if (node.style.width !== width) node.style.width = width; };

/** A bar of three shares under its name and its figures. */
function bar() {
    const name = el("span", {}), words = el("span", { class: "benchmark-figures" }), parts = TIERS.map(tier => el("span", { class: `benchmark-${tier}` }));
    return {
        node: el("div", { class: "benchmark-shares" }, el("div", { class: "benchmark-between" }, name, words), el("div", { class: "benchmark-bar", "aria-hidden": "true" }, parts)),
        draw(b) {
            put(name, b.name);
            put(words, b.words.map(w => w.join(" ")).join("\u2003"));
            parts.forEach((part, i) => { const share = b.shares?.[i] ?? 0; put(part, !share, "hidden"); wide(part, share); });
        },
    };
}

/** The box: the reply's text with the newest pass's on a warm ground, the prompt's pieces, or a note of two lines. */
function box() {
    const before = el("span", {}), newest = el("span", { class: "benchmark-newest" }), text = el("div", { class: "benchmark-text", "aria-hidden": "true" }, el("div", {}, before, newest));
    const blocks = el("div", { class: "benchmark-blocks", "aria-hidden": "true" }), read = el("span", {}), pieces = el("div", { class: "benchmark-pieces" }, blocks, read);
    const lines = [el("p", {}), el("p", {})], note = el("div", { class: "benchmark-note", "data-name": "benchmark-note" }, lines), kinds = { text, pieces, note }, node = el("div", { class: "benchmark-box" }, text, pieces, note);
    return {
        node,
        draw(b) {
            for (const [kind, part] of Object.entries(kinds)) put(part, b.kind !== kind, "hidden");
            put(node, b.title ?? "", "title");
            if (b.kind === "text") { put(before, b.text); put(newest, b.newest); }
            if (b.kind === "pieces") {
                if (blocks.children.length !== b.blocks.length) fill(blocks, b.blocks.map(() => el("span", {})));
                b.blocks.forEach((state, i) => put(blocks.children[i], ["benchmark-done", "benchmark-now", ""][state], "className"));
                put(read, b.words);
            }
            if (b.kind === "note") { lines.forEach((line, i) => put(line, b.lines[i])); put(note, `benchmark-note${b.bad ? " bad" : ""}`, "className"); }
        },
    };
}

/** The card: its `node`, `draw(work)` with what benchmark-view.js says of it, and the map's `step`. */
export function workCard() {
    const map = expertsMap(), doing = el("span", { class: "card-note", "data-name": "benchmark-doing" }), slow = el("span", {}), last = el("span", {}), bars = [bar(), bar()], under = box();
    const tiers = TIERS.map(tier => { const name = el("span", {}), got = el("b", {}); return { node: el("span", {}, el("i", { class: `benchmark-${tier}`, "aria-hidden": "true" }), name, got), name, got }; });
    const experts = [el("div", { class: "benchmark-layers" }, el("div", { class: "benchmark-canvas" }, map.canvas), el("div", { class: "benchmark-between benchmark-scale" }, el("span", {}, "Layer 1"), slow, last)),
        el("div", { class: "benchmark-tiers" }, tiers.map(t => t.node), el("span", { class: "benchmark-of" }, "experts"))];
    const node = el("section", { class: "card benchmark-work", "aria-label": "The engine at work" },
        el("div", { class: "card-head" }, el("h2", {}, "The engine at work"), doing), experts, bars.map(b => b.node), under.node);
    let mapped = true; // whether the model shown has experts, and so a map
    return {
        node, step: (now, still) => mapped && map.step(now, still),
        draw(w) {
            mapped = !!w.tiers;
            experts.forEach(part => put(part, !mapped, "hidden"));
            put(doing, w.doing);
            if (mapped) {
                map.show(w);
                put(slow, w.slow);
                put(last, `Layer ${w.layers}`);
                w.tiers.forEach(([name, got], i) => { put(tiers[i].name, name); put(tiers[i].got, got); });
            }
            w.bars.forEach((b, i) => bars[i].draw(b));
            under.draw(w.box);
        },
    };
}
