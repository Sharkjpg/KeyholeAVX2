// The Models screen's first band where the tab of a model without experts is shown, Muse Glimmer's: its files picked for this PC (app/fit/picks.mjs, `picksWhole`), as
// the other tabs' band has theirs (models-picks.js, models-picks-nano.js). The file to begin with, the fastest here and the larger one that is slower here,
// a tile a file: one that is several of them says so. Where none loads, what the one that needs the least lacks.
import { el, number } from "../ui/dom.js";
import { gb, itemOf } from "./files.js";
import { short } from "./models-shared.js";
import { wholeWords } from "./whole.js";

/** `m`: the model, `p`: its picks (`app.fits.picks`), `tile(kind, name, entry, tone, says)`: a pick's button (models-picks.js). Gives the band's parts under this PC's line. */
export function wholePicks(app, m, p, tile) {
    const by = app.fits?.byFile ?? {}, entryOf = id => m.files.find(e => e.id === id), note = words => el("p", { class: "picks-note", ...(!p.begin && { "data-name": "picks-none" }) }, words);
    if (!p.begin) {
        const known = m.files.map(e => by[e.id]).filter(f => f?.fits != null), [least] = known.sort((a, b) => a.short + a.more - b.short - b.more);
        return least ? [note(`No file of this model loads on this PC: the one that needs the least lacks ${[least.short > 0 && `${least.short} GB of VRAM`, least.more > 0 && `${least.more} GB of RAM`].filter(Boolean).join(" and ")}.`)] : [];
    }
    const roles = [["begin", "Best for this PC", "good"], ["fastest", "Fastest here", "good"], ["slower", "Larger, slower here", "warm"]].filter(([key]) => p[key]);
    const says = e => [gb(itemOf(app, e.id)?.size ?? 0), wholeWords(by[e.id]), itemOf(app, e.id)?.here ? "on this PC" : ""].filter(Boolean).join(" · ");
    return [el("div", { class: "model-picks" }, [...new Set(roles.map(([key]) => p[key]))].map(id => {
        const mine = roles.filter(([key]) => p[key] === id);
        return tile(mine.map(([, words], i) => (i ? words.replace(/^./, c => c.toLowerCase()) : words)).join(", "), mine[0][0], entryOf(id), mine[0][2], says(entryOf(id)));
    })), note(`${short(m, p.begin)}: ${by[p.begin].moved > 0 ? "the least of it lies in RAM here, and each GB there slows replies down" : m.files.length > 1 ? `the largest file that lies whole in this card's VRAM beside a context of ${number(Math.min(by[p.begin].inCard, 131072))}` : "it lies whole in this card's VRAM"}.`)];
}
