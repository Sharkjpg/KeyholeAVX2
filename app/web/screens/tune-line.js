// The Start page's line for the file chosen: "Tune for this card", which leads to the Benchmark tab's card (benchmark-tune.js), beside the state of
// that file's tune (tune.js), or how far the one under way is.
import { el, put } from "../ui/dom.js";
import { page, redraw } from "../ui/page.js";
import { fileOf, lineWords, progress, tuneOf, tuning } from "./tune.js";

const goes = job => `${job.check ? "re-checking" : "tuning"}, ${progress(job).count}`;

/** The line for the file of `word`, for every card a tune covers (a family whose shapes are built in may still tune); marked where a tune can matter
 *  (not tuned, unverified). Null where nothing is known, the file is one a tune does not cover, or another file is being tuned. */
export function tuneLine(app, word) {
    const t = tuneOf(page.state, word), job = tuning(app) ? app.tune.job : null;
    if (!t?.covers || (job && job.file !== fileOf(app, word)?.id)) return null;
    const lacks = !job && !["tuned", "checked", "built-in"].includes(t.state);
    return el("p", { class: `tune-line${lacks ? " start-lacks" : ""} muted small`, "data-name": "tune-line", "data-state": t.state },
        el("button", { type: "button", class: "link", "data-name": "tune-card", title: "This card's own kernel shapes for the file, on the Benchmark tab", onclick: () => redraw.benchmark(word, true) }, "Tune for this card"),
        " \u00b7 ", el("span", { class: "tune-words" }, job ? goes(job) : lineWords(t)), ".");
}

/** The progress of a run under way, written in place on the screen as it is. */
export function freshen(app) {
    const words = tuning(app) && document.querySelector("[data-name=tune-line] .tune-words");
    if (words) put(words, goes(app.tune.job));
}
