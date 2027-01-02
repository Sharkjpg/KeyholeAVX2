// A model file's state and marks, as the Models screen lists them and the Start page shows the chosen one: its state on
// this PC (there, in another program's folder, a download to make, a download coming or queued, paused, failed, one to
// make here, being made, being checked) with what can be done (Use it; Download; Pause and Cancel; Resume or Retry, and
// Cancel; Make, and Stop), whether it fits this PC, and whether it is the fastest or the nearest the 8-bit file of those
// that fit (app/fit.mjs); and the line of the files that other programs have here.
import { ownOf } from "../figures.js";
import { el, number } from "../ui/dom.js";
import { post } from "../ui/page.js";

export const gb = n => (n < 1e8 ? `${Math.round(n / 1e6)} MB` : `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)} GB`);
const act = async (route, body, again) => { const answer = await post(route, body); again(answer.status === 200 ? "" : `${answer.error}.`); };
/** The page's view of a catalog item's file (app/models/download.mjs, `view`), by its id; a file of one's own is its own (app/app.mjs, `shownOwn`). */
export const itemOf = (app, id) => (app.models ?? []).find(i => i.id === id) ?? ownOf(app, id) ?? undefined;
/** Whether an item's download is under way or waits its turn. */
export { busy, jobShare } from "../figures.js";
export const coming = item => ["queued", "starting", "downloading"].includes(item?.job?.state) || (item?.job?.state === "checking" && !item.here);
/** A shard by its place in its file: "first part", "second part". */
export const partName = k => `${["first", "second", "third", "fourth"][k] ?? `${k + 1}th`} part`;
/** The parts of a file not here whose bytes this PC has already, which a download links to instead of fetching them
 *  (app/models/download.mjs): another file's of the list (`link`), or another program's (`from`); and the bytes left to
 *  fetch. */
export const linkedOf = item => (item?.shards ?? []).map((s, k) => ({ ...s, k })).filter(s => s.link || s.from);
export const toFetch = item => (item?.size ?? 0) - linkedOf(item).reduce((n, s) => n + s.size, 0);
/** Whether a file not here takes no download: all of it is on this PC already. */
export const usable = item => !!item && !item.here && item.shards.length > 0 && item.shards.every(s => s.here || s.link || s.from);
/** Those parts in words: "its second part is Qwen4-35B-A3B-UD-IQ4_XS's, already here", "it is in the Hugging Face cache,
 *  already here"; "" where there are none. */
export function alreadyHere(item) {
    const linked = linkedOf(item), place = s => (s.link ? `${s.link}'s` : `in ${s.from}`), places = [...new Set(linked.map(place))];
    if (!linked.length) return "";
    if (places.length === 1 && linked.length === item.shards.length) return `it is ${places[0]}, already here`;
    return `${places.map(at => { const parts = linked.filter(s => place(s) === at); return `its ${parts.map(s => partName(s.k)).join(" and ")} ${parts.length === 1 ? "is" : "are"} ${at}`; }).join(" and ")}, already here`;
}
/** What Download and Use it say of a file: what comes from its repository, and what is linked to. */
export const getWords = (item, id) => (usable(item) ? `Use ${id} as it is on this PC: ${alreadyHere(item)}. Its SHA-256 is checked, then it is linked to: nothing is downloaded, and it stays where it is. Where no link to another drive can be made, it is copied`
    : `Download ${id} from its repository, checked by its SHA-256${alreadyHere(item) ? `; ${alreadyHere(item)}, and linked to it: ${gb(toFetch(item))} to download` : ""}`);
/** The files that other programs have whole on this PC and Keyhole's folder has not, in a line with a button for each
 *  (`show(id)`) and, with `use`, one that takes them all; null where there are none. */
export function foundLine(app, show, use) {
    const ready = (app.models ?? []).filter(i => usable(i) && i.shards.some(s => s.from) && !coming(i));
    if (!ready.length) return null;
    const named = i => { const m = (app.catalog ?? []).find(x => x.extras.some(e => e.id === i.id)); return m ? `${m.extras.find(e => e.id === i.id).what} of ${m.name}` : i.id; };
    const shown = ready.length > 3 ? ready.slice(0, 2) : ready, places = [...new Set(ready.flatMap(i => i.shards.map(s => s.from)).filter(Boolean))].join(" and ");
    return el("p", { class: "notice models-found", "data-name": "models-found", role: "status" }, `Already on this PC, in ${places}: `,
        shown.map((i, k) => [k ? (k === shown.length - 1 && shown.length === ready.length ? " and " : ", ") : "", el("button", { type: "button", class: "link", "data-name": `found-${i.id}`, onclick: () => show(i.id) }, named(i))]),
        ready.length > shown.length ? ` and ${ready.length - shown.length} more` : "", ". No download needed. ",
        use && el("button", { type: "button", class: "btn small", "data-name": "use-found", title: "Check by the SHA-256 and link into Keyhole's folder: nothing is downloaded, and nothing moves", onclick: () => use(ready.map(i => i.id)) }, ready.length === 1 ? "Use it" : "Use them"));
}

/** Whether a download of a file stopped on its way: something of it came, and the file is not whole here, or what came is of a newer release of one that is. (An earlier release
 *  that is here may share parts with the newer one: those count as come, and nothing stopped.) */
export const halted = item => item?.got > 0 && (!item.here || item.part > 0);

/** A file's state and its buttons. A download shows its progress, Pause (what came is kept) and Cancel (what came is
 *  deleted); a queued one, its place, Pause (it leaves the queue) and Cancel; a paused or failed one, how much came,
 *  Resume or Retry, and Cancel. A check of a file that is here shows its progress and Stop. A file made on this PC
 *  shows its make (`madeState`). */
export function fileState(item, file, again) {
    const job = item?.job, whole = !!item?.here && !item.older; // an earlier release here comes again, as a file not here
    const button = (words, route, title) => el("button", { type: "button", class: "btn small", title, "data-name": `${words.toLowerCase().replaceAll(" ", "-")}-${file.id}`, onclick: () => act(route, { file: file.id }, again) }, words);
    const cancel = () => button("Cancel", "/api/app/cancel", "Stop the download and delete what came of it");
    if (file.checking) return el("span", { class: "file-state faint" }, "being checked");
    if (job?.state === "queued") {
        return el("span", { class: "file-state" }, el("span", { class: "small muted", title: "One file downloads at a time; the others wait in the order asked" }, job.place > 1 ? `queued, ${job.place - 1} before it` : "queued, next"),
            button("Pause", "/api/app/pause", "Take it out of the queue: what came of it is kept"), cancel());
    }
    if (job && ["starting", "downloading", "checking"].includes(job.state)) {
        const words = job.state === "checking" ? `checking: ${Math.round((100 * job.got) / Math.max(job.of, 1))}%` : job.state === "downloading" ? `${job.copy ? "copying: " : ""}${gb(item.got - item.part + job.got)} of ${gb(item.size)}${job.rate ? `, ${number(job.rate / 1e6)} MB/s` : ""}` : "starting…";
        return el("span", { class: "file-state" }, el("span", { class: "num small" }, words),
            whole ? button("Stop", "/api/app/pause", "Stop the check") : [button("Pause", "/api/app/pause", "Keep what came: Resume goes on from there"), cancel()]);
    }
    if (whole) return el("span", { class: "file-state" }, el("i", { class: "check-sign fine", "aria-hidden": "true" }), "on this PC");
    if (job?.state === "error") return el("span", { class: "file-state" }, el("span", { class: "bad-words small", title: job.error }, "failed"),
        button("Retry", "/api/app/download", "Download it again, from where it stopped"), item.got > 0 && cancel());
    if (halted(item)) return el("span", { class: "file-state" }, el("span", { class: "small muted" }, `paused at ${gb(item.got)} of ${gb(item.size)}`),
        button("Resume", "/api/app/download", "Go on from where it stopped"), cancel());
    if (item?.here && item.older) return el("span", { class: "file-state" }, el("span", { class: "small", title: file.news || "" }, "an earlier release"),
        button("Update", "/api/app/download", `${file.news || "A newer release is out"}. Download it over this one, checked by its SHA-256`));
    return el("span", { class: "file-state" }, usable(item) && el("span", { class: "small muted" }, "already on this PC"), button(usable(item) ? "Use it" : "Download", "/api/app/download", getWords(item, file.id)));
}

/** A catalog item's name as the screens say it: an extra by what it is, a file by its published name. */
export const nameOf = (app, id) => (app.catalog ?? []).flatMap(m => m.extras).find(x => x.id === id)?.what ?? id;
const UNDER_WAY = ["waiting", "making", "checking"];
/** Whether a file is being made now (app/models/make.mjs). */
export const making = app => UNDER_WAY.includes(app.make?.state);

/** A file made on this PC (app/models/make.mjs): being made (waiting for the rig, the engine's tensors as it writes
 *  them, then the check of its SHA-256), with Stop; one made from an earlier release of its source, with Make again once
 *  the source here is the newer release; else Make, where its source is here and the engine is stopped, or what it needs
 *  first. */
export function madeState(app, file, again) {
    const job = app.make?.id === file.id ? app.make : null, item = itemOf(app, file.id), source = itemOf(app, file.from);
    if (item?.here && !item.older) return el("span", { class: "file-state" }, el("i", { class: "check-sign fine", "aria-hidden": "true" }), "on this PC");
    if (job && UNDER_WAY.includes(job.state)) {
        const words = job.state === "waiting" ? "waiting for the rig" : job.state === "checking" ? `checking: ${Math.round((100 * job.got) / Math.max(job.of, 1))}%`
            : job.of ? `making: ${job.got} of ${job.of} tensors` : "making…";
        return el("span", { class: "file-state" }, el("span", { class: "num small" }, words),
            el("button", { type: "button", class: "btn small", "data-name": `stop-make-${file.id}`, title: "Stop the make: nothing of it is kept", onclick: () => act("/api/app/make-stop", {}, again) }, "Stop"));
    }
    const running = ["waiting", "starting", "loading", "ready", "stopping"].includes(app.phase), busy = making(app);
    if (item?.here) {
        if (!source?.here || source.older) return el("span", { class: "file-state" }, el("span", { class: "small" }, "an earlier release"), el("span", { class: "small faint" }, `update ${nameOf(app, file.from)} first`));
        return el("span", { class: "file-state" }, el("span", { class: "small" }, "an earlier release"), el("button", { type: "button", class: "btn small", "data-name": `make-${file.id}`, disabled: running || busy,
            title: running ? "Stop the engine first: making a file keeps every CPU thread busy" : busy ? "Another file is being made: one at a time" : `Make it again from ${nameOf(app, file.from)}'s newer release`,
            onclick: () => act("/api/app/make", { file: file.id, again: true }, again) }, "Make again"));
    }
    if (!source?.here) return el("span", { class: "file-state faint" }, `needs ${nameOf(app, file.from)} first`);
    if (source.older) return el("span", { class: "file-state faint" }, `update ${nameOf(app, file.from)} first`);
    return el("span", { class: "file-state" }, el("button", { type: "button", class: "btn small", "data-name": `make-${file.id}`, disabled: running || busy,
        title: running ? "Stop the engine first: making a file keeps every CPU thread busy" : busy ? "Another file is being made: one at a time" : `Make it from ${nameOf(app, file.from)}, with the engine`,
        onclick: () => act("/api/app/make", { file: file.id }, again) }, "Make"));
}

/** Whether the file fits this PC at its full speed, by app/fit.mjs's reckoning. */
export function fitMark(f) {
    if (!f || f.fits == null) return null;
    if (f.fits) return el("span", { class: "fit good" }, "fits this PC");
    if (f.more > 0) return el("span", { class: "fit warm", title: "This PC leaves the engine less RAM than the 8 GB it locks at least: it cannot load." }, `needs ${f.more} GB more RAM`);
    if (f.drive > 0) return el("span", { class: "fit", title: `Not every expert fits VRAM and RAM here (RAM would need ${f.need} GB; this PC leaves the engine ${f.room}): those held nowhere are read from the drive when a token picks them. Exact mode waits for them; never waiting stands in for them.` }, `reads ${f.drive} GB from the drive`);
    return null;
}

/** The records' tags of a file among those that fit this PC: the fastest, and the nearest the 8-bit file's output; and of the models with picks
 *  of their own, NemoChonk-Nano and Muse Glimmer, the file to begin with here and the fastest (app/fit/picks.mjs). */
export const tagsOf = (fits, id) => [
    Object.values(fits?.picks ?? {}).filter(p => p.begin === id && !p.least.length).map(p => el("span", { class: "tag good", title: "slower" in p ? "Of this model's files, the one with the least in RAM on this PC, and of those the largest that leaves the context its room" : !p.scored ? "The largest of this model's files whose experts this PC's memory holds, or nearly" : p.keeps ? "Of the files that this PC holds, the fastest that keeps 99% or more of the full model's score, by its makers' tests" : "This PC holds no file that keeps 99% of the full model's score: this one is the best of those it holds, by its makers' tests" }, "best for this PC")),
    Object.values(fits?.picks ?? {}).some(p => p.fastest === id) && el("span", { class: "tag good", title: Object.values(fits.picks).some(p => p.fastest === id && "slower" in p) ? "Of the files with the least in RAM on this PC, the smallest: every token reads all of it" : "Of the files that this PC holds, the one that wrote fastest on the reference PC" }, "fastest"),
    fits?.fastest === id && el("span", { class: "tag good", title: "Of the files that fit this PC, the one that wrote the same reply fastest (results/files.md, like for like)" }, "fastest"),
    fits?.nearest === id && el("span", { class: "tag good", title: "Of the files that fit this PC, the one whose output is nearest the 8-bit file's (results/files.md, the KL on a code reply)" }, "nearest the 8-bit file")];
