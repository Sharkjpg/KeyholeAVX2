// A model file's state and marks, as the Models screen lists them and the Start page shows the chosen one: its state on
// this PC (there, a download to make, a download coming, paused, failed, made here, being checked) with what can be done
// (Download; Pause and Cancel; Resume or Retry, and Cancel), whether it fits this PC, and whether it is the fastest or
// the nearest the 8-bit file of those that fit (app/fit.mjs).
import { el, number } from "../ui/dom.js";
import { post } from "../ui/page.js";

export const gb = n => (n < 1e8 ? `${Math.round(n / 1e6)} MB` : `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)} GB`);
const act = async (route, body, again) => { const answer = await post(route, body); again(answer.status === 200 ? "" : `${answer.error}.`); };

/** A file's state and its buttons. A download shows its progress, Pause (what came is kept) and Cancel (what came is
 *  deleted); a paused or failed one, how much came, Resume or Retry, and Cancel. A check of a file that is here shows
 *  its progress and Stop. A file made on this PC has no button: the Models screen says how it is made. */
export function fileState(item, file, again) {
    const job = item?.job, whole = !!item?.here;
    const button = (words, route, title) => el("button", { type: "button", class: "btn small", title, "data-name": `${words.toLowerCase()}-${file.id}`, onclick: () => act(route, { file: file.id }, again) }, words);
    const cancel = () => button("Cancel", "/api/app/cancel", "Stop the download and delete what came of it");
    if (file.checking) return el("span", { class: "file-state faint" }, "being checked");
    if (job && ["starting", "downloading", "checking"].includes(job.state)) {
        const words = job.state === "checking" ? `checking: ${Math.round((100 * job.got) / Math.max(job.of, 1))}%` : job.state === "downloading" ? `${gb(item.got - item.part + job.got)} of ${gb(item.size)}${job.rate ? `, ${number(job.rate / 1e6)} MB/s` : ""}` : "starting…";
        return el("span", { class: "file-state" }, el("span", { class: "num small" }, words),
            whole ? button("Stop", "/api/app/pause", "Stop the check") : [button("Pause", "/api/app/pause", "Keep what came: Resume goes on from there"), cancel()]);
    }
    if (whole) return el("span", { class: "file-state" }, el("i", { class: "check-sign fine", "aria-hidden": "true" }), "on this PC");
    if (file.made) return el("span", { class: "file-state faint" }, "to be made on this PC");
    if (job?.state === "error") return el("span", { class: "file-state" }, el("span", { class: "bad-words small", title: job.error }, "failed"),
        button("Retry", "/api/app/download", "Download it again, from where it stopped"), item.got > 0 && cancel());
    if (item?.got > 0) return el("span", { class: "file-state" }, el("span", { class: "small muted" }, `paused at ${gb(item.got)} of ${gb(item.size)}`),
        button("Resume", "/api/app/download", "Go on from where it stopped"), cancel());
    return el("span", { class: "file-state" }, button("Download", "/api/app/download", `Download ${file.id} from its repository, checked by its SHA-256`));
}

/** Whether the file fits this PC at its full speed, by app/fit.mjs's reckoning. */
export function fitMark(f) {
    if (!f || f.fits == null) return null;
    if (f.fits) return el("span", { class: "fit good" }, "fits this PC");
    if (f.more > 0) return el("span", { class: "fit warm", title: "This PC leaves the engine less RAM than the 8 GB it locks at least: it cannot load." }, `needs ${f.more} GB more RAM`);
    if (f.drive > 0) return el("span", { class: "fit", title: `Not every expert fits VRAM and RAM here (RAM would need ${f.need} GB; this PC leaves the engine ${f.room}): those held nowhere are read from the drive when a token picks them. Exact mode waits for them; never waiting stands in for them.` }, `reads ${f.drive} GB from the drive`);
    return null;
}

/** The records' tags of a file among those that fit this PC: the fastest, and the nearest the 8-bit file's output. */
export const tagsOf = (fits, id) => [
    fits?.fastest === id && el("span", { class: "tag good", title: "Of the files that fit this PC, the one that wrote the same reply fastest (results/quants.md, like for like)" }, "fastest"),
    fits?.nearest === id && el("span", { class: "tag good", title: "Of the files that fit this PC, the one whose output is nearest the 8-bit file's (results/quants.md, the KL on a code reply)" }, "nearest the 8-bit file")];
