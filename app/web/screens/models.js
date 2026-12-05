// The Models screen: the folder the model files are in, and each model's files by their published names, its extras
// under them with what each gives, and what can be done to one (screens/files.js): download it, pause, resume or cancel,
// check it by its SHA-256, write its large shards anew where the drive has slowed on them, delete it. A file made on
// this PC from another says how it is made, with the command where one makes it. Under them, what this PC has besides,
// as the host's look found it.
import { el } from "../ui/dom.js";
import { page, post, redraw } from "../ui/page.js";
import { fileState, fitMark, gb, tagsOf } from "./files.js";
import { card, checkRows, checkSummary, drawn, head, isFile } from "./parts.js";

let drawnFor = "", said = "", sure = "";
const minutes = s => (s < 90 ? `${Math.max(5, Math.round(s / 5) * 5)} s` : `${Math.round(s / 60)} minutes`);
const again = words => { said = words; drawnFor = ""; redraw.screens(); };
const act = async (route, body) => { const answer = await post(route, body); again(answer.status === 200 ? "" : `${answer.error}.`); };

/** A file's or an extra's row: whether it is here, what it is, its packing, its size, its state and what can be done. */
function row(app, entry, extra) {
    const item = (app.models ?? []).find(i => i.id === entry.id), job = item?.job, running = ["waiting", "starting", "loading", "ready", "stopping"].includes(app.phase);
    const anew = app.rewrite?.id === entry.id ? app.rewrite : null, busy = job && ["starting", "downloading", "checking"].includes(job.state);
    const tools = item?.here && !busy && [
        !entry.made && el("button", { type: "button", class: "btn small quiet", title: "Read each shard and compare its SHA-256 with the repository's", onclick: () => act("/api/app/verify", { file: entry.id }) }, "Check"),
        !entry.made && item.size > 1e9 && el("button", { type: "button", class: "btn small quiet", disabled: running, title: running ? "Stop the engine first: it reads these files" : `On some drives a model's file reads at half speed after some days; written anew in order it reads at its full rate again (about ${minutes((item.size / 1e9) * 2.5)})`,
            onclick: () => act("/api/app/rewrite", { file: entry.id }) }, "Write anew"),
        el("button", { type: "button", class: "btn small quiet", disabled: running, title: running ? "Stop the engine first" : "Delete the file's shards from this PC", "data-name": "delete-" + entry.id,
            onclick: () => { if (sure !== entry.id) { sure = entry.id; again(said); return setTimeout(() => { if (sure === entry.id) { sure = ""; again(said); } }, 3000); } sure = ""; act("/api/app/delete", { file: entry.id }); } }, sure === entry.id ? "Delete it?" : "Delete")];
    const words = anew && ["waiting", "copying", "checking"].includes(anew.state) ? `${anew.state === "waiting" ? "waiting for the rig" : anew.state === "copying" ? `copying ${anew.file} in order` : `checking the copy: ${Math.round((100 * anew.got) / Math.max(anew.of, 1))}%`}`
        : anew?.state === "done" ? "written anew: the next load says how fast the drive reads it" : anew?.state === "error" ? anew.error : job?.state === "error" ? job.error : "";
    // What an extra gives, and how a file made on this PC is made while it is not here: its words, then its command
    // and the folder to run it in.
    const how = entry.made && !item?.here && entry.how && [el("p", {}, entry.how),
        entry.make && [el("p", { class: "muted" }, "With it there, run this in ", el("code", { class: "path" }, item?.folder ?? ""), ":"), el("pre", { class: "make" }, el("code", {}, entry.make))]];
    const more = (extra && entry.about) || how ? el("div", { class: "file-more small" }, extra && entry.about && el("p", { class: "muted" }, entry.about), how) : null;
    return el("li", { class: "file" + (item?.here ? " here" : "") + (entry.checking ? " checking" : ""), "data-file": entry.id },
        el("span", { class: "check-sign " + (item?.here ? "fine" : item?.got ? "some" : "none"), title: item?.here ? "on this PC" : item?.got ? "partly downloaded" : "not on this PC" }),
        el("span", { class: "file-what" }, el("b", {}, extra ? entry.what : entry.id), !extra && el("span", { class: "file-quant" }, ` · ${entry.quant}`), !extra && [" ", tagsOf(app.fits, entry.id)]),
        el("span", { class: "file-size num" }, gb(item?.size ?? 0)),
        el("span", { class: "file-do" }, !extra && fitMark(app.fits?.byFile?.[entry.id]), item?.here && !busy ? null : fileState(item, extra ? { ...entry, modes: [] } : entry, again), tools,
            anew && ["waiting", "copying", "checking"].includes(anew.state) && el("button", { type: "button", class: "btn small", onclick: () => act("/api/app/rewrite-stop") }, "Stop")),
        more,
        words && el("span", { class: "file-said small " + (job?.state === "error" || anew?.state === "error" ? "bad-words" : "muted") }, words));
}

export function drawModels(root) {
    const app = page.state.app, s = app.settings, lines = app.checks?.lines ?? [];
    const key = [JSON.stringify(app.checks), s.models, app.phase, JSON.stringify(app.models), JSON.stringify(app.fits), JSON.stringify(app.rewrite), said, sure, app.rewrite?.state === "copying" && Math.floor(Date.now() / 1000)].join("|");
    if (key === drawnFor && root.dataset.screen === "models") return; // drawn already, and the screen is still this one
    [drawnFor, root.dataset.screen] = [key, "models"];
    const rest = lines.filter(l => !isFile(l)), drive = lines.find(l => l.what === "The model's file");
    const folder = app.models?.[0]?.folder?.replace(/[\\/][^\\/]+$/, "") ?? (s.models || "models beside Keyhole");
    const here = (app.models ?? []).filter(i => i.here && (app.catalog ?? []).some(m => m.files.some(f => f.id === i.id)));
    drawn(root,
        head("Models", "The model files the engine reads: each checked by its SHA-256 when it comes, from its repository at the revision Keyhole was built with. The Start page lists those on this PC, with their modes.",
            el("button", { type: "button", class: "btn", "data-name": "pick-models", onclick: async () => {
                const answer = await post("/api/app/pick", { from: s.models || "" });
                if (answer.folder) return act("/api/app/settings", { set: { models: answer.folder } });
                again(answer.status === 200 ? "" : `${answer.error}.`); // a dialog closed without a choice says nothing
            } }, "Change folder…")),
        el("p", { class: "models-folder" }, el("span", {}, "In"), el("code", { class: "path", title: folder }, folder), el("span", {}, `· ${here.length} ${here.length === 1 ? "file" : "files"} here, ${gb(here.reduce((n, i) => n + i.size, 0))}`)),
        said && el("p", { class: "notice bad", role: "alert" }, said),
        drive && drive.ok === false && el("p", { class: "notice warm" }, el("b", {}, "The drive: "), drive.says, ". Write the model's files anew below."),
        (app.catalog ?? []).map(m => el("section", { class: "card model", "aria-label": m.name },
            el("div", { class: "card-head" }, el("h2", {}, m.name), el("span", { class: "card-note" }, `${m.files.length} files`)),
            el("p", { class: "model-about" }, m.about),
            el("ul", { class: "files" }, m.files.map(f => row(app, f, false)), m.extras.map(x => row(app, x, true))))),
        card("This PC", null, checkSummary(app), rest.length > 0 && checkRows(rest)));
}
