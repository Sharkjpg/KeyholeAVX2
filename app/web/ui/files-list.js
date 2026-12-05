// The side bar's Files: what this conversation wrote or edited in its folder, newest first, each with what happened to it
// last and when, and a button for its text and one for its changes; the files it only read, folded under "Read, not
// changed"; and how many it read outside its folder, which do not open here. A file opens in the preview pane
// (pane/pane.js). The list is built again only when what it shows has changed, so that a button that has the focus keeps it
// while the host's events come.
import { shownKey } from "../pane/pane.js";
import { keyOf, kindOf, many, previewOf, sizeOf, when } from "../pane/paths.js";
import { base, el, fill, sign } from "./dom.js";
import { page, post, redraw } from "./page.js";

export const filesBox = el("div", { class: "side-files", role: "tabpanel", id: "side-files", "aria-labelledby": "side-tab-files", tabIndex: -1 });
let drawnFor = "", readOpen = false, said = "";

/** What happened to a file last, in a few words: new, written, edited, your edit, undone, removed; its lines or its size;
 *  what the last change put in and took away; how many changes it had. */
function meta(f) {
    const size = f.lines != null ? many(f.lines, "line") : f.size != null ? sizeOf(f.size) : "";
    const counts = f.add != null && (f.add || f.del) && [el("span", { class: "add" }, `+${f.add}`), " ", el("span", { class: "del" }, `−${f.del}`)];
    const parts = f.gone ? ["removed", f.count > 1 && many(f.count, "change")]
        : f.undone ? [`undone, ${when(f.at)}`, many(f.count, "change")]
        : f.by === "you" ? [`your edit ${when(f.at)}`, counts, f.count > 1 && many(f.count, "change")]
        : f.what === "Edit" ? [`edited ${when(f.at)}`, counts, f.count > 1 && many(f.count, "change")]
        : f.made && f.count === 1 ? ["new", size, when(f.at)] : [`written ${when(f.at)}`, size, f.count > 1 && many(f.count, "change")];
    return parts.filter(Boolean).flatMap((part, i) => (i ? [" · ", part] : [part]));
}
const small = (icon, label, act, disabled) => el("button", { type: "button", class: "icon-btn fl-act", "aria-label": label, title: label, disabled, onclick: act }, sign(icon, 15));

export function drawFiles() {
    const files = page.state.files, here = shownKey();
    const key = JSON.stringify([files, here, page.state.chat.id, new Date().toDateString(), said]);
    if (key === drawnFor) return;
    drawnFor = key;
    if (!files) return fill(filesBox);
    const can = files.here, had = filesBox.contains(document.activeElement) ? document.activeElement.dataset.key : null;
    const open = (path, view) => () => { document.body.classList.remove("show-side"); redraw.open?.(path, { view }); }; // the bar brought over the pane, or the chat, folds back
    const row = f => {
        const shown = keyOf(f.path) === here, kind = kindOf(f.path).kind;
        return el("li", { class: "fl-row" + (shown ? " here" : "") + (f.gone ? " gone" : "") },
            el("span", { class: "kind kind-" + kind, "aria-hidden": "true" }, sign("file", 16)),
            el("button", { type: "button", class: "fl-open", "data-key": "open:" + f.path, "aria-current": shown ? "true" : null, title: f.path, disabled: !can, onclick: open(f.path) },
                el("span", { class: "fl-name" }, f.path), el("span", { class: "fl-meta" }, meta(f))),
            el("span", { class: "fl-acts" }, previewOf(f.path) && small("eye", `${f.path} as it is`, open(f.path, "preview"), !can || f.gone),
                small("code", `The text of ${f.path}`, open(f.path, "code"), !can || f.gone), small("changes", `The changes to ${f.path}`, open(f.path, "changes"), !can)));
    };
    const folder = files.folder ? base(files.folder) : "";
    fill(filesBox,
        el("div", { class: "files-head" }, sign("folder", 14), el("span", { class: "files-folder", title: files.folder }, folder),
            el("button", { type: "button", class: "btn small", "data-key": "reveal", title: `Open ${folder} in Explorer`, onclick: async () => {
                const answer = await post("/api/reveal", {});
                said = answer.status === 200 ? "" : `Not opened: ${answer.error}.`;
                drawFiles();
            } }, "Open folder")),
        said && el("p", { class: "notice bad", role: "alert" }, said),
        !can && el("p", { class: "notice warm" }, `This conversation was held in ${files.folder}. Its files open here when the app works in that folder.`),
        el("h2", {}, "Changed in this chat"),
        files.changed.length ? el("ul", { class: "fl-list", "aria-label": "Files this conversation changed, newest first" }, files.changed.map(row))
            : el("p", { class: "muted files-none" }, "Nothing yet. What the model writes or edits in this folder shows here, newest first, and opens beside the chat."),
        files.read.length > 0 && el("details", { class: "files-read", open: readOpen, ontoggle: e => { readOpen = e.target.open; } },
            el("summary", {}, "Read, not changed ", el("span", { class: "num faint" }, String(files.read.length))),
            el("ul", { class: "fl-list read" }, files.read.map(path => el("li", { class: "fl-row read" + (keyOf(path) === here ? " here" : "") },
                el("span", { class: "kind kind-" + kindOf(path).kind, "aria-hidden": "true" }, sign("file", 14)),
                el("button", { type: "button", class: "fl-open", "data-key": "read:" + path, "aria-current": keyOf(path) === here ? "true" : null, title: path, disabled: !can, onclick: open(path) },
                    el("span", { class: "fl-name" }, path)))))),
        el("p", { class: "files-foot" }, "A file opens beside the chat; the engine's panel folds while it is open. ",
            files.outside ? `Read outside ${folder}: ${many(files.outside, "file")}, which ${files.outside === 1 ? "does" : "do"} not open here.` : `Files outside ${folder}: none.`));
    if (had) filesBox.querySelector(`[data-key="${CSS.escape(had)}"]`)?.focus();
}
redraw.files = drawFiles;
