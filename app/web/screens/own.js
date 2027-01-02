// A file of one's own on the Start card (engine.js): another maker's file of a model that Keyhole runs, a fine-tune, an uncensored copy. It is chosen from the same list
// as the files of the catalog and started with the same choices; what it has of its own is here. Adding one (`addFile`, which the Models screen has too) is one step: the
// file dialog, and the engine reads its header and says which model it is. Under it the files that it would be started with (`ownRows`): the draft model or drafting
// head and the vision file, which the engine finds by itself beside it or in the models' folder, and the n-gram table, which a fine-tune of Qwen's often leaves out; each can
// be named by hand, in the fold that "Change" opens. The host keeps them (app/settings.mjs, `own`) and what the engine said of each (app/models/own.mjs).
import * as F from "../figures.js";
import { base, el } from "../ui/dom.js";
import { post } from "../ui/page.js";
import { gb } from "./files.js";
import { fitBlock } from "./models-detail.js";
import { packing } from "./models-shared.js";
import { isWhole, wholeBlock } from "./whole.js";

let busy = "", form = null, wrong = "";
/** Whether the file dialog is open, or the engine reads a file. */
export const adding = () => busy === "add";

/** The file dialog, or the `file` that is known already, then the engine's look at it. Gives its word, "" where none was chosen, and what was wrong in words. `from`:
 *  where the dialog opens. */
export async function addFile({ from = "", file = "" } = {}) {
    if (busy) return { word: "", said: "" };
    busy = "add";
    try {
        const answer = await post("/api/app/own-add", { from, file });
        return answer.status === 200 ? { word: answer.word, said: "" } : { word: "", said: `Not added: ${answer.error}.` };
    } finally { busy = ""; }
}

const headOf = file => (F.dense(file.like) ? "draft model" : "drafting head");
/** What a file is started with, as [what it is, its file's name or that there is none]: its draft model or drafting head, its vision file, and its n-gram table where that
 *  is a file apart. Where the engine found none the card says further down what that costs, with its download (engine.js, `lacks`). */
function beside(file) {
    const { own, said } = file, name = f => base(f).replace(/\.gguf(_file)?$/i, ""), none = off => (off ? "none" : "none found");
    return [[headOf(file), said.mtp?.file ? name(said.mtp.file) : none(own.mtp === "off")], ["vision file", said.vision?.fits ? name(said.vision.file) : none(own.vision === "off")], own.ple && ["n-gram table", name(own.ple)]].filter(Boolean);
}

/** The rows of a file of one's own under its line: what the engine reads of it, what it is started with, and the fold that changes that. `again()` draws the screen anew;
 *  `gone()`: it was taken off the list. */
export function ownRows(app, file, again, gone) {
    const { own, said } = file, open = form?.id === own.id, set = patch => { form = { ...form, ...patch }; wrong = ""; again(); };
    const change = () => { form = open ? null : { ...own }; wrong = ""; again(); };
    /** The file dialog for a file that stands beside it, `what` it is (app.mjs, PICKS), at the one named now or at the model. */
    async function choose(what, now, then) {
        if (busy) return;
        busy = "dialog";
        const answer = await post("/api/app/pick", { file: true, what, from: now && now !== "off" ? now : own.model });
        busy = "";
        if (answer.status !== 200) wrong = `${answer.error}.`;
        else if (answer.file) return then(answer.file);
        again();
    }
    async function save(next = form) {
        const answer = await post("/api/app/own-save", { own: next });
        wrong = answer.status === 200 ? "" : `${answer.error}.`;
        if (answer.status === 200) form = null;
        again();
    }
    async function forget() {
        const answer = await post("/api/app/own-delete", { id: own.id });
        if (answer.status !== 200) { wrong = `${answer.error}.`; return again(); }
        form = null;
        gone();
    }
    const table = said?.ple?.status === "missing" && el("p", { class: "start-lacks notice warm", "data-name": "own-table" }, "Its n-gram table is missing: a fine-tune often leaves it out, for it never changes it. Any file of Qwen4-35B-A3B that has it will do. ",
        el("button", { type: "button", class: "link", "data-name": "own-ple-fix", onclick: () => choose("ple", "", ple => save({ ...own, ple })) }, "Choose the table…"));
    return [table,
        el("div", { class: "field-row own-with" }, el("span", {}, "With"), el("p", { class: "own-beside small" },
            said?.mtp ? beside(file).map(([what, words]) => [`${what} `, el("b", {}, words), " · "]) : el("span", { class: "muted" }, app.checking === own.id ? "the engine reads its header… · " : ""),
            el("button", { type: "button", class: "link", "data-name": "own-change", "aria-expanded": String(open), onclick: change }, open ? "Close" : "Change…"))),
        open && edit(set, choose, save, forget, file)];
}

let refused = { id: "", says: "", phase: "" }; // why a file was not taken off the list, in its panel, while the engine is as it was then: it is the one that runs
/** The Models screen's panel of a file of one's own, as a file of the list has one (models-detail.js): what it is, where it lies, and how it fits this PC.
 *  `start()`: the Start page with it chosen; `asked(off)`: it was to be taken off the list, and is off it or not. */
export function ownPanel(app, file, start, asked) {
    const fact = (what, ...says) => [el("dt", {}, what), el("dd", {}, says)], fit = app.fits?.byFile?.[file.id], lacks = app.starts?.[file.id]?.error, no = refused.id === file.id && refused.phase === app.phase && refused.says;
    const forget = async () => {
        const answer = await post("/api/app/own-delete", { id: file.own.id }), off = answer.status === 200;
        refused = { id: file.id, says: off ? "" : `${answer.error}.`, phase: app.phase };
        asked(off);
    };
    return el("aside", { class: "file-panel", "data-panel": file.id, "aria-label": `${file.name}: its state and what can be done` },
        el("div", { class: "file-panel-head" }, el("span", { class: "panel-kind" }, file.family || "Your file"), el("h2", {}, file.name)),
        el("div", { class: "panel-do" }, el("button", { type: "button", class: "btn primary", "data-name": "own-start", disabled: !file.here, title: "To the Start page, with this file chosen", onclick: start }, "Start…"),
            el("span", { class: "file-tools" }, el("button", { type: "button", class: "btn small quiet", "data-name": "own-remove", title: "Take it off this list. The file itself stays where it is", onclick: forget }, "Remove from the list"))),
        (no || lacks) && el("p", { class: "file-said small bad-words" }, no || `${lacks}.`),
        isWhole(file.fit) ? wholeBlock(fit ?? {}, app.pc?.gpu) : fitBlock(file, fit),
        el("dl", { class: "panel-facts" },
            file.size > 0 && fact("Size on disk", el("span", { class: "num" }, gb(file.size))),
            file.quant && fact("Packing", el("span", { class: "file-quant" }, packing(file.quant))),
            file.said?.mtp && beside(file).map(([what, words]) => fact(what.replace(/^./, c => c.toUpperCase()), words)),
            fact("File", el("span", { class: "num", title: file.path }, file.path))));
}

/** The fold that "Change" opens: the file's name, and the files that it is started with. */
function edit(set, choose, save, forget, file) {
    const path = (key, label, what) => el("div", { class: "field-row" }, el("span", {}, label), el("div", { class: "folder-row" },
        el("input", { type: "text", class: "path", "data-name": `own-${key}`, value: form[key], title: form[key], spellcheck: false, placeholder: key === "ple" ? "the model's own" : "the file's whole path", "aria-label": label, onchange: e => set({ [key]: e.target.value.trim() }) }),
        el("button", { type: "button", class: "btn", "data-name": `own-pick-${key}`, onclick: () => choose(what, form[key], at => set({ [key]: at })) }, "Choose…")));
    const three = (name, label, now, to) => el("div", { class: "field-row" }, el("span", {}, label), el("div", { class: "segments", role: "group", "aria-label": label },
        [["default", "Find it"], ["custom", "A file…"], ["off", "None"]].map(([v, words]) => el("button", { type: "button", "data-name": `own-${name}-${v}`, "aria-pressed": String(now === v), onclick: () => to(v) }, words))));
    const sees = form.vision === "off" ? "off" : form.vision ? "custom" : "default";
    return el("div", { class: "own form", "data-name": "own-edit" },
        el("div", { class: "field-row" }, el("span", {}, "File"), el("code", { class: "own-at", title: file.path }, file.path)),
        el("label", { class: "field-row" }, el("span", {}, "Name"), el("input", { type: "text", "data-name": "own-name", value: form.name, maxLength: 64, spellcheck: false, "aria-label": "The file's name here", onchange: e => set({ name: e.target.value.trim() }) })),
        three("mtp", headOf(file).replace(/^d/, "D"), form.mtp, v => (v === "custom" ? choose("mtp", form.mtpFile, at => set({ mtp: "custom", mtpFile: at })) : set({ mtp: v, mtpFile: "" }))),
        form.mtp === "custom" && path("mtpFile", "Its file", "mtp"),
        three("vision", "Vision file", sees, v => (v === "custom" ? choose("vision", form.vision, at => set({ vision: at })) : set({ vision: v === "off" ? "off" : "" }))),
        sees === "custom" && path("vision", "Its file", "vision"),
        !F.dense(file.like) && path("ple", "N-gram table", "ple"),
        el("div", { class: "own-go" },
            el("button", { type: "button", class: "btn primary", "data-name": "own-save", onclick: () => save() }, "Save"),
            el("button", { type: "button", class: "btn danger", "data-name": "own-delete", title: "Take it off this list. The file itself stays where it is", onclick: forget }, "Remove from the list"),
            el("span", { class: "go-words", role: "status" }, wrong)));
}
