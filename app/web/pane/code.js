// The preview pane's Code view: a file's text, coloured as the replies' code is (text.js), its lines numbered, wrapped
// or not, copied whole; while the model writes the file, its text as it comes, the view following its end until the
// person scrolls up. It is read only until "Edit": then the text is the person's to change, the bar says "Editing", and
// Save (Ctrl+S) and Cancel (Esc) end it, Cancel asking first where changes would be lost. A save never goes over a
// change it has not seen (host/changes.mjs): where the file changed meanwhile, the view says so and the person keeps
// their text, written over the other, or takes the other and drops theirs. Nothing is overwritten unasked either way.
import { paint } from "../text.js";
import { el, fill, marked } from "../ui/dom.js";
import { post } from "../ui/page.js";
import { ask } from "./ask.js";
import { endingOf, kindOf, many, sizeOf } from "./paths.js";

const PLAIN = 200e3; // a text being edited is coloured as it is typed up to this many characters; a longer one is shown plain
const stored = (key, value) => { try { if (value === undefined) return localStorage.getItem(key); localStorage.setItem(key, value); } catch {} return null; };
let wrap = stored("keyhole.pane.wrap") === "1";

/** A text's lines as coloured pieces, [kind, text] each: a piece that runs over lines (a comment) is cut at their ends. */
function coloured(text, lang) {
    const lines = [[]];
    for (const [kind, piece] of paint(text, lang)) piece.split("\n").forEach((part, i) => { if (i) lines.push([]); if (part) lines.at(-1).push([kind, part]); });
    if (lines.length > 1 && !lines.at(-1).length) lines.pop(); // the last line's end makes no line after it
    return text ? lines : [];
}
const pieces = line => line.flatMap(([kind, text]) => (kind ? [el("span", { class: "hl-" + kind }, marked(text))] : marked(text)));

/** The text the view shows: the file's, or, while the model writes it, what has come of the call (after the file's
 *  text where the call adds to its end). */
export const shownText = tab => (tab.live ? (tab.live.append ? tab.file?.text ?? "" : "") + tab.live.content : tab.file?.text ?? "").replaceAll("\r\n", "\n");

/** The rows of the view brought to `text`: a line that is as it was keeps its node, so a file being written is built
 *  again only where it grew. The rows are walked along with the lines, never asked for by their number, which the browser counts from the
 *  first one again after every change: 40,000 lines took 15 s so. */
function rows(view, text, lang) {
    const lines = coloured(text, lang), keys = lines.map(line => JSON.stringify(line)), box = view.lines, fresh = document.createDocumentFragment();
    let next = box.firstChild;
    keys.forEach((key, i) => {
        const was = next;
        next = was && was.nextSibling;
        if (view.keys[i] === key) return;
        const row = el("div", { class: "ln" }, el("span", { class: "t" }, pieces(lines[i])));
        if (was) box.replaceChild(row, was); else fresh.append(row);
    });
    while (next) { const gone = next; next = gone.nextSibling; gone.remove(); }
    box.append(fresh);
    view.keys = keys;
    box.style.setProperty("--digits", String(Math.max(2, String(keys.length).length)));
    return keys.length;
}

/** The whole view of `tab` in the pane's `parts` (status, tools, body, foot); `ctx` is the pane's (pane.js). */
export function drawCode(tab, parts, ctx) {
    if (tab.edit) return drawEdit(tab, parts, ctx);
    const f = tab.file, kind = kindOf(tab.path), live = !!tab.live;
    const copy = el("button", { type: "button", class: "btn small", disabled: !(f?.text ?? live), onclick: () => {
        navigator.clipboard.writeText(shownText(tab)).then(() => ctx.say("Copied the text of " + tab.path), () => ctx.say("Not copied: the clipboard refused it"));
    } }, "Copy");
    const wrapped = el("button", { type: "button", class: "btn small", "aria-pressed": String(wrap), title: "Long lines wrap at the pane's edge", onclick: () => {
        wrap = !wrap;
        stored("keyhole.pane.wrap", wrap ? "1" : "0");
        wrapped.setAttribute("aria-pressed", String(wrap));
        tab.view_?.scroller.classList.toggle("wrap", wrap);
    } }, "Wrap");
    const can = !live && !tab.snippet && typeof f?.text === "string" && ctx.here();
    const edit = el("button", { type: "button", class: "btn small", "data-name": "edit", disabled: !can,
        title: live ? "The model is writing this file" : tab.snippet ? "A reply's code block is no file: copy it, or ask the model to write it to one" : can ? "Change the text yourself; nothing is saved until you choose Save" : "Only a text file of this folder, of at most 1 MB, is edited here",
        onclick: () => startEdit(tab, ctx) }, "Edit");
    fill(parts.tools, edit, wrapped, copy);
    fill(parts.status, live && [el("span", { class: "lamp write", "aria-hidden": "true" }), el("span", { class: "live-count" }, "")]);
    if (!f && !live) return fill(parts.body, el("p", { class: "pane-note" }, "Reading the file…")), fill(parts.foot);
    if (!live && (f.missing || f.large || f.binary || f.error)) {
        const words = f.error ? `${tab.path} does not open here: ${f.error}.` : f.missing ? `${tab.path} is not there: it was removed, or it is not written yet.`
            : f.large ? `${tab.path} is ${sizeOf(f.size)}: larger than the 1 MB the pane shows.` : `${tab.path} is binary (${sizeOf(f.size)}): it is not text, so it is not shown here.`;
        fill(parts.body, el("div", { class: "pane-note" }, el("p", {}, words), (f.large || f.binary) && el("button", { type: "button", class: "btn small", onclick: () => ctx.reveal(tab.path) }, "Show it in its folder")));
        return fill(parts.foot, el("span", {}, kind.name), f.size != null && el("span", {}, sizeOf(f.size)));
    }
    const view = { keys: [], lines: el("div", { class: "code-lines" }) };
    view.scroller = el("div", { class: "code-view" + (wrap ? " wrap" : ""), tabIndex: 0, role: "region", "aria-label": `The text of ${tab.path}` }, view.lines);
    view.scroller.addEventListener("scroll", () => { if (tab.live) tab.follow = view.scroller.scrollHeight - view.scroller.scrollTop - view.scroller.clientHeight < 3; footLive(tab, parts); }, { passive: true });
    tab.view_ = view;
    fill(parts.body, view.scroller);
    fill(parts.foot, el("span", {}, kind.name), el("span", {}, "UTF-8"), el("span", { class: "foot-lines" }), el("span", { class: "foot-size" }), el("span", { class: "grow" }), el("span", { class: "foot-live" }));
    growCode(tab, parts);
    if (tab.live && tab.follow !== false) view.scroller.scrollTop = view.scroller.scrollHeight;
}

/** The view brought to the text it shows now, as the model writes the file: the rows that changed, the count of lines,
 *  and the end followed while the view is at it. */
export function growCode(tab, parts) {
    const view = tab.view_;
    if (!view?.scroller.isConnected) return;
    const s = view.scroller, end = s.scrollHeight - s.scrollTop - s.clientHeight < 3, text = shownText(tab);
    const count = rows(view, text, endingOf(tab.path));
    if (!count) view.lines.replaceChildren(el("div", { class: "pane-empty" }, tab.live ? "Nothing written yet." : "The file is empty."));
    if (tab.live && end && tab.follow !== false) s.scrollTop = s.scrollHeight;
    const lines = parts.foot.querySelector(".foot-lines"), size = parts.foot.querySelector(".foot-size"), counted = parts.status.querySelector(".live-count");
    if (lines) lines.textContent = many(count, "line");
    if (size) size.textContent = tab.live ? "" : sizeOf(tab.file?.size ?? 0);
    if (counted) counted.textContent = tab.live?.state === "asking" ? `${many(count, "line")}, not written yet: the model asks you first` : tab.live?.state === "writing" ? `Writing… ${many(count, "line")} so far` : `${many(count, "line")}, being saved`;
    footLive(tab, parts);
}
/** The foot's word on following the end while the file is written. */
function footLive(tab, parts) {
    const where = parts.foot.querySelector(".foot-live");
    if (where) where.textContent = !tab.live ? "" : tab.follow === false ? "Scrolled up: the view stays here. At the end it follows again." : "Follows the end while it is written";
}

// Editing.
function startEdit(tab, ctx) {
    const f = tab.file;
    if (typeof f?.text !== "string") return;
    const original = f.text.replaceAll("\r\n", "\n");
    const top = tab.view_?.scroller.scrollTop ?? 0;
    tab.edit = { base: f.sum, original, since: Date.now(), conflict: null, top };
    ctx.redraw();
    tab.edit.input?.focus({ preventScroll: true });
}
const dirty = tab => !!tab.edit && tab.edit.input && tab.edit.input.value !== tab.edit.original;

function drawEdit(tab, parts, ctx) {
    const e = tab.edit, lang = endingOf(tab.path);
    if (!e.input) {
        e.input = el("textarea", { class: "code-input", spellcheck: false, autocomplete: "off", autocapitalize: "off", wrap: "off", value: e.original, "aria-label": `The text of ${tab.path}, to change`,
            "aria-describedby": "pane-edit-keys" });
        e.under = el("pre", { class: "code-under", "aria-hidden": "true" }, el("code"));
        e.gutter = el("div", { class: "code-gutter", "aria-hidden": "true" });
        let frame = 0;
        const paintSoon = () => { if (!frame) frame = requestAnimationFrame(() => { frame = 0; colour(tab); }); };
        e.input.addEventListener("input", () => { paintSoon(); state(tab, parts); });
        e.input.addEventListener("scroll", () => place(tab), { passive: true });
        e.input.addEventListener("keydown", event => {
            if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") { event.preventDefault(); save(tab, parts, ctx); }
            else if (event.key === "Escape" && !event.isComposing) { event.preventDefault(); event.stopPropagation(); cancel(tab, parts, ctx); }
        });
        requestAnimationFrame(() => { e.input.scrollTop = e.top; place(tab); });
    }
    const plain = e.original.length > PLAIN;
    const stage = el("div", { class: "code-stage" + (plain ? " plain" : "") }, e.under, e.input);
    // Who changed it, as the conversation's record says now: the folder's watch may tell of a change before the record does,
    // and the pane draws this again when the record comes.
    const model = e.conflict && ctx.modelSince(tab, e.since);
    const conflict = e.conflict && el("div", { class: "pane-conflict", role: "alert" },
        el("p", {}, `${model ? "The model changed" : "Something else changed"} ${tab.path} while you were editing it${model ? "" : " (a command, or another program)"}. `
            + (e.conflict.gone ? "The file is gone. " : "") + "Nothing is saved until you choose: keep your text, written over theirs (theirs stays in Changes, where it can be put back), or take theirs and drop yours."),
        el("div", { class: "pane-conflict-buttons" },
            el("button", { type: "button", class: "btn small", "data-name": "keep-mine", onclick: () => save(tab, parts, ctx, e.conflict.sum) }, "Keep mine"),
            el("button", { type: "button", class: "btn small", "data-name": "take-theirs", onclick: () => takeTheirs(tab, ctx) }, "Take theirs")));
    fill(parts.body, el("div", { class: "code-edit" }, conflict, el("div", { class: "code-box" }, e.gutter, stage)));
    fill(parts.tools, el("button", { type: "button", class: "btn small", "data-name": "cancel", onclick: () => cancel(tab, parts, ctx) }, "Cancel"),
        el("button", { type: "button", class: "btn small primary", "data-name": "save", onclick: () => save(tab, parts, ctx) }, "Save"));
    fill(parts.foot, el("span", {}, kindOf(tab.path).name), el("span", { class: "foot-lines" }), el("span", { class: "grow" }), el("span", { id: "pane-edit-keys" }, "Ctrl+S saves · Esc cancels"));
    colour(tab);
    state(tab, parts);
}
/** The coloured text under the field and the numbers beside it, after each change of the text. */
function colour(tab) {
    const e = tab.edit;
    if (!e?.input) return;
    const text = e.input.value, count = text.split("\n").length;
    if (text.length <= PLAIN) fill(e.under.firstChild, pieces(paint(text, endingOf(tab.path))), "\n");
    if (e.counted !== count) { e.counted = count; e.gutter.textContent = Array.from({ length: count }, (x, i) => i + 1).join("\n"); }
    place(tab);
}
/** The coloured text and the numbers moved with the field's scroll. */
function place(tab) {
    const e = tab.edit;
    if (!e?.input) return;
    e.under.style.transform = `translate(${-e.input.scrollLeft}px, ${-e.input.scrollTop}px)`;
    e.gutter.style.transform = `translateY(${-e.input.scrollTop}px)`;
}
/** The bar's word while editing: "Editing", and whether there are changes not saved; the count of lines. */
function state(tab, parts) {
    const e = tab.edit, changed = dirty(tab);
    fill(parts.status, el("span", { class: "badge editing" }, "Editing"), changed && el("span", { class: "unsaved" }, "not saved"));
    const save = parts.tools.querySelector("[data-name=save]"), lines = parts.foot.querySelector(".foot-lines");
    if (save) save.disabled = !changed && !e.conflict;
    if (lines) lines.textContent = many(e.input.value.split("\n").length, "line");
}

/** Saves the person's text over the text it was made from (`base`); see the head of this file for what else may happen. */
async function save(tab, parts, ctx, base = tab.edit?.base) {
    const e = tab.edit;
    if (!e || e.saving) return false;
    e.saving = true;
    const answer = await post("/api/save", { path: tab.path, text: e.input.value, base });
    e.saving = false;
    if (answer.status !== 200) { ctx.say(`Not saved: ${answer.error}.`); return false; }
    if (!answer.done) {
        e.conflict = { sum: answer.sum, gone: !answer.sum };
        ctx.redraw();
        return false;
    }
    tab.edit = null;
    await ctx.reload(tab);
    ctx.say(`Saved ${tab.path}`);
    ctx.redraw();
    ctx.focusView();
    return true;
}
/** The file as it is now, the person's text dropped. */
async function takeTheirs(tab, ctx) {
    tab.edit = null;
    await ctx.reload(tab);
    ctx.say(`${tab.path} as it is now; your changes were dropped`);
    ctx.redraw();
    ctx.focusView();
}
/** Cancel, or Esc: editing ends; changes not saved are dropped only when the person says so. */
async function cancel(tab, parts, ctx) {
    if (dirty(tab) && (await ask(parts.ask, `Drop your changes to ${tab.path}? They are not saved.`, [["drop", "Drop them", "risky"], ["stay", "Keep editing"]], "stay")) !== "drop") return tab.edit?.input.focus();
    tab.edit = null;
    ctx.redraw();
    ctx.focusView();
}

/** Before the person leaves the file being edited (another file, another view, the pane closed, another conversation):
 *  where changes are not saved, asks whether to save them, drop them, or stay. Gives whether to go on. */
export async function leaveCode(tab, parts, ctx) {
    if (!tab?.edit) return true;
    if (!dirty(tab)) { tab.edit = null; return true; }
    const answer = await ask(parts.ask, `Your changes to ${tab.path} are not saved.`, [["save", "Save them", "primary"], ["drop", "Drop them", "risky"], ["stay", "Keep editing"]], "stay");
    if (answer === "save") return save(tab, parts, ctx);
    if (answer === "drop") { tab.edit = null; return true; }
    tab.edit.input.focus();
    return false;
}

/** After the file was read again while it is being edited: whether it changed under the person's text. */
export function checkEdit(tab, fresh, ctx) {
    const e = tab.edit;
    if (!e || e.saving) return;
    const now = fresh.sum ?? "", was = e.conflict?.sum ?? e.base;
    if (now === e.base) { if (e.conflict) { e.conflict = null; ctx.redraw(); } return; }
    if (e.conflict && now === was) return;
    e.conflict = { sum: now, gone: !!fresh.missing };
    ctx.redraw();
}
export const editing = tab => !!tab?.edit;
