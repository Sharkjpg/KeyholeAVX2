// The preview pane's Changes view: each write and edit of the conversation's to a file, and the person's own saves ("your
// edit"), newest first; the one chosen as its lines before and after (diff.js), unified or side by side, coloured as the
// file's code is. "Undo this edit" puts the file back as it was before that change; where that would take later changes
// with it, or remove the file, it asks first (host/changes.mjs says what it would take). "Copy the changes" copies the
// change as a unified diff.
import { hunks, unified } from "../diff.js";
import { paint } from "../text.js";
import { el, fill, marked, sign } from "../ui/dom.js";
import { page, post } from "../ui/page.js";
import { ask } from "./ask.js";
import { endingOf, many, sizeOf, when } from "./paths.js";

let layout = (() => { try { return localStorage.getItem("keyhole.pane.layout") === "split" ? "split" : "unified"; } catch { return "unified"; } })();

const coloured = (text, lang) => paint(text, lang).flatMap(([kind, piece]) => (kind ? [el("span", { class: "hl-" + kind }, marked(piece))] : marked(piece)));
/** What a change was, in a word: the model's write (new where there was no file), its edit, or the person's own. */
const named = c => (c.by === "you" ? "Your edit" : c.what === "Edit" ? "Edit" : c.before === null ? "Written, new" : "Written");
const counted = c => (!c.kept ? sizeOf(c.size ?? 0) : c.before === null ? many(c.lines ?? 0, "line") : [el("span", { class: "add" }, `+${c.add}`), " ", el("span", { class: "del" }, `−${c.del}`)]);

/** The rows of a change, unified: the old line's number, the new one's, the sign, the text. */
function unifiedRows(rows, lang) {
    return rows.map(r => r.t === "hunk" ? el("div", { class: "d-row d-hunk", role: "row" }, el("span", { role: "cell", class: "d-span" }, hunkWords(r)))
        : r.t === "skip" ? el("div", { class: "d-row d-skip", role: "row" }, el("span", { role: "cell", class: "d-span" }, `${many(r.n, "more line")}, unchanged`))
        : el("div", { class: "d-row " + { "=": "d-same", "-": "d-del", "+": "d-add" }[r.t], role: "row" },
            el("span", { role: "cell", class: "d-n" }, r.a ?? ""), el("span", { role: "cell", class: "d-n" }, r.b ?? ""),
            el("span", { role: "cell", class: "d-sign", "aria-label": { "=": "unchanged", "-": "taken away", "+": "put in" }[r.t] }, r.t === "=" ? "" : r.t === "-" ? "−" : "+"),
            el("span", { role: "cell", class: "d-t" }, coloured(r.text, lang))));
}
/** The rows side by side: what a hunk took away beside what it put in, line by line. */
function splitRows(rows, lang) {
    const out = [], side = (r, which) => (r ? [el("span", { role: "cell", class: "d-n" }, r[which]), el("span", { role: "cell", class: "d-t " + (r.t === "=" ? "" : r.t === "-" ? "d-del" : "d-add") }, coloured(r.text, lang))]
        : [el("span", { role: "cell", class: "d-n d-none" }), el("span", { role: "cell", class: "d-t d-none" })]);
    for (let i = 0; i < rows.length;) {
        const r = rows[i];
        if (r.t === "hunk" || r.t === "skip") { out.push(unifiedRows([r], lang)[0]); i++; continue; }
        if (r.t === "=") { out.push(el("div", { class: "d-row d-pair", role: "row" }, side(r, "a"), side({ ...r, t: "=" }, "b"))); i++; continue; }
        const del = [], add = [];
        while (rows[i]?.t === "-") del.push(rows[i++]);
        while (rows[i]?.t === "+") add.push(rows[i++]);
        for (let k = 0; k < Math.max(del.length, add.length); k++) out.push(el("div", { class: "d-row d-pair", role: "row" }, side(del[k], "a"), side(add[k], "b")));
    }
    return out;
}
/** A hunk's head: where it is in the old file and in the new, as "@@ lines 8 to 14 of the old file, 8 to 17 of the new @@". */
const hunkWords = r => {
    const lines = ([first, last]) => (first === last ? `${first}` : `${first} to ${last}`), none = ([first, last]) => last < first;
    const old = none(r.a) ? "nothing of the old file" : `${r.a[0] === r.a[1] ? "line" : "lines"} ${lines(r.a)} of the old file`;
    return `@@ ${old}, ${none(r.b) ? "nothing of the new" : `${none(r.a) ? (r.b[0] === r.b[1] ? "line " : "lines ") : ""}${lines(r.b)} of the new`} @@`;
};

/** The whole view of `tab` in the pane's `parts`; `ctx` is the pane's (pane.js). */
export function drawChanges(tab, parts, ctx) {
    const h = tab.history, list = h?.changes ?? [];
    const choose = (which, label) => el("button", { type: "button", "aria-pressed": String(layout === which), onclick: () => {
        layout = which;
        try { localStorage.setItem("keyhole.pane.layout", which); } catch {}
        ctx.redraw();
    } }, label);
    fill(parts.tools, el("div", { class: "segments", role: "group", "aria-label": "How the lines are laid out" }, choose("unified", "Unified"), choose("split", "Side by side")));
    fill(parts.status);
    if (!h) return fill(parts.body, el("p", { class: "pane-note" }, "Reading the changes…")), fill(parts.foot);
    if (!list.length) {
        fill(parts.body, el("p", { class: "pane-note" }, `This conversation did not change ${tab.path}: the model read it, or it was opened here. Its writes, its edits and yours show here as they come.`));
        return fill(parts.foot);
    }
    const c = list.find(x => x.id === tab.change) ?? list[0];
    tab.change = c.id;
    const chips = el("div", { class: "change-list", role: "group", "aria-label": `The changes to ${tab.path}, newest first` },
        list.map(x => el("button", { type: "button", class: "change-chip" + (x.undone ? " undone" : ""), "aria-pressed": String(x === c), "data-id": x.id,
            title: x.undone ? `Undone at ${when(x.undone)}` : "", onclick: () => { tab.change = x.id; ctx.redraw(); parts.body.querySelector(`[data-id="${CSS.escape(x.id)}"]`)?.focus(); } },
            el("b", {}, named(x)), el("span", { class: "num" }, when(x.at)), el("span", { class: "num counts" }, counted(x)), x.undone && el("span", { class: "undone-word" }, "undone"))));
    const lang = endingOf(tab.path);
    let lines;
    if (!c.kept) lines = el("p", { class: "pane-note" }, `${tab.path} was larger than 1 MB, or not text, ${c.after === undefined ? "after" : "before"} this change, so its text was not kept: there are no lines to show.`);
    else {
        const rows = hunks(c.before, c.after);
        lines = !rows.some(r => r.t !== "skip") ? el("p", { class: "pane-note" }, "No line changed.")
            : el("div", { class: "diff-table " + layout, role: "table", "aria-label": `Lines of ${tab.path} before and after the change at ${when(c.at)}` }, layout === "split" ? splitRows(rows, lang) : unifiedRows(rows, lang));
    }
    fill(parts.body, el("div", { class: "changes-view" }, chips, el("div", { class: "diff-scroll", tabIndex: 0, role: "region", "aria-label": "The change's lines" }, lines)));
    // The foot: undo this change, what that does, and the change as text.
    const busy = page.state.busy, removes = c.before === null;
    const undo = c.can && el("button", { type: "button", class: "btn small", "data-name": "undo-change", disabled: busy, title: busy ? "Stop the reply first: nothing is undone while the model works" : "",
        onclick: () => undoChange(tab, c, parts, ctx) }, sign("undo", 14), c.by === "you" ? "Undo your edit" : removes ? "Undo this write" : "Undo this edit");
    const says = c.undone ? `Undone at ${when(c.undone)}: ${tab.path} was put back as it was before this change.` : !c.can ? (c.kept ? "This change can be undone where the tools work in its folder." : "")
        : removes ? `Removes ${tab.path}: it was not there before ${when(c.at)}.` : `Puts ${tab.path} back as it was before ${when(c.at)}.`;
    const copy = c.kept && el("button", { type: "button", class: "btn small", onclick: () => navigator.clipboard.writeText(unified(tab.path, c.before, c.after)).then(() => ctx.say("Copied the change as a diff"), () => ctx.say("Not copied: the clipboard refused it")) }, "Copy the changes");
    fill(parts.foot, undo, el("span", { class: "foot-says" }, says), el("span", { class: "grow" }), copy);
}

/** Undoes a change, asking first where the host says it would take more than it (later changes, changes made outside the
 *  conversation, or the file itself). */
async function undoChange(tab, c, parts, ctx) {
    let answer = await post("/api/revert", { id: c.id });
    if (answer.status === 200 && !answer.done) {
        const more = [answer.later && `the ${many(answer.later, "later change")} of ${tab.path}`, answer.outside && "what was changed in it since outside this chat (by a command, or another program)"].filter(Boolean);
        const words = (more.length ? `Undoing this also takes away ${more.join(", and ")}.` : "") + (answer.removes ? ` ${tab.path} was not there before it, so the file is removed.` : "");
        const yes = await ask(parts.ask, words.trim(), [["undo", answer.removes ? "Remove the file" : "Undo them all", "risky"], ["keep", "Keep it as it is"]], "keep");
        if (yes !== "undo") return parts.foot.querySelector("[data-name=undo-change]")?.focus();
        answer = await post("/api/revert", { id: c.id, sure: true });
    }
    if (answer.status !== 200) return ctx.say(`Not undone: ${answer.error}.`);
    ctx.say(`${tab.path} is as it was before ${when(c.at)}`);
    await ctx.reload(tab);
    ctx.redraw();
}
