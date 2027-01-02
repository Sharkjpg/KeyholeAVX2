// What the screens share: a screen's head, a card, the list of what this PC has (app/checks.mjs, as the host found
// it), and the screens' drawing that keeps the focus and the scroll where they were.
import { el, fill } from "../ui/dom.js";
import { drew, whenFree } from "../ui/hold.js";
import { post } from "../ui/page.js";

/** A screen's head: its title, a line under it, and its buttons on the right. */
export const head = (title, lede, ...actions) => el("div", { class: "screen-head" },
    el("div", {}, el("h1", {}, title), lede && el("p", { class: "lede" }, lede)), el("div", { class: "actions" }, actions));
/** A card: a heading (with a note beside it) over what it holds. */
export const card = (title, note, ...body) => el("section", { class: "card" }, title && el("div", { class: "card-head" }, el("h2", {}, title), note && el("span", { class: "card-note" }, note)), body);

/** Where `e` stands under `root`: the place of each element on the way down, as a key that a drawing of the same screen
 *  finds again (`at`). */
const placeOf = (root, e) => {
    const way = [];
    for (; e && e !== root; e = e.parentElement) way.push(Array.prototype.indexOf.call(e.parentElement.children, e));
    return way.reverse().join(".");
};
const at = (root, place) => place.split(".").reduce((e, i) => e?.children[+i], root);

// The field that the person types in, from its first letter until what it holds is given (Enter, or the focus goes). A drawing would take the field away, and the browser
// then gives what stands in it so far: the 2 of a 28, which its rule refuses. So the newest drawing waits for it (`late`). The settings' filter gives each letter by itself.
let typed = null, late = null;
document.addEventListener("input", e => { if (e.target.matches("textarea, input:not([type=checkbox], [type=search])")) typed = e.target; }, true);
for (const name of ["change", "focusout"]) document.addEventListener(name, e => { if (e.target === typed) typed = null; }, true);
const typing = root => !!typed && typed === document.activeElement && root.contains(typed);
/** Draws what has waited, once the typing is over; nothing where what was typed has had the screen drawn anew by then. */
function catchUp(root) {
    if (late && typing(root)) return setTimeout(catchUp, 150, root);
    const draw = late;
    late = null;
    draw?.();
}

/** Another screen comes into `root`: what was selected in the one before goes with it. Its drawing would wait until that is let go (ui/hold.js), the old screen under the
 *  new one's name. */
export function turn(root) {
    late = null;
    const s = document.getSelection();
    if (s?.rangeCount && root.contains(s.getRangeAt(0).commonAncestorContainer)) s.removeAllRanges();
}

/** Draws a screen whole, keeping its scroll, the scroll of each part with one of its own (a block of code), and the
 *  control that had the focus (by its data-name); one that takes another's place begins at its top. While the person scrolls the screen or a part of it, presses in it or
 *  has text selected in it, the drawing waits for them (ui/hold.js): a drawing would take the selection away and stop
 *  the scroll where it is; and so it does while they type in a field of it. A screen drawn twice a second (the engine's live figures) put a block of code's own scroll
 *  back at its top at every drawing before. A function among `children` is called after them, whenever they are drawn. */
export function drawn(root, ...children) {
    const [nodes, then] = [false, true].map(is => children.filter(c => (typeof c === "function") === is)), name = root.dataset.screen, other = root.firstElementChild?.dataset.of !== name;
    if (other) turn(root);
    const draw = () => whenFree(root, () => {
        const scrolled = other ? 0 : root.scrollTop, focused = !other && root.contains(document.activeElement) ? document.activeElement.dataset.name : "";
        const parts = other ? [] : [...root.querySelectorAll("*")].filter(e => e.scrollTop || e.scrollLeft).map(e => [placeOf(root, e), e.className, e.scrollTop, e.scrollLeft]);
        fill(root, el("div", { class: "screen-column", "data-of": name }, nodes));
        if (root.scrollTop !== scrolled) root.scrollTop = scrolled;
        for (const [place, kind, top, left] of parts) {
            const e = at(root, place);
            if (e && e.className === kind) [e.scrollTop, e.scrollLeft] = [top, left];
        }
        drew(root);
        if (focused) root.querySelector(`[data-name="${focused}"]`)?.focus({ preventScroll: true }); // it may be far from where the person has scrolled to
        then.forEach(f => f());
    });
    if (other || !typing(root)) { late = null; return draw(); }
    if (!late) setTimeout(catchUp, 150, root);
    late = draw;
}

// The lines of the look that are about the models' files (app/checks.mjs marks them), and those about this PC.
export const isFile = line => !!line.files;

const signOf = l => el("span", { class: "check-sign " + (l.ok === true ? "fine" : l.ok === false ? "bad" : "some"), "aria-hidden": "true" });
/** The look's lines as rows: a sign, what, what was found, and what to do where it is not fine. */
export const checkRows = lines => el("ul", { class: "checks" }, lines.map(l => el("li", { class: "check " + (l.ok === true ? "fine" : l.ok === false ? "bad" : "some") },
    signOf(l), el("b", {}, l.what), el("span", { class: "says" }, l.says, l.ok !== true && l.todo && el("span", { class: "todo" }, l.todo)))));
/** "This PC: N of M fine", with "look again". */
export function checkSummary(app) {
    const lines = app.checks?.lines, bad = lines?.filter(l => l.ok === false) ?? [], fine = lines?.filter(l => l.ok === true).length ?? 0;
    if (!lines && app.checks?.busy) return el("p", { class: "pc-sum" }, el("b", {}, "This PC: "), "looking…");
    return el("p", { class: "pc-sum" }, el("b", {}, "This PC: "), !lines ? "not looked at yet"
        : `${fine} of ${lines.length} fine` + (bad.length ? `; not fine: ${bad.map(l => l.what.replace(/^The /, "the ")).join(", ")}` : ""), " · ",
        el("button", { type: "button", class: "link", disabled: !!app.checks?.busy, onclick: () => post("/api/app/check") }, app.checks?.busy ? "looking…" : lines ? "look again" : "look now"));
}
