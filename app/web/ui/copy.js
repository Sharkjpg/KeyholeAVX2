// Copy to the clipboard, and say for a moment what the copy did: a code block's Copy (ui/blocks.js), and a whole message's,
// the person's own (shown on hover and on keyboard focus) and a turn's replies, under it beside its time (ui/items.js).
// The button shows a tick and "Copied" for a moment, or "Not copied" where the clipboard refused it.
import { el, kids, sign } from "./dom.js";

/** A copy button. `text(button)` gives what it copies, when it is pressed; `label`: its name, for a screen reader and on
 *  hover; `words`: it says "Copy" beside its sign (a code block's), else its sign alone until it has copied. */
export function copyButton({ text, label, words = false, cls = "copy" }) {
    const face = (mark, said) => kids([sign(mark, 13), said && el("span", {}, said)]);
    const button = el("button", { class: cls, type: "button", "aria-label": label, title: label, onclick: e => {
        e.stopPropagation(); // a fold's summary or a row under it is not toggled
        const said = (what, done) => {
            button.replaceChildren(...face(done ? "check" : "copy", what));
            button.classList.add("said");
            clearTimeout(button.again);
            button.again = setTimeout(() => { button.replaceChildren(...face("copy", words && "Copy")); button.classList.remove("said"); }, 1500);
        };
        navigator.clipboard.writeText(text(button)).then(() => said("Copied", true), () => said("Not copied", false));
    } }, face("copy", words && "Copy"));
    return button;
}
