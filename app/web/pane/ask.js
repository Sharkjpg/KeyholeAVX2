// A question in the preview pane, asked in a bar of its own over the view rather than in the browser's dialog: its words,
// its buttons, the focus on the answer that changes nothing (`safe`), which Esc also gives. A question asked while
// another waits in the same place answers that one with its safe answer.
import { el } from "../ui/dom.js";

let made = 0;
/** Asks in `slot`; gives the key of the answer. `choices`: [key, words, class] in their order on the bar. */
export function ask(slot, words, choices, safe) {
    slot.answer?.(slot.safe);
    return new Promise(resolve => {
        const id = `pane-ask-${++made}`;
        const done = key => { if (slot.answer !== done) return; slot.answer = null; slot.replaceChildren(); slot.hidden = true; resolve(key); };
        const buttons = choices.map(([key, label, cls]) => el("button", { type: "button", class: "btn small " + (cls ?? ""), "data-answer": key, onclick: () => done(key) }, label));
        const bar = el("div", { class: "pane-ask", role: "alertdialog", "aria-modal": "false", "aria-describedby": id, "aria-label": "A question" },
            el("p", { id }, words), el("div", { class: "pane-ask-buttons" }, buttons));
        bar.addEventListener("keydown", e => { if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); done(safe); } });
        Object.assign(slot, { answer: done, safe });
        slot.replaceChildren(bar);
        slot.hidden = false;
        buttons[Math.max(0, choices.findIndex(c => c[0] === safe))].focus();
    });
}
/** Whether a question waits in `slot`. */
export const asking = slot => !!slot.answer;
