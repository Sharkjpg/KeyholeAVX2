// What the model wrote, as nodes: Markdown's blocks (text.js parses them) and code in its colours. A code block of HTML,
// SVG or Markdown has a Preview, which shows it beside the chat as the folder's own pages are (pane/pane.js).
import { paint, parse } from "../text.js";
import { el } from "./dom.js";
import { redraw } from "./page.js";

export const coloured = (code, lang) => paint(code, lang).map(([kind, text]) => (kind ? el("span", { class: "hl-" + kind }, text) : text));
const spans = nodes => nodes.map(n => (typeof n === "string" ? n : n.t === "code" ? el("code", {}, n.text)
    : n.t === "a" ? el("a", { href: n.href, title: n.href, target: "_blank", rel: "noopener noreferrer" }, spans(n.inl)) // a link's words are the model's: where it leads shows on hover
    : el(n.t === "b" ? "strong" : "em", {}, spans(n.inl))));
// The button says for a moment what the copy did, also when the clipboard refused it.
const copy = () => el("button", { class: "copy", type: "button", onclick: e => {
    const said = words => { e.target.textContent = words; setTimeout(() => (e.target.textContent = "Copy"), 1500); };
    navigator.clipboard.writeText(e.target.closest(".code").querySelector("code").textContent).then(() => said("Copied"), () => said("Not copied"));
} }, "Copy");
/** The kind of preview a code block's language has: a page, a picture, Markdown; none for the others. */
const PREVIEWS = { html: "html", htm: "html", xhtml: "html", svg: "svg", markdown: "md", md: "md" };
// The block's code as it is now (a block still being written has grown since it was drawn), beside the chat.
const preview = kind => el("button", { class: "copy preview-block", type: "button", "aria-label": `Preview this ${kind === "md" ? "Markdown" : kind.toUpperCase()} beside the chat`, title: "Beside the chat, as it is",
    onclick: e => redraw.snippet?.(e.target.closest(".code").querySelector("code").textContent, kind) }, "Preview");
const block = b => (b.t === "p" ? el("p", {}, spans(b.inl)) : b.t === "h" ? el("h" + Math.min(6, b.n + 2), {}, spans(b.inl)) : b.t === "hr" ? el("hr")
    : b.t === "code" ? el("figure", { class: "code", "data-lang": b.lang }, el("figcaption", {}, b.lang || "text", el("span", { class: "code-acts" }, PREVIEWS[b.lang] && preview(PREVIEWS[b.lang]), copy())),
        el("pre", {}, el("code", {}, coloured(b.text, b.lang))))
    : b.t === "quote" ? el("blockquote", {}, b.blocks.map(block))
    : b.t === "table" ? el("div", { class: "table" }, el("table", {}, el("thead", {}, el("tr", {}, b.head.map(c => el("th", {}, spans(c))))),
        el("tbody", {}, b.rows.map(row => el("tr", {}, row.map(c => el("td", {}, spans(c))))))))
    : el(b.t, { start: b.start }, b.items.map(item => el("li", {}, item.length === 1 && item[0].t === "p" ? spans(item[0].inl) : item.map(block)))));

/** A reply's text in the node it has: the text is read whole, but only a block that changed is built again, and a
 *  code block that grew keeps its element (and so its place, if it is scrolled sideways) and gets its text anew. */
export function prose(node, text) {
    const blocks = parse(text), now = blocks.map(b => JSON.stringify(b)), was = node.blocks ?? [];
    blocks.forEach((b, i) => {
        const old = node.children[i];
        if (now[i] === was[i]) return;
        if (old && b.t === "code" && old.dataset.lang === b.lang) old.querySelector("code").replaceChildren(...coloured(b.text, b.lang));
        else if (old) node.replaceChild(block(b), old);
        else node.append(block(b));
    });
    while (node.children.length > blocks.length) node.lastChild.remove();
    node.blocks = now;
    return node;
}
