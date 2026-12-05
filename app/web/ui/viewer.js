// A picture seen whole: one the person sent or is about to send, or one the model read. A click on such a picture
// (or Enter on it) opens it over the window, fitted, with the others of the same place (the conversation, or the
// message box) a step away. Zoom and drag are ui/zoom.js's. Keys: + and - zoom, 0 fits, 1 shows its own size, the
// arrows go to the picture before or after, Ctrl+C copies it, Ctrl+S saves it, Esc closes. The page's own pictures
// are never dragged, so none can be dropped back on the window and added to the message (composer.js).
import { el, number, sign } from "./dom.js";
import { zoomer } from "./zoom.js";

const img = el("img", { class: "viewer-img", alt: "" });
const stage = el("div", { class: "viewer-stage" }, img);
const name = el("span", { class: "viewer-name" }), facts = el("span", { class: "viewer-facts" });
const count = el("span", { class: "viewer-count" }), note = el("span", { class: "viewer-note", role: "status" });
const button = (icon, label, keys, act, cls = "viewer-tool") =>
    el("button", { type: "button", class: cls, "aria-label": label, title: keys ? `${label} (${keys})` : label, onclick: act }, typeof icon === "string" ? sign(icon, 17) : icon);
const percent = button(el("span", {}, "100%"), "Fit to the window", "0", () => zoom.fit(), "viewer-tool viewer-percent");
const prev = button("left", "The picture before", "Left arrow", () => step(-1), "viewer-nav prev");
const next = button("right", "The picture after", "Right arrow", () => step(1), "viewer-nav next");
const close = button("close", "Close", "Esc", () => viewer.close(), "viewer-tool viewer-close");
close.autofocus = true; // where the focus goes as it opens: no key typed then moves a picture
const fitted = button("fit", "Fit to the window", "0", () => zoom.fit());
const actual = button(el("span", { class: "viewer-one" }, "1:1"), "Its own size", "1", () => zoom.actual());
export const viewer = el("dialog", { class: "viewer", "aria-label": "A picture, whole" },
    stage, prev, next,
    el("div", { class: "viewer-top" }, el("div", { class: "viewer-title" }, name, facts), note, count, close),
    el("div", { class: "viewer-tools", role: "toolbar", "aria-label": "Zoom and keep" },
        button("minus", "Zoom out", "-", () => zoom.out()), percent, button("plus", "Zoom in", "+", () => zoom.in()), el("span", { class: "viewer-sep" }),
        fitted, actual, el("span", { class: "viewer-sep" }),
        button("copy", "Copy the picture", "Ctrl+C", () => copy()), button("save", "Save the picture", "Ctrl+S", () => save())));

const zoom = zoomer(stage, img, (scale, fit) => {
    percent.firstChild.textContent = `${Math.round(scale * 100)}%`;
    fitted.disabled = fit;
    actual.disabled = Math.abs(scale - 1) < 1e-3;
}, () => viewer.close());

img.draggable = false;
let pictures = [], at = 0, shown = 0; // the pictures of the place it was opened from, the one shown, and its showing (a later one wins)

/** A picture of the conversation or the message box, which opens whole when clicked. `name`: what the viewer calls it. */
export const viewable = (src, alt, name = alt) => {
    const made = el("img", { src, alt, class: "viewable", tabIndex: 0, role: "button", "aria-label": `${alt}: open it whole`, "data-name": name });
    made.draggable = false;
    return made;
};

/** Whether a picture is open: what is dropped on the window then is not added to the message (composer.js). */
export const viewing = () => viewer.open;

// The picture's facts: its size in pixels, its bytes, its kind; all read from its data address.
const kind = src => /^data:image\/([\w.+-]+)/.exec(src)?.[1] ?? "image";
function bytes(src) {
    const data = src.slice(src.indexOf(",") + 1);
    return Math.floor((data.length * 3) / 4) - (data.endsWith("==") ? 2 : data.endsWith("=") ? 1 : 0);
}
const size = n => (n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

async function show(i) {
    const picture = pictures[(at = i)], mine = ++shown;
    img.alt = picture.alt;
    img.src = picture.src;
    name.textContent = picture.name;
    name.title = picture.name;
    count.textContent = pictures.length > 1 ? `${i + 1} of ${pictures.length}` : "";
    prev.hidden = next.hidden = pictures.length < 2;
    prev.disabled = i === 0;
    next.disabled = i === pictures.length - 1;
    await img.decode().catch(() => {});
    if (mine !== shown) return;
    facts.textContent = `${number(img.naturalWidth)} × ${number(img.naturalHeight)} · ${size(bytes(picture.src))} · ${kind(picture.src).toUpperCase()}`;
    zoom.load(img.naturalWidth, img.naturalHeight);
}
const step = by => at + by >= 0 && at + by < pictures.length && show(at + by);

function open(from) {
    const place = from.closest(".log, .pending");
    const all = place ? [...place.querySelectorAll("img.viewable")] : [from];
    pictures = all.map(p => ({ src: p.src, alt: p.alt, name: p.dataset.name || p.alt }));
    note.textContent = "";
    viewer.showModal();
    show(Math.max(0, all.indexOf(from)));
}

/** A word in the top bar for a moment: what a copy or a save did. */
let quiet = 0;
function say(words, bad) {
    note.textContent = words;
    note.classList.toggle("bad", !!bad);
    clearTimeout(quiet);
    quiet = setTimeout(() => (note.textContent = ""), 2500);
}

// Copied as a PNG, the one kind of picture the clipboard takes from a page.
async function copy() {
    try {
        const canvas = Object.assign(document.createElement("canvas"), { width: img.naturalWidth, height: img.naturalHeight });
        canvas.getContext("2d").drawImage(img, 0, 0);
        const blob = await new Promise((done, fail) => canvas.toBlob(b => (b ? done(b) : fail(new Error("no PNG"))), "image/png"));
        await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
        say("Copied");
    } catch {
        say("Not copied: the clipboard refused it", true);
    }
}

// Saved under its own file's name where it has one, else as picture.png (or its kind), into the downloads.
function save() {
    const picture = pictures[at], base = picture.name.split(/[\\/]/).pop();
    const file = /\.\w{2,5}$/.test(base) ? base : `picture.${kind(picture.src).replace("jpeg", "jpg").replace("svg+xml", "svg")}`;
    el("a", { href: picture.src, download: file }).click();
    say(`Saved as ${file}`);
}

viewer.addEventListener("keydown", e => {
    const key = e.ctrlKey || e.metaKey ? `^${e.key.toLowerCase()}` : e.key;
    const act = { "+": zoom.in, "=": zoom.in, "-": zoom.out, _: zoom.out, 0: zoom.fit, 1: zoom.actual, ArrowLeft: () => step(-1), ArrowRight: () => step(1), "^c": copy, "^s": save }[key];
    if (act && !(e.target instanceof HTMLButtonElement && (e.key === "Enter" || e.key === " "))) {
        e.preventDefault();
        act();
    }
});
viewer.addEventListener("close", () => {
    img.removeAttribute("src");
    pictures = [];
});

document.addEventListener("click", e => {
    const from = e.target.closest?.("img.viewable");
    if (from) open(from);
});
document.addEventListener("keydown", e => {
    if ((e.key === "Enter" || e.key === " ") && e.target.matches?.("img.viewable")) {
        e.preventDefault();
        open(e.target);
    }
});
