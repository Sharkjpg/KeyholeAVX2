// The preview pane's Preview view: a file, or a reply's code block, as what it is. A page (HTML, with its CSS and scripts
// from the folder) runs in a frame from the live preview's own server (host/preview.mjs), sandboxed with scripts alone (no
// same origin), so that it cannot reach the app, its key or files outside the folder; "Sandboxed" says so, and the switch
// "Network" says whether it may load and send beyond that server (off: the server gives it a policy that lets it do
// neither). Markdown is drawn here as replies are (text nodes, never HTML: nothing in it runs); SVG and pictures as
// pictures (an SVG's scripts do not run in one); JSON pretty-printed; CSV and TSV as a table; a PDF in the browser's own
// viewer. A page is loaded again when a file of the folder changes (host/watch.mjs, pane.js); its errors and console.error
// lines are counted under it, as its frame alone sends them. Widths: desktop (the pane's own), tablet (768 pixels) and
// phone (390), scaled down to fit where the pane is narrower.
import { coloured, prose } from "../ui/blocks.js";
import { base, el, fill, sign } from "../ui/dom.js";
import { page, post } from "../ui/page.js";
import { endingOf, many, previewOf, sizeOf } from "./paths.js";

const WIDTHS = [["desktop", "Desktop", 0], ["tablet", "Tablet", 768], ["phone", "Phone", 390]];
const ROWS = 1000, PLAIN = 400e3; // the rows of a table drawn; the most text of JSON coloured
let last = (() => { try { return localStorage.getItem("keyhole.pane.device") || "desktop"; } catch { return "desktop"; } })();
let shown = null; // the tab whose page is in the frame now: the one whose messages are heard

/** How the tab is previewed: a reply's code block by its kind, a file by its ending (paths.js). */
const howOf = tab => (tab.snippet ? { html: "page", svg: "picture", md: "markdown" }[tab.snippet.kind] : previewOf(tab.path));
/** The tab's address on the preview's own server. `fresh`: a number that makes it be fetched again. */
const urlOf = (tab, fresh) => (tab.snippet?.url ?? page.state.preview + tab.path.split("/").map(encodeURIComponent).join("/")) + (fresh ? `?v=${fresh}` : "");
const clock = t => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const badge = (words, says) => el("span", { class: "preview-badge", title: says }, words);
/** Where the shown thing comes from, with what may run in it. */
const strip = (tab, ...badges) => el("div", { class: "preview-address" }, sign("lock", 13),
    el("span", { class: "preview-path", title: tab.path }, tab.snippet ? `${tab.path}: a code block of a reply in this chat` : `${base(page.state.folder)}/${tab.path}`), badges);

/** The switch of the page's network: on, it loads and sends as in a browser; off, nothing beyond the preview's server. */
function network() {
    const on = page.state.network !== false;
    return el("button", { type: "button", role: "switch", class: "preview-badge network" + (on ? "" : " off"), "aria-checked": String(on), "data-name": "network",
        title: on ? "The page may load from the internet (fonts, libraries) and send to it, as in a browser. Off: it loads and sends nothing beyond the folder's own server"
            : "The page loads and sends nothing beyond the folder's own server: what it asks of the internet fails. On: as in a browser",
        onclick: () => post("/api/preview-network", { on: !on }) }, on ? "Network on" : "Network off");
}

/** The whole view of `tab` in the pane's `parts`; `ctx` is the pane's (pane.js). A page already in the frame stays as it
 *  is (a frame moved or built again would load the page again): only the bar and the foot are drawn anew. */
export function drawPreview(tab, parts, ctx) {
    const how = howOf(tab);
    if (!page.state.preview) return fill(parts.body, el("p", { class: "pane-note" }, "The preview's server is not there: this host started without it.")), fill(parts.tools), fill(parts.status), fill(parts.foot);
    if (how === "page") return pageView(tab, parts);
    shown = null;
    fill(parts.status);
    const again = el("button", { type: "button", class: "icon-btn", "aria-label": "Show it again", title: "Show it again", onclick: () => { tab.version = (tab.version ?? 0) + 1; ctx.reload(tab).then(() => ctx.redraw()); } }, sign("reload", 15));
    fill(parts.tools, again);
    const f = tab.file, drawn = badge("Drawn here", "Drawn by the app, as text: nothing in it runs");
    if (!f) return fill(parts.body, strip(tab), el("p", { class: "pane-note" }, "Reading the file…")), fill(parts.foot);
    if (f.missing || f.error || (["markdown", "json", "table"].includes(how) && (f.large || f.binary))) {
        fill(parts.body, strip(tab), el("p", { class: "pane-note" }, f.error ? `${tab.path} does not open here: ${f.error}.` : f.missing ? `${tab.path} is not there: it was removed, or it is not written yet.`
            : `${tab.path} is ${f.large ? `${sizeOf(f.size)}: larger than the 1 MB the pane shows` : "not text"}.`));
        return fill(parts.foot);
    }
    const scroll = (...inside) => el("div", { class: "preview-scroll", tabIndex: 0, role: "region", "aria-label": `${tab.path}, as it is` }, inside);
    if (how === "markdown") {
        const kept = parts.body.querySelector(".md-preview")?.dataset.key === tab.key ? parts.body.querySelector(".md-preview") : null;
        const article = kept ?? el("article", { class: "reply md-preview", "data-key": tab.key });
        prose(article, f.text);
        if (!kept) fill(parts.body, strip(tab, drawn), scroll(article));
        return fill(parts.foot, el("span", {}, "Markdown, drawn as replies are"), el("span", {}, many(f.text.split("\n").length, "line")), el("span", {}, sizeOf(f.size)));
    }
    if (how === "json") return jsonView(tab, parts, f, drawn, scroll);
    if (how === "table") return tableView(tab, parts, f, drawn, scroll);
    if (how === "pdf") {
        const frame = el("iframe", { class: "preview-pdf", title: `The PDF ${tab.path}`, src: urlOf(tab, tab.version), referrerPolicy: "no-referrer" });
        fill(parts.body, strip(tab, badge("The browser's viewer", "Shown by the browser's own PDF viewer, from the folder's own server: it cannot reach the app")), el("div", { class: "preview-stage" }, el("div", { class: "preview-device" }, frame)));
        return fill(parts.foot, el("span", {}, "PDF, in the browser's own viewer"), f.size != null && el("span", {}, sizeOf(f.size)));
    }
    // A picture: fitted, on a ground that shows what is see-through.
    const facts = el("span", { class: "picture-facts" }, endingOf(tab.path).toUpperCase(), f.size != null && ` · ${sizeOf(f.size)}`);
    const img = el("img", { class: "preview-picture", alt: `The picture ${tab.path}`, src: urlOf(tab, tab.version || Date.now()), draggable: false,
        onload: () => { facts.textContent = `${img.naturalWidth} × ${img.naturalHeight} · ${endingOf(tab.path).toUpperCase()}${f.size != null ? ` · ${sizeOf(f.size)}` : ""}`; },
        onerror: () => { facts.textContent = "It could not be shown as a picture."; } });
    fill(parts.body, strip(tab, badge("A picture", "Shown as a picture: nothing in it runs")), el("div", { class: "preview-stage pictures" }, img));
    fill(parts.foot, facts);
}

/** JSON, pretty-printed and coloured; where it is not JSON, why, and the text as it is. */
function jsonView(tab, parts, f, drawn, scroll) {
    let value, pretty, wrong = "";
    try { value = JSON.parse(f.text); pretty = JSON.stringify(value, null, 2); } catch (e) { wrong = e.message; }
    const text = wrong ? f.text : pretty, code = el("code", {}, text.length > PLAIN ? text : coloured(text, "json"));
    fill(parts.body, strip(tab, drawn), wrong && el("p", { class: "pane-conflict json-wrong", role: "status" }, `Not JSON as it is: ${wrong}. Its text follows as it is.`), scroll(el("pre", { class: "json-view" }, code)));
    const what = wrong ? "not JSON" : Array.isArray(value) ? `a list of ${many(value.length, "item")}` : value && typeof value === "object" ? `an object of ${many(Object.keys(value).length, "key")}` : `one ${value === null ? "null" : typeof value}`;
    fill(parts.foot, el("span", {}, wrong ? "JSON" : "JSON, pretty-printed"), el("span", {}, what), el("span", {}, sizeOf(f.size)));
}

/** A table's rows from CSV or TSV: fields split at `sep`, a quoted field ("...", with "" for a quote) taken whole, also
 *  over lines. */
function rowsOf(text, sep) {
    const rows = [[]];
    let field = "", quoted = false;
    for (let i = 0; i < text.length; i++) {
        const c = text[i];
        if (quoted) {
            if (c === '"' && text[i + 1] === '"') { field += '"'; i++; } else if (c === '"') quoted = false; else field += c;
        } else if (c === '"' && field === "") quoted = true;
        else if (c === sep) { rows.at(-1).push(field); field = ""; }
        else if (c === "\n" || c === "\r") { if (c === "\r" && text[i + 1] === "\n") i++; rows.at(-1).push(field); field = ""; rows.push([]); }
        else field += c;
    }
    if (field || rows.at(-1).length) rows.at(-1).push(field);
    while (rows.length && rows.at(-1).length === 0) rows.pop();
    return rows;
}
/** CSV or TSV as a table: its first row the head, at most ROWS rows drawn. A field that is a number stands to the right. */
function tableView(tab, parts, f, drawn, scroll) {
    const first = f.text.split("\n", 1)[0], sep = endingOf(tab.path) === "tsv" ? "\t" : (first.match(/;/g)?.length ?? 0) > (first.match(/,/g)?.length ?? 0) ? ";" : ",";
    const rows = rowsOf(f.text, sep), [head = [], ...body] = rows, width = Math.max(0, ...rows.map(r => r.length));
    const cell = (tag, text, more = {}) => el(tag, { class: /^-?[\d.,]+%?$/.test(text.trim()) && text.trim() ? "num-cell" : null, ...more }, text);
    const table = el("table", { class: "csv-table" },
        el("thead", {}, el("tr", {}, Array.from({ length: width }, (x, i) => cell("th", head[i] ?? "", { scope: "col" })))),
        el("tbody", {}, body.slice(0, ROWS).map(row => el("tr", {}, Array.from({ length: width }, (x, i) => cell("td", row[i] ?? ""))))));
    fill(parts.body, strip(tab, drawn), scroll(table));
    fill(parts.foot, el("span", {}, sep === "\t" ? "TSV, as a table" : `CSV, as a table${sep === ";" ? " (fields split at ;)" : ""}`),
        el("span", {}, `${many(body.length, "row")} under its head, ${many(width, "column")}${body.length > ROWS ? `; the first ${ROWS.toLocaleString("en-US")} shown` : ""}`), el("span", {}, sizeOf(f.size)));
}

/** A page in the sandboxed frame, at the width chosen. */
function pageView(tab, parts) {
    tab.device ??= last;
    let v = tab.pv;
    if (!v || !parts.body.contains(v.root)) {
        const frame = el("iframe", { class: "preview-frame", title: `The page ${tab.path}, as it runs`, sandbox: "allow-scripts", referrerPolicy: "no-referrer", src: urlOf(tab) });
        const device = el("div", { class: "preview-device" }, frame), stage = el("div", { class: "preview-stage" }, device);
        const list = el("ol", { class: "preview-console", id: "preview-console", hidden: true, "aria-label": "What the page wrote to its console" });
        const net = el("span", { class: "network-slot" });
        v = tab.pv = { root: el("div", { class: "preview-view", "data-key": tab.key },
            strip(tab, badge("Sandboxed", "The page runs apart from the app: it cannot reach the app, its key or files outside the folder"), net), stage, list), frame, device, stage, list, net };
        tab.log = { errors: 0, warnings: 0, lines: [], loaded: 0, at: Date.now() };
        new ResizeObserver(() => fit(tab)).observe(stage);
        fill(parts.body, v.root);
    }
    shown = { tab, parts };
    fill(v.net, network());
    const choose = ([name, words, px]) => el("button", { type: "button", class: "icon-btn device", "aria-pressed": String(tab.device === name), "aria-label": `${words} width`,
        title: px ? `${words}: ${px} pixels wide` : `${words}: the pane's width`, "data-device": name,
        onclick: () => { tab.device = last = name; try { localStorage.setItem("keyhole.pane.device", name); } catch {} for (const b of parts.tools.querySelectorAll(".device")) b.setAttribute("aria-pressed", String(b.dataset.device === name)); fit(tab); } },
        sign(name, 16));
    fill(parts.tools, el("div", { class: "devices", role: "group", "aria-label": "Width" }, WIDTHS.map(choose)),
        el("button", { type: "button", class: "icon-btn", "aria-label": "Load the page again", title: "Load the page again", onclick: () => reload(tab, []) }, sign("reload", 15)),
        el("a", { class: "icon-btn", href: urlOf(tab), target: "_blank", rel: "noopener noreferrer", "aria-label": "Open the page in the browser", title: "Open the page in the browser" }, sign("external", 15)));
    // The foot's parts are changed in place as the page's messages come, so that the console's button keeps its focus.
    v.says = el("span", { class: "foot-says" });
    v.count = el("button", { type: "button", class: "btn small console-count", "aria-controls": "preview-console", onclick: () => { v.list.hidden = !v.list.hidden; told(tab, parts); } });
    fill(parts.foot, v.says, el("span", { class: "grow" }), v.count);
    told(tab, parts);
    fit(tab);
}

/** The page loaded again: after files of the folder changed (`after`, their paths), after the network was switched, or by
 *  the person. Its console starts empty. A new frame takes the old one's place, so that what the page before it was still
 *  sending (its messages come from the frame's window, which a load in the same frame keeps) is not counted as the new one's. */
export function reload(tab, after) {
    const old = tab.pv?.frame;
    if (!old?.isConnected) return;
    tab.log = { errors: 0, warnings: 0, lines: [], loaded: 0, at: Date.now() };
    tab.after = after;
    const frame = el("iframe", { class: "preview-frame", title: old.title, sandbox: "allow-scripts", referrerPolicy: "no-referrer", src: urlOf(tab) });
    old.replaceWith(frame);
    tab.pv.frame = frame;
    fit(tab);
    if (shown?.tab === tab) { fill(tab.pv.net, network()); told(tab, shown.parts); }
}

/** The bar's lamp and the foot: when the page was loaded and why, and its console's count, which opens its lines. */
function told(tab, parts) {
    const log = tab.log, v = tab.pv;
    fill(parts.status, el("span", { class: "lamp " + (log.loaded ? "ready" : "load"), "aria-hidden": "true" }), log.loaded ? "Live" : "Loading…");
    const after = tab.after?.length ? `, after ${tab.after[0]}${tab.after.length > 1 ? ` and ${many(tab.after.length - 1, "other file")}` : ""} changed` : "";
    const counted = `${many(log.errors, "error")}${log.warnings ? `, ${many(log.warnings, "warning")}` : ""}`;
    v.says.textContent = `${tab.after ? "Reloaded" : "Loaded"} at ${clock(log.at)}${after}`;
    v.count.setAttribute("aria-expanded", String(!v.list.hidden));
    fill(v.count, "Console ", el("span", { class: "num " + (log.errors ? "bad" : log.warnings ? "warm" : "good") }, counted));
    fill(v.list, log.lines.length ? log.lines.map(([kind, text]) => el("li", { class: "console-line " + kind }, el("span", { class: "console-kind" }, kind === "error" ? "error" : "warning"), el("span", { class: "console-text" }, text)))
        : el("li", { class: "console-none" }, "Nothing was written to the console."));
}

/** The frame at its width: the pane's whole stage for desktop, else the device's pixels, scaled down to fit. */
function fit(tab) {
    const v = tab.pv;
    if (!v?.stage.isConnected) return;
    const px = WIDTHS.find(w => w[0] === tab.device)?.[2] ?? 0, room = v.stage.clientWidth - 28, tall = v.stage.clientHeight - 28;
    v.device.classList.toggle("sized", !!px);
    if (!px) { Object.assign(v.device.style, { width: "", height: "" }); Object.assign(v.frame.style, { width: "", height: "", transform: "" }); v.device.removeAttribute("data-scale"); v.device.removeAttribute("title"); return; }
    const scale = Math.min(1, room / px);
    Object.assign(v.device.style, { width: `${Math.floor(px * scale)}px`, height: `${tall}px` });
    Object.assign(v.frame.style, { width: `${px}px`, height: `${Math.ceil(tall / scale)}px`, transform: scale < 1 ? `scale(${scale})` : "" });
    v.device.dataset.scale = v.device.title = scale < 1 ? `${px} pixels wide, shown at ${Math.round(scale * 100)}%` : `${px} pixels wide`;
}

// The page's own words, from its frame alone (a sandboxed frame's origin is "null"): its errors and warnings, and that it
// has loaded.
addEventListener("message", e => {
    const tab = shown?.tab;
    if (!tab?.pv || e.source !== tab.pv.frame.contentWindow || e.origin !== "null" || e.data?.keyhole !== "console") return;
    const { kind, text } = e.data;
    if (kind === "loaded") tab.log.loaded = Date.now();
    else if (kind === "error" || kind === "warn") {
        if (tab.log.lines.length < 200) tab.log.lines.push([kind, String(text ?? "").slice(0, 1000)]);
        tab.log[kind === "error" ? "errors" : "warnings"]++;
    } else return;
    if (shown.parts.body.contains(tab.pv.root)) told(tab, shown.parts);
});
