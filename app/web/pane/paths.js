// Paths and kinds of file as the preview pane and the side bar's Files list name them: a file by its path in the folder
// the tools work in, with forward slashes; what kind of file it is by its ending (the language its Code view colours, the
// mark of its icon); and small words for sizes and times.

/** A path as the model wrote it (relative, whole, or as Git Bash writes C:\ as /c/) made the folder's own: relative, with
 *  forward slashes. "" where it leads outside `folder`, or to the folder itself. Windows compares names without case. */
export function relative(given, folder) {
    let p = String(given ?? "").replaceAll("\\", "/");
    const bash = /^\/([a-z])\//i.exec(p);
    if (bash) p = `${bash[1]}:/${p.slice(3)}`;
    const root = String(folder ?? "").replaceAll("\\", "/").replace(/\/+$/, "");
    if (/^[a-z]:\//i.test(p) || p.startsWith("/")) {
        if (!root || !p.toLowerCase().startsWith(root.toLowerCase() + "/")) return "";
        p = p.slice(root.length + 1);
    }
    const parts = [];
    for (const part of p.split("/")) {
        if (!part || part === ".") continue;
        if (part === "..") { if (!parts.length) return ""; parts.pop(); } else parts.push(part);
    }
    return parts.join("/");
}
/** The key a file is known by: its path without case, as Windows names files. */
export const keyOf = rel => rel.toLowerCase();
export const baseOf = rel => rel.split("/").pop();
export const endingOf = rel => (/\.([\w+-]+)$/.exec(baseOf(rel))?.[1] ?? "").toLowerCase();

// The kinds, by ending: the name the Code view's foot gives, and the icon's mark and colour (styles/pane.css, .kind-*).
const KINDS = [
    ["html", "HTML", "html htm xhtml"], ["css", "CSS", "css scss less"], ["js", "JavaScript", "js mjs cjs jsx"], ["js", "TypeScript", "ts tsx mts cts"],
    ["json", "JSON", "json jsonc"], ["md", "Markdown", "md markdown"], ["svg", "SVG", "svg"], ["py", "Python", "py"], ["rs", "Rust", "rs"],
    ["c", "C", "c h"], ["c", "C++", "cpp cc cxx hpp"], ["c", "Java", "java"], ["c", "C#", "cs"], ["c", "Go", "go"], ["sh", "Shell", "sh bash zsh"], ["xml", "XML", "xml"],
    ["data", "CSV", "csv tsv"], ["text", "Text", "txt log"], ["image", "Picture", "png jpg jpeg gif bmp webp ico"],
];
const BY = { __proto__: null, ...Object.fromEntries(KINDS.flatMap(([kind, name, endings]) => endings.split(" ").map(e => [e, { kind, name }]))) };
/** A file's kind ("html", "css", "js", ... or "file") and its language's name ("Text" where none is known). */
export const kindOf = rel => BY[endingOf(rel)] ?? { kind: "file", name: "Text" };

/** How a file is previewed (pane/preview.js): "page" (HTML, run in the sandboxed frame), "markdown" (drawn as replies
 *  are), "picture" (SVG and pictures, as pictures), "json" (pretty-printed), "table" (CSV and TSV), "pdf" (in the browser's
 *  own viewer), or "" (no preview: its text and its changes only). */
const PREVIEWS = { page: "html htm xhtml", markdown: "md markdown", picture: "svg png jpg jpeg gif webp bmp ico avif", json: "json", table: "csv tsv", pdf: "pdf" };
const PREVIEW = { __proto__: null, ...Object.fromEntries(Object.entries(PREVIEWS).flatMap(([how, endings]) => endings.split(" ").map(e => [e, how]))) };
export const previewOf = rel => PREVIEW[endingOf(rel)] ?? "";

/** A size in words: bytes, KB or MB. */
export const sizeOf = n => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : n >= 1000 ? `${(n / 1000).toFixed(1)} KB` : `${n} bytes`);
/** A time of today as its hour and minute, of another day as its date. */
export const when = time => (new Date(time).toDateString() === new Date().toDateString()
    ? new Date(time).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : new Date(time).toLocaleDateString([], { day: "numeric", month: "short" }));
/** "1 line", "2 lines". */
export const many = (n, thing) => `${Number(n).toLocaleString("en-US")} ${thing}${n === 1 ? "" : "s"}`;
