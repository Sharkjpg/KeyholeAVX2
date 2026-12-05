// The tools Glob and Grep: files by a pattern of their paths, and lines by a regular expression.
import fs from "node:fs";
import path from "node:path";
import { WINDOWS, slash, under } from "../common.mjs";
import { locate } from "./files.mjs";

const SKIP = new Set([".git", "node_modules", "target", "__pycache__", ".venv"]); // folders that hold no source of the project's own
/** The files under a folder. No link is followed, so none leads out of it.
 *  shortcut: stops after 20,000 entries; a larger tree is searched in part, by naming a folder inside it. */
function* walk(folder, budget = { left: 20000 }) {
    let entries = [];
    try { entries = fs.readdirSync(folder, { withFileTypes: true }); } catch {}
    for (const e of entries) {
        if (budget.left-- <= 0) return;
        if (e.isDirectory() && !SKIP.has(e.name)) yield* walk(path.join(folder, e.name), budget);
        else if (e.isFile()) yield path.join(folder, e.name);
    }
}

/** A glob as a pattern over paths written with /: ** any folders, * and ? within a name, {a,b} either. One
 *  without a / is a file's name, in any folder. */
function pattern(glob) {
    if (!glob.trim()) throw new Error("no pattern");
    const body = slash(glob).replace(/\*\*\/|\*\*|\*|\?|\{([^}]*)\}|[.+^$()|[\]]/g, (m, either) => (m === "**/" ? "(?:.*/)?" : m === "**" ? ".*" : m === "*" ? "[^/]*" : m === "?" ? "[^/]"
        : either !== undefined ? "(?:" + either.split(",").map(e => e.replace(/[.+^$()|[\]*?]/g, "\\$&")).join("|") + ")" : "\\" + m));
    return new RegExp("^" + (glob.includes("/") || glob.includes("\\") ? "" : "(?:.*/)?") + body + "$", WINDOWS ? "i" : "");
}

export function glob(a) {
    const { root, target } = locate(String(a.path ?? ".")), wanted = pattern(String(a.pattern ?? ""));
    const found = [];
    for (const f of walk(target)) if (wanted.test(slash(path.relative(target, f)))) found.push([fs.statSync(f, { throwIfNoEntry: false })?.mtimeMs ?? 0, f]);
    found.sort((x, y) => y[0] - x[0]);
    const names = found.slice(0, 200).map(([, f]) => slash(under(f, root) ? path.relative(root, f) : f));
    return names.length ? names.join("\n") + (found.length > 200 ? `\n[${found.length - 200} more, older: narrow the pattern]` : "") : "no files";
}

export function grep(a) {
    let wanted;
    try { wanted = new RegExp(String(a.pattern ?? ""), a.ignore_case ? "i" : ""); } catch (e) { throw new Error("the pattern is not a regular expression: " + e.message); }
    if (!a.pattern) throw new Error("no pattern");
    const { root, target } = locate(String(a.path ?? "."));
    const stat = fs.statSync(target, { throwIfNoEntry: false });
    if (!stat) throw new Error(`${a.path}: no such file or folder`);
    const only = a.glob ? pattern(String(a.glob)) : null, lines = [];
    for (const f of stat.isFile() ? [target] : walk(target)) {
        if (only && !only.test(slash(path.relative(target, f)))) continue;
        let bytes;
        try { bytes = fs.statSync(f).size > 2e6 ? null : fs.readFileSync(f); } catch {}
        if (!bytes || bytes.subarray(0, 8192).includes(0)) continue; // too large, unreadable, or not text
        for (const [i, line] of bytes.toString("utf8").split(/\r?\n/).entries()) {
            if (!wanted.test(line)) continue;
            if (lines.length === 100) return lines.join("\n") + "\n[more matches: narrow the pattern, the path or the glob]";
            lines.push(`${slash(under(f, root) ? path.relative(root, f) : f)}:${i + 1}: ${line.trim().slice(0, 300)}`);
        }
    }
    return lines.join("\n") || "no matches";
}
