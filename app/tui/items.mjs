// The conversation as lines: what the person said on a strip, what the model wrote, its work in cards, and the small steps between (thinking, a file read, a search) on one line together.
// Kept by item, since only the last one grows.
import { difference, partial } from "../web/text.js";
import { codeLines, prose } from "./prose.mjs";
import { clean, cut, lines, number, pad, size, wrap } from "./text.mjs";

const VERBS = { Bash: "run", WebSearch: "search the web", WebFetch: "fetch", Ask: "ask", Glob: "find", Grep: "search" };
/** The calls that change nothing and have little to show: what each did, in words. */
const SMALL = { Read: "read", Glob: "looked for", Grep: "searched for", WebSearch: "searched the web for", WebFetch: "read", Look: "looked at", Show: "showed", Skill: "took the skill" };
const took = ms => (ms < 60_000 ? `${Math.max(1, Math.round(ms / 1000))} s` : `${Math.floor(ms / 60_000)} min ${Math.round((ms % 60_000) / 1000)} s`);
/** What a call is about, in one line: a file of the working folder by its path there. */
export function about(item, folder) {
    const a = item.input ?? partial(item.json ?? ""), said = { Bash: a.command, Glob: a.pattern, Grep: a.pattern, WebSearch: a.query, WebFetch: a.url, Look: a.url ?? a.path, Show: a.url ?? a.path, Ask: a.question, Skill: a.name }[item.name];
    const line = clean(said ?? (item.name.startsWith("mcp__") ? JSON.stringify(a) : a.file_path ?? a.path ?? "")).split("\n")[0], root = String(folder ?? "").replace(/\\/g, "/").replace(/\/?$/, "/"), slashed = line.replace(/\\/g, "/");
    return folder && slashed.toLowerCase().startsWith(root.toLowerCase()) ? slashed.slice(root.length) : line;
}
/** How a call went, as pieces. */
function went(item, a) {
    if (item.state !== "done") return [{ writing: ["writing…", "dim"], waiting: ["next", "dim"], asking: ["asks you", "warn bold"], running: ["running…", "teal"], error: ["failed", "bad"], denied: ["not run", "warn"] }[item.state] ?? ["", ""]];
    if (item.undone) return [["undone", "warn"]];
    if (item.job) return [[item.job.state === "running" ? "runs in the background" : item.job.state === "ended" ? `ended, exit ${item.job.code ?? "?"}` : "stopped", "dim"]];
    if (item.diff) { const d = difference(item.diff), n = m => d.filter(l => l[0] === m).length; return [[n("+") ? `+${n("+")}` : "", "good"], [n("+") && n("-") ? " " : "", ""], [n("-") ? `−${n("-")}` : "", "bad"]]; }
    if (item.name === "Write") { const n = String(a.content ?? "").replace(/\n$/, "").split("\n").length; return [[`${number(n)} line${n === 1 ? "" : "s"}`, "dim"]]; }
    return [["done", "dim"]];
}
/** The first or last `most` of some lines, each the lines it takes on the screen, and a line that says how many more there are. */
const some = (all, most, last = false) => (all.length <= most ? all : last ? [[[[`… ${number(all.length - most)} lines before`, "faint"]]], ...all.slice(-most)] : [...all.slice(0, most), [[["…  ", "faint"], [`${number(all.length - most)} more   `, "faint"], ["ctrl+o", "orange"], [" shows all", "faint"]]]]).flat();
const single = all => all.map(line => [line]);
/** A change, each line on its ground, `n` columns wide. */
export const change = (diff, lang, n) => difference(diff).flatMap(([mark, line, text]) => {
    const ground = mark === "+" ? "added" : mark === "-" ? "removed" : "", style = mark === "+" ? "good" : mark === "-" ? "bad" : "faint";
    return wrap([[clean(text), ""]], n - 8, { exact: true }).map((l, i) => pad([[i ? "    " : String(line ?? "").padStart(4), `faint ${ground}`.trim()], [` ${i ? " " : mark || " "} `, `${style} ${ground}`.trim()], ...l.map(([t]) => [t, ground || "dim"])], n, ground));
});

/** A frame around what a call did: its name and what it is about in the upper edge, how it went at that edge's end. */
function card(head, right, body, n) {
    const w = n - 2, end = [[" ", ""], ...right, [" ", ""]], named = cut([[" ", ""], ...head, [" ", ""]], Math.max(6, w - 6 - size(end))), rule = Math.max(0, w - 4 - size(named) - size(end));
    return [[[" ╭─", "line"], ...named, ["─".repeat(rule), "line"], ...end, ["─╮", "line"]], ...body.map(l => [[" │", "line"], ...pad(l, w - 2), ["│", "line"]]), [[` ╰${"─".repeat(w - 2)}╯`, "line"]]];
}
function call(item, n, { folder, whole }) {
    const a = item.input ?? partial(item.json ?? ""), dot = { error: "bad", denied: "warn", asking: "warn", running: "teal", writing: "orange" }[item.state] ?? "good", right = went(item, a), w = n - 6;
    const head = [["● ", dot], [item.name.startsWith("mcp__") ? item.name.split("__").slice(1).join(" ") : VERBS[item.name] ?? item.name.toLowerCase(), "bold"], [` ${about(item, folder)}`, "soft"]], most = whole ? 2000 : 12, body = [], file = a.file_path ?? a.path;
    if (item.state === "writing" && ["Write", "Edit"].includes(item.name)) body.push(...some(codeLines(a.content ?? a.new_string ?? "", file, w, item.name === "Write"), whole ? 2000 : 8, true));
    else if (item.diff) body.push(...some(single(change(item.diff, file, n - 4)), most));
    else if (item.name === "Write" && item.state === "done") body.push(...some(codeLines(a.content ?? "", file, w, true), whole ? 2000 : 6));
    else if (item.job?.tail) body.push(...some(single(lines([[clean(item.job.tail), "dim"]])), whole ? 2000 : 6, true));
    else if (item.result && (whole || item.state === "error" || item.name === "Bash" || item.name === "Ask")) body.push(...some(single(lines([[clean(item.result).trimEnd(), item.state === "error" ? "bad" : "dim"]])), whole ? 2000 : 6, item.name === "Bash"));
    return body.length ? { kind: "card", all: card(head, right, item.diff ? body : body.map(l => [[" ", ""], ...l]), n) } : { kind: "line", all: [cut([["  ", ""], ...head, ["  ", ""], ...right], n - 1)] };
}
const indent = all => all.map(l => (l.length ? [["  ", ""], ...l] : l));
/** An item as { kind, all }, its lines; or as { small }, pieces that share a line with their like. */
function draw(item, n, how) {
    if (item.t === "user") {
        const said = [...lines([[clean(item.text), "bold"]]).flatMap(l => wrap(l, n - 4)), ...(item.pictures?.length ? [[[`${item.pictures.length} picture${item.pictures.length === 1 ? "" : "s"}`, "dim"]]] : [])], strip = said.map(l => pad([["▌", "orange strip"], [" ", "strip"], ...l.map(([t, s]) => [t, `${s} strip`])], n, "strip"));
        return { kind: "said", all: how.plain ? strip : [[["▄".repeat(n), "#151b24"]], ...strip, [["▀".repeat(n), "#151b24"]]] };
    }
    if (item.t === "text") { const all = indent(prose(item.text, n - 4)); if (how.live && all.length) all[all.length - 1] = [...all.at(-1), ["▌", "orange"]]; return { kind: "text", all }; }
    if (item.t === "think") {
        if (!how.live && !how.whole) return { small: [[`thought ${item.ms != null ? took(item.ms) : ""}`.trim(), "dim"]] };
        const text = lines([[clean(item.text).trim(), "italic dim"]]).flatMap(l => wrap(l, n - 7));
        return { kind: "think", all: [[["  ◇ ", "violet"], [item.ms != null ? `thought ${took(item.ms)}` : "thinking…", how.live ? "teal" : "dim"]], ...(how.whole ? text : text.slice(-3)).map(l => [["    ", ""], ...l])] };
    }
    if (item.t === "note") {
        const room = item.kind === "compact" || item.kind === "shed", says = room ? (item.state && item.state !== "done" ? "Making room: the context is nearly full, and your task goes on by itself afterwards." : "Room was made: the earlier conversation stands in a short form for the model.") : item.text;
        return { kind: "note", all: indent(wrap([[clean(says), item.kind === "error" ? "bad" : "dim italic"]], n - 4)) };
    }
    if (SMALL[item.name] && !how.whole && item.state === "done") return { small: [[`${SMALL[item.name]} `, "dim"], ...cut([[about(item, how.folder), "soft"]], 44)] };
    return call(item, n, how);
}
const end = e => { const s = [e.took != null && took(e.took), e.written && `${number(e.written)} tokens`, e.written && e.wrote > 0 && `${number((e.written * 1000) / e.wrote)} tok/s`].filter(Boolean).join("  ·  "); return s ? [["  " + s, "faint"]] : null; };

/** The conversation's lines, each item's kept until it changes: `touch(n)` says one did, `touch()` all. */
export function conversation() {
    let kept = [], at = "";
    return {
        touch(n) { if (n === undefined) kept = []; else kept.length = Math.min(kept.length, Math.max(0, n)); },
        /** At `n` columns; `whole`: with everything unfolded; `plain`: for a terminal without colour. */
        lines(state, n, whole, plain = false) {
            const key = `${n} ${whole} ${state.chat.id}`, items = state.chat.items, last = items.length - 1, out = [];
            if (key !== at) [kept, at] = [[], key];
            let steps = [], before = "";
            const add = (kind, all) => { if (out.length && before !== "said" && !(before === "card" && kind === "card")) out.push([]); out.push(...all); before = kind; };
            const flush = () => { if (steps.length) add("steps", wrap([["  ◇ ", "violet"], ...steps.flatMap((s, i) => [...(i ? [["  ·  ", "faint"]] : []), ...s])], n - 2, { hang: [["    ", ""]] })); steps = []; };
            items.forEach((item, i) => {
                const live = state.busy && i === last;
                if (!kept[i] || live || kept[i].live) kept[i] = { live, ...draw(item, n, { folder: state.chat.folder || state.folder, whole, live, plain }), below: item.end && end(item.end) };
                const k = kept[i];
                if (k.small) steps.push(k.small); else if (k.all.length) { flush(); add(k.kind, k.all); }
                if (k.below) { flush(); out.push(k.below); before = "end"; }
            });
            flush();
            return out.length ? [...out, []] : out;
        },
    };
}
