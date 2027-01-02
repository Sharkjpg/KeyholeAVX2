// The Models screen: the files that are here and those this PC would do best with, what the chosen one does on this PC with its effort and its context to be picked beside it, and the chats to go on with.
import NUMBERS from "../numbers.json" with { type: "json" };
import { asStarted, dense, effortOf, efforts, release, reply, shortOf } from "../web/figures.js";
import { bar, choices, frame, pill } from "./paint.mjs";
import { LOGO, logo } from "./logo.mjs";
import { ORANGE, RAMPS } from "./theme.mjs";
import { clean, number, size } from "./text.mjs";

const GIB = 2 ** 30, AUTO = 0, SHOWN = [32768, 65536, 131072, 262144, 524288, 1048576];
const gb = b => `${(b / 1e9).toFixed(1)}`, k = n => (n === AUTO ? "auto" : n >= 1048576 ? `${n / 1048576}M` : `${n / 1024}k`);
const ago = t => { const s = (Date.now() - t) / 1000; return s < 3600 ? `${Math.max(1, Math.round(s / 60))} min ago` : s < 86400 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} d ago`; };
/** A model of the catalog in few words, by its id there; another says its own. */
const NAMES = { "qwen4-35b": "Qwen4 35B", "qwen4-35b-gsq": "Qwen4 35B", "qwen4-35b-unc": "Qwen4 35B Uncensored", "qwen4-35b-swift": "Swift Qwen4 35B", "flash-next": "Qwen3.8 Flash-Next", nemochonk: "NemoChonk Nano", "nemochonk-unc": "NemoChonk Nano Uncensored", "muse-glimmer": "Muse Glimmer", "muse-glimmer-unc": "Muse Glimmer Uncensored" };

/** The rows that can be chosen, under the headings they stand below: { kind: "model", name, quant, file, word, item } of the catalog's files and of one's own (`file.own`, which is its own
 *  `item`), { kind: "chat", chat }. `search`: words that a row has to hold. */
export function groups(state, { everything = false, search = "" } = {}) {
    const app = state.app, by = app?.fits?.byFile ?? {}, items = new Map((app?.models ?? []).map(i => [i.id, i])), best = new Set([app?.fits?.fastest, ...Object.values(app?.fits?.picks ?? {}).map(p => p?.begin)].filter(Boolean)), lastly = app?.chosen ?? app?.settings?.mode, wanted = search.toLowerCase().split(/\s+/).filter(Boolean);
    const holds = words => wanted.every(w => words.toLowerCase().includes(w));
    const files = (app?.catalog ?? []).flatMap(m => m.files.filter(f => f.modes.length && !f.checking).map(f => ({ kind: "model", name: f.own ? f.name : NAMES[m.id] ?? (m.short || m.name), quant: f.own ? "" : shortOf(m.name.replace(/-GSQ-RCO$/, ""), f.id), file: f, word: f.modes[0].word,
        item: f.own ? f : items.get(f.id), fit: by[f.id], best: best.has(f.id) }))).filter(r => holds(`${r.file.own ? "" : r.file.id} ${r.name} ${r.file.version}`));
    const first = f => (f.file.modes.some(m => m.word === lastly) ? 0 : f.best ? 1 : 2), here = files.filter(f => f.item?.here || f.file.own).sort((a, b) => first(a) - first(b)), rest = files.filter(f => !here.includes(f));
    for (const f of here) if (f.file.modes.some(m => m.word === lastly)) f.word = lastly;
    return [["on this PC", here], [search ? "to download" : everything ? "all the others" : "good ones to get", everything || search ? rest : rest.filter(f => f.best || f.item?.job || f.item?.got > 0)],
        ["chats", (state.chats ?? []).filter(chat => holds(chat.title || "Untitled")).slice(0, 200).map(chat => ({ kind: "chat", chat }))]].filter(([, list]) => list.length);
}
export const rowsOf = all => all.flatMap(([, list]) => list);

// What a start of a row may be given: the efforts of its model, and the contexts that this PC has the room for.
export const modelOf = row => row.file.like ?? row.word; // a file of one's own goes by a start of its family
export const effortsOf = row => efforts(modelOf(row));
export const thinks = (row, draft) => effortOf(modelOf(row), draft.effort, draft.effortFor);
const fitAt = (app, row, n) => asStarted((n ? app.fitsAt?.[n]?.[row.file?.id] : app.fits?.byFile?.[row.file?.id]) ?? {}, !!app.starts?.[row.word]?.drafts); // Muse Glimmer's with its draft model only where that is there
/** The contexts to pick from, "auto" first, and of them those that this PC cannot hold. */
export function contextsOf(app, row, draft) {
    const list = app.contextsOf?.[row.word] ?? app.contexts ?? [], all = [AUTO, ...list.filter(n => SHOWN.includes(n) || n === draft.context)];
    return { all, off: all.filter(n => n && (fitAt(app, row, n).short > 0 || (dense(modelOf(row)) && fitAt(app, row, n).more > 0))) };
}
/** The context that a start of the row takes where `chosen` is chosen, as the window has it (web/screens/engine.js): that one, or where the row's model takes none so long, or lies whole in
 *  VRAM and this PC has not the room for it, the longest below it. */
export function contextOf(app, row, chosen) {
    const all = app.contextsOf?.[row.word] ?? app.contexts ?? [], held = dense(modelOf(row)) ? all.filter(n => !(fitAt(app, row, n).short > 0 || fitAt(app, row, n).more > 0)) : all, open = held.length ? held : all.slice(0, 1);
    return !chosen || !open.length || open.includes(chosen) ? chosen : Math.max(open[0], ...open.filter(n => n < chosen));
}
/** The next choice of a list behind the one that is, round and round, past those that are `off`. */
export const next = (all, on, off = [], by = 1) => { const open = all.filter(x => !off.includes(x)), i = open.indexOf(on); return open[(i + by + open.length) % open.length]; };

/** What the row's file writes and reads a second: as measured on this PC, else the reference PC's figures, which say whose they are. */
function speeds(state, row) {
    const here = state.app?.bench?.last?.[row.word]?.got, there = NUMBERS.files[row.word];
    return here?.writing ? { writes: here.writing, reads: here.long, where: "measured here" } : there ? { writes: there.faster?.writing ?? there.writing, reads: there.faster?.long ?? there.long, where: `on an ${NUMBERS.pc.split(" 16 GB")[0].replace("Radeon ", "")}`, elsewhere: true } : null;
}
const COMING = ["starting", "downloading", "checking", "queued"];
const share = ({ job: j, got, part, size: all }) => (j.state === "checking" ? j.got / Math.max(1, j.of) : (got - part + (j.got ?? 0)) / Math.max(1, all));
/** Whether the engine runs this row's model now. */
const runsNow = (app, row) => ["waiting", "starting", "loading", "ready"].includes(app?.phase) && !!row.file?.modes?.some(m => m.word === app.ran?.mode);

/** The groups `shown` as rows in a frame; `chats`: of the chats alone, without headings. */
function list(c, { state, chosen, everything, search, adding = null }, shown, x, y, w, h, chats = false) {
    const body = [], narrow = w < 64, ends = [w - 3, w - 14, w - (narrow ? 14 : 22)]; // on a narrow one the speeds are left to the chosen file's figures
    let at = 0;
    for (const [title, rows] of shown) {
        if (body.length) body.push(null);
        if (!chats) body.push(y => { c.put(x + 3, y, title, "faint"); if (title !== "chats") { c.right(x + ends[2], y, [["GB", "faint"]]); if (!narrow) c.right(x + ends[1], y, [["tok/s", "faint"]]); } });
        for (const row of rows) {
            const on = row === chosen;
            if (on) at = body.length;
            body.push(y => {
                if (on) { c.ground(x + 1, y, w - 2, 1, "chosen"); c.put(x + 1, y, "▌", "orange"); }
                if (row.kind === "chat") { c.right(x + w - 2, y, [[ago(row.chat.updated), "dim"]]); return c.line(x + 3, y, [[clean(row.chat.title) || "Untitled", on ? "bold" : "soft"]], w - 18); }
                const own = !!row.file.own, item = row.item, j = item?.job, tag = own ? "" : release(row.file, item), name = clean(row.name), wide = ends[2] - 9, first = own ? wide : Math.min(21, Math.max(10, Math.floor(wide * 0.52)));
                c.line(x + 3, y, [[name, on ? "bold" : "soft"]], first - 1);
                if (!own) c.line(x + 3 + first, y, [[row.quant, on ? "amber" : "dim"], ...(tag ? [[` ${tag}`, "orange"]] : [])], wide - first);
                if (item?.size) c.right(x + ends[2], y, [[gb(item.size), "dim"]]);
                const v = state.app?.bench?.last?.[row.word]?.got?.writing;
                if (!narrow) c.right(x + ends[1], y, [[v ? number(v) : "–", v ? (on ? "bold" : "soft") : "faint"]]);
                if (j && COMING.includes(j.state)) { bar(c, x + w - 12, y, 5, [[share(item), RAMPS.text]]); c.right(x + w - 2, y, [[`${Math.floor(100 * share(item))}%`, "violet bold"]]); }
                else c.right(x + w - 2, y, [runsNow(state.app, row) ? ["running", "teal"] : j?.state === "error" ? ["failed", "bad"] : row.fit?.short > 0 || row.fit?.more > 0 ? ["too big", "warn"] : row.best ? ["best here", "good"] : own && !item.here ? ["not there", "warn"] : item?.here ? ["ready", "dim"] : [row.file.made ? "not made" : item?.got > 0 ? "paused" : "get", "dim"]]);
            });
        }
    }
    const room = h - 2, from = Math.max(0, Math.min(at - Math.floor(room / 2), body.length - room)), files = (state.app?.catalog ?? []).reduce((n, m) => n + m.files.filter(f => f.modes.length && !f.checking).length, 0), in_ = shown.some(([, rows]) => rows.includes(chosen));
    frame(c, x, y, w, h, { title: chats ? "Chats" : "Models", glow: in_ ? ORANGE : "", right: chats ? null : adding != null ? [["its path  ", "orange"], [adding.length > w - 28 ? `…${adding.slice(29 - w)}` : adding, ""], ["▏", "orange"]] : search != null ? [["/ ", "orange"], [search, ""], ["▏", "orange"]] : [["+", "orange"], [" a file of your own   ", "dim"], ["/", "orange"], [" search", "dim"]], foot: chats ? null : [["a", "orange"], [everything ? " fewer" : ` all ${files} files`, "dim"]] });
    body.slice(from, from + room).forEach((draw, i) => draw?.(y + 1 + i));
    if (!body.length) c.line(x + 3, y + 1, [[search ? "Nothing of that name." : "Looking at the models' folder…", "dim"]], w - 6);
}

/** What the chosen row is and does, with the choices of its start. */
function detail(c, { state, chosen: row, draft }, x, y, w, h) {
    const app = state.app, room = h - 2, blocks = [], ctx = draft.context, line = pieces => y => c.line(x + 2, y, pieces, w - 4), ended = (pieces, right) => y => { c.line(x + 2, y, pieces, w - 4); c.right(x + w - 2, y, right); };
    if (!row) return frame(c, x, y, w, h, {});
    if (row.kind === "chat") {
        frame(c, x, y, w, h, { title: "Chat" });
        return void [[[clean(row.chat.title) || "Untitled", "bold"]], [[clean(row.chat.folder ?? ""), "dim"]], [[ago(row.chat.updated), "dim"]], [], [...pill("Open", true), ["  enter", "orange"]]].slice(0, room).forEach((l, i) => c.line(x + 2, y + 1 + i, l, w - 4));
    }
    const own = !!row.file.own, item = row.item, here = own || item?.here, j = item?.job, coming = j && COMING.includes(j.state), fit = fitAt(app, row, ctx), full = ctx || fit.context || 32768, effort = thinks(row, draft), v = speeds(state, row), { all, off } = contextsOf(app, row, draft), tight = room < 11, pages = Math.round((full * 0.75) / 500 / 50) * 50;
    frame(c, x, y, w, h, { title: own ? clean(row.name) : `${row.name}  ${row.quant}` });
    if (v) blocks.push([2, [ended([["writes", "dim"], ...(v.elsewhere ? [[`  ${v.where}`, "faint"]] : [])], [[number(v.writes), v.elsewhere ? "soft" : "sun bold"], [" tok/s", "dim"]]), ended([["reads", "dim"]], [[number(v.reads), v.elsewhere ? "soft" : "bold"], [" tok/s", "dim"]])]]);
    else blocks.push([1, [line([["not measured here yet: the window's Benchmark tab does it", "faint"]])]]);
    const fitting = (all, on, off) => { const list = choices(all, on, off); return size(list) <= w - (tight ? 14 : 5) ? list : [["‹ ", "orange"], [on, "bold"], [" ›", "orange"]]; }, pick = (key, name, says, list, text) => (tight ? [line([[key, "orange bold"], [` ${name.padEnd(8)}`, "dim"], ...list])] : [ended([[key, "orange bold"], [`  ${name}`, "bold"]], [[says, "faint"]]), y => c.line(x + 4, y, list, w - 5), y => c.line(x + 5, y, [[text, "dim"]], w - 7)]);
    blocks.push([5, pick("e", "effort", "how long it thinks", fitting(effortsOf(row), effort), `up to ${number(reply(full, effort) / 2)} tokens before it answers`)]);
    blocks.push([4, pick("c", "context", "how much it can hold", fitting(all.map(k), k(ctx), off.map(k)), `${ctx ? "" : `${k(full)} here, `}about ${number(pages)} pages${ctx ? ", slower as it fills" : ""}`)]);
    const card = app?.pc?.gpu?.bytes, ram = app?.pc?.ram, slot = row.file?.fit?.mean ?? row.file?.fit?.slot, text = fit.whole ? fit.keys : fit.lacks != null && slot ? Math.max(0, fit.loaded - (row.file.fit.experts - fit.lacks)) * slot : 0, held = fit.whole ?? (fit.vram ? fit.vram * GIB - text : 0), aside = fit.whole ? (fit.moved ?? 0) + (fit.old ?? 0) : (fit.ram ?? 0) * 1e9;
    const of = (name, parts, used, total) => y => { c.put(x + 2, y, name, "dim"); bar(c, x + 7, y, w - 20, parts); c.right(x + w - 2, y, [[used.toFixed(1), "bold"], [`/${Math.round(total)} GB`, "dim"]]); };
    if (card && held) blocks.push([3, [of("VRAM", [[held / card, RAMPS.vram], [text / card, RAMPS.text]], (held + text) / GIB, card / GIB), ...(ram && aside ? [of("RAM", [[aside / ram, RAMPS.ram]], aside / GIB, ram / GIB)] : [])]]);
    const act = coming ? [["p", "orange"], [" pauses it   ", "dim"], [`${Math.floor(100 * share(item))}%`, "violet bold"], [j.rate ? `  ${number(j.rate / 1e6)} MB/s` : "", "dim"]] : j?.state === "error" ? [[clean(j.error), "bad"]] : row.file.made && !here ? [["keyhole-cli pull makes it, or the window", "dim"]] // no download: the engine makes it from another file
        : [...pill(!here ? (item?.got > 0 ? "Go on" : "Download") : runsNow(app, row) ? (draft.context !== app.settings.context ? "Start again" : "To the chat") : "Start", true), ["  enter", "orange"], ...(here ? [] : [[`   ${gb(item?.size ?? 0)} GB`, "dim"]])];
    blocks.push([6, [y => { c.line(x + 1, y, act, w - 3); if (here && !tight && size(act) + 20 < w) c.right(x + w - 2, y, [["s", "orange bold"], [" settings", "dim"]]); }]]);
    const high = list => list.reduce((n, [, l]) => n + l.length, 0);
    let left = blocks;
    while (high(left) > room && left.length > 1) { const least = Math.min(...left.map(([rank]) => rank)); left = left.filter(([rank]) => rank !== least); }
    let at = y + 1;
    const gaps = room - high(left) >= left.length - 1;
    left.forEach(([, lines], i) => { if (i === left.length - 1 && gaps) at = y + h - 2 - (lines.length - 1); lines.forEach(draw => draw(at++)); if (gaps) at++; });
}

/** Draws it. `v`: the host's state, the `all` groups, the `chosen` row, the `draft` of a start (effort, context), what is searched for, the path of a file that is being `adding`, and `since` when the screen was opened. */
export function models(c, v) {
    const W = c.w, big = W >= LOGO.w + 8 && c.h >= 31, two = W >= 108, apart = c.h >= 28 && v.all.some(([t]) => t === "chats") && v.search == null, y = big ? 9 : 1, chatsHigh = apart ? Math.min(7, 2 + v.all.find(([t]) => t === "chats")[1].length) : 0, B = c.h - 1 - y - chatsHigh;
    if (big) {
        logo(c, 3, 2, v.since);
        const pc = v.state.app?.pc, x = Math.max(LOGO.w + 8, two ? 78 : 0), cpu = pc?.cpu?.name?.replace(/\((R|TM)\)/gi, "").replace(/\s+\d+-Core Processor$|\s+CPU\b.*$|\s+Processor$/i, "").replace(/^AMD /, "").trim();
        if (W - x > 20) [[pc?.gpu?.name?.replace(/^AMD /, ""), "soft"], [pc?.gpu?.bytes && `${Math.round(pc.gpu.bytes / GIB)} GB of VRAM`, "dim"], [cpu, "soft"], [pc?.ram && `${Math.round(pc.ram / GIB)} GB of RAM`, "dim"], [`Keyhole ${v.state.version}`, "orange"]].filter(([t]) => t).forEach(([t, s], i) => c.line(x, 3 + i, [[t, s]], W - x - 1));
    }
    const shown = apart ? v.all.filter(([t]) => t !== "chats") : v.all;
    if (two) { const A = Math.min(W - 46, Math.round(W * 0.63)); list(c, v, shown, 0, y, A, B); detail(c, v, A + 1, y, W - A - 1, B); }
    else { const h = B >= 26 ? 13 : B >= 15 ? 7 : 5; list(c, v, shown, 0, y, W, B - h); detail(c, v, 0, y + B - h, W, h); }
    if (apart) list(c, v, v.all.filter(([t]) => t === "chats"), 0, y + B, W, chatsHigh, true);
}
/** The keys of the chosen row. */
export const keysOf = (row, search) => [["↑↓", "choose"], ...(row?.file?.made && !row.item?.here ? [] : [["enter", row?.kind === "chat" ? "open" : row?.item?.here || row?.file?.own ? "start" : "download"]]), ...(search != null ? [["esc", "all of them"]] : [...(row && row.kind !== "chat" ? [["e", "effort"], ["c", "context"], ...(row.file.own ? [["del", "off the list"]] : row.item?.here ? [["del", "delete"]] : row.item?.job ? [["p", "pause"]] : [])] : []), ["tab", "next screen"], ["q", "quit"]])];
