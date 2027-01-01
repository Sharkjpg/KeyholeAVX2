// What the page says of this card's tunes (app/tune.mjs), in words, from its state alone: the state of a file's tune for the Benchmark tab's card
// (benchmark-tune.js) and the Start page's line (tune-line.js), a run's progress, and how it ended. No element is made here.
//
// What the state is comes from the engine alone: the running engine's own word (/v1/models' `tune`) where it runs the
// file, else `engine inspect`'s account (the state, the tune file's entry, whether a tune covers the file). Where neither
// is known, nothing is said.
export const running = app => ["waiting", "starting", "loading", "ready"].includes(app.phase);
/** Whether a tune is under way. */
export const tuning = app => ["waiting", "running"].includes(app.tune?.job?.state);
/** The catalog's file that `word` starts; for one of one's own by its word on the Benchmark tab, "own:ID", what the host's tunes know it by (app/tune.mjs). */
export const fileOf = (app, word) => (app.catalog ?? []).flatMap(m => m.files).find(f => f.modes.some(x => x.word === word)) ?? ((app.bench?.files ?? []).some(f => f.own && f.word === word) ? { id: word } : null);
const day = date => { const d = new Date(`${date}T12:00:00`); return Number.isNaN(+d) ? date : d.toLocaleDateString("en-GB", { day: "numeric", month: "long" }); };
const pct = x => `${x >= 0 ? "+" : ""}${(100 * x).toFixed(1)}%`, count = n => Number(n ?? 0).toLocaleString("en-US");
/** A sentence of the engine's, as it stands alone. */
export const sentence = text => { const said = String(text ?? "").replace(/^./, c => c.toUpperCase()); return said && !/[.!?]$/.test(said) ? `${said}.` : said; };

/** The files a tune may cover, by their names: Qwen4-35B-A3B's and NemoChonk-Nano's (app/tune.mjs). */
const MAY = /Qwen4-35B-A3B|NemoChonk/;

/** What is known of the tune of `word`'s file: { file, state, entry, covers, note }; null where nothing is. */
export function tuneOf(st, word) {
    const app = st.app, file = fileOf(app, word);
    if (!file) return null;
    const known = app.tune?.files?.[file.id] ?? null, served = st.status?.served?.tune;
    const live = app.phase === "ready" && fileOf(app, app.ran?.mode)?.id === file.id && typeof served === "string" ? served : null;
    if (!known && !live) return null;
    // A running engine says none or unverified only of a file a tune covers, but built-in of any.
    return { file, state: live ?? known.state, entry: known?.entry ?? null, covers: known ? known.covers : MAY.test(file.id), note: known?.note ?? null };
}

/** The driver change that the load's line names ("the driver changed since this card was tuned (A to B)") without the words both drivers have, or "". */
function driverChange(note) {
    const [from, to] = (/the driver changed since this card was tuned \((.+?) to (.+?)\): the defaults run/.exec(note ?? "") ?? []).slice(1).map(name => name.split(" "));
    if (!from) return "";
    while (from.length > 1 && to.length > 1 && from[0] === to[0]) { from.shift(); to.shift(); }
    while (from.length > 1 && to.length > 1 && from.at(-1) === to.at(-1)) { from.pop(); to.pop(); }
    return `${from.join(" ")} to ${to.join(" ")}`;
}

/** What there is to say of the state beside whose shapes run (`results`), in a sentence. */
export function stateWords(t) {
    if (!t) return "";
    const e = t.entry;
    if (!t.covers) return "No tune is made of this file.";
    if (t.state === "built-in") return "A tune may find faster ones for this card.";
    if (t.state === "tuned") return e ? `Tuned on ${day(e.date)} with ${e.driver}.` : "This card's own shapes run.";
    if (t.state === "checked") return e ? `Checked on ${day(e.date)}: the defaults are best here.` : "Checked: the defaults are best here.";
    if (t.state === "unverified") { const moved = driverChange(t.note); return `Unverified${moved ? ` since the driver changed (${moved})` : ""}: the defaults run until a Re-check.`; }
    return t.state === "none" ? "Not tuned yet: a tune of a few minutes may make it faster." : "";
}
/** The same for the Start page's line, short. */
export function lineWords(t) {
    if (t.state === "tuned") return t.entry ? `tuned on ${day(t.entry.date)}` : "tuned";
    if (t.state === "checked") return "checked: the defaults are best here";
    if (t.state === "built-in") return "built-in shapes for this card's family";
    if (t.state === "unverified") return driverChange(t.note) ? "unverified since the driver changed: the defaults run" : "unverified: the defaults run";
    return "not tuned yet: a few minutes may make it faster"; // none, or forgotten
}

/** What a tune comes to, a row each: whose kernel shapes run (`gpu`: this PC's card, by its name), and what the tune gained in writing and in
 *  reading, with "left as built" where that is less than the 2% a change is kept for, and "when tuned" where its shapes do not run now. */
export function results(t, gpu) {
    const own = String(gpu ?? "").replace(/\((TM|R)\)/g, "").replace(/^(AMD Radeon(?= RX)|AMD|NVIDIA GeForce|NVIDIA|Intel) /, "").replace(/ (Graphics|GPU)$/, "");
    const shapes = !t ? "\u2013" : !t.covers ? "the engine's own" : { tuned: "this card's own", "built-in": `built in for ${own ? `the ${own}` : "this card's family"}`, none: "as built" }[t.state] ?? "the defaults";
    const gain = (part, share) => (t?.covers && share != null ? `${pct(share)}${!t.entry.kept?.[part]?.length ? ", left as built" : t.state === "unverified" ? ", when tuned" : ""}` : "\u2013"), v = t?.entry?.verdict;
    return [["Kernel shapes", shapes], ["Writing", gain("writing", v?.writes)], ["Reading", gain("reading", v?.reads)]];
}

/** A run under way: `words`, what it does; `count`, how far that is, as the engine counts it (a total may grow while the verdict is undecided, and a
 *  load for the shapes' bits alone and a second judging count anew); `share`, the same from 0 to 1. */
export function progress(job) {
    const step = job.step, what = job.check ? "Re-check" : "Tune";
    if (job.state === "waiting") return { words: job.holder ? `Waiting for the GPU: ${job.holder}.` : "Waiting for the engine to stop and the GPU to be free.", count: "waiting", share: 0 };
    if (!step) return { words: `${what}: the model loads.`, count: "loading", share: 0 };
    const unit = step.event === "searching" ? "kernel" : step.unit === "tokens" ? "token" : step.unit ?? "";
    return { words: `${what}: ${step.event === "searching" ? "searching for this card's fastest kernel shapes" : step.bits ? "checking the shapes' bits" : step.again ? "deciding once more, in a session" : "deciding, in a session"}.`,
        count: `${unit} ${count(step.done)} of ${count(step.total)}`, share: step.total ? Math.min(1, step.done / step.total) : 0 };
}

/** How the last run ended: `words`, `title` (the engine's own sentence, with the noise), `bad` where it failed; null while one is under way. */
export function ended(job) {
    const said = sentence(job.verdict?.said ?? job.done?.said);
    if (job.state === "stopped") return { words: "Stopped: nothing changed.", title: "" };
    if (job.state === "error") return { words: `The tune failed: ${job.error}.`, title: job.error, bad: true };
    if (job.state !== "done") return null;
    return { title: said, words: { tuned: "Kept: this card's own shapes run from the engine's next start.", checked: "The defaults are best here: nothing changes.",
        none: "Could not tell: the noise was too large. Close other programs and tune again." }[job.done?.state ?? job.verdict?.state] ?? said };
}

/** What a screen that says a tune's state is drawn again for: without the progress, which is written in place, so that
 *  a field being typed in is not taken away twice a second while a tune runs. */
export const tuneKey = app => JSON.stringify({ ...app.tune, job: app.tune?.job && { ...app.tune.job, step: null, holder: null } });
