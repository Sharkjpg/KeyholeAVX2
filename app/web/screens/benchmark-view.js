// What the Benchmark tab says of a measurement, in words and numbers, from the app's state alone (app/bench.mjs): the figures of the
// run under way as its engine tells them, of the one just done, or of the last one kept for the file. No element is made here, so
// that app/tests/bench-words.mjs reads it all without a page. A model without experts (Muse Glimmer: a file with `blocks`) has no map, no picks and no time of
// the CPU's or the drive's: where its blocks lie and the parts of a pass stand in their place.

const places = n => x => x.toLocaleString("en-US", { minimumFractionDigits: n, maximumFractionDigits: n });
export const [whole, one, two] = [places(0), places(1), places(2)];
const NONE = "\u2013", pct = n => `${one(n)}%`, sum = list => list.reduce((a, b) => a + b, 0);
/** A figure in its words, or a dash where it is not known. */
const or = (n, words) => (n == null ? NONE : words(n));
/** Whether an extra of the catalog, by its id, is what a start drafts with: a drafting head, or Muse Glimmer's draft model. */
const drafts = id => /^(mtp|dflash)-/.test(id);

/** The three runs of a measurement (app/bench/tests.mjs): the host's word while each is under way, its place among a result's figures, its name
 *  and its tokens. */
export const RUNS = [
    { state: "writing", key: "writing", name: "Writing", tokens: 3000 },
    { state: "reading", key: "tool", name: "Tool's result", tokens: 1200 },
    { state: "long", key: "long", name: "Long prompt", tokens: 16384 },
];
export const underWay = job => !!job && ["waiting", ...RUNS.map(r => r.state)].includes(job.state);

/** Where the tab stands with the file `pick`: the host's `job` where it is of this file, `under` while that runs, its `run`, and how far that is
 *  (`live`, null where the engine does not say); the `figures` to show (a job's own, else the last result kept), `fresh` where they are of a
 *  measurement done since the app started; and `fast`, whether they are of Faster reading, by the engine's own word, or a measurement now would ask for it. */
export function stand(app, pick) {
    const last = app.bench?.job, under = underWay(last) && last.word === pick?.word;
    // One of the other kind, Faster reading switched on or off since, is not this file's now (app/bench/history.mjs, `shows`).
    const job = under || (last && last.word === pick?.word && (pick.fast ? last.fast || last.asked : !last.fast)) ? last : null, fresh = job?.state === "done", figures = under || fresh ? job : app.bench?.last?.[pick?.word] ?? null;
    return { job, under, fresh, run: RUNS.find(r => r.state === job?.state) ?? null, live: under ? job.live : null, figures, fast: !!(figures ?? pick)?.fast };
}

const day = at => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
const rate = live => (live?.s > 0 && live.tokens > 0 ? live.tokens / live.s : null);
/** Whether what the engine tells now is of the part that this run measures: the reply, or the prompt. */
const measured = (run, live) => !!live && (run?.key === "writing" ? /^writ/ : /^read/).test(live.at);
/** The speed of the run under way as far as it is, in tokens a second, or null. */
export const speed = ({ run, live }) => (measured(run, live) ? rate(live) : null);
/** How much of the run's part under way is done, from 0 to 1. A prompt that goes through the model at once is as far as its layers. */
const done = live => (live?.of ? (live.tokens + (live.layer != null && live.pieces ? sum(live.pieces) * live.layer / live.layers : 0)) / live.of : 0);

/** The four figures on top: { name, got, unit, sub, now (the run under way), share (of its line), was (from a result kept before) }. */
export function kpis(app, pick, s = stand(app, pick)) {
    const { figures: f, under, run, live } = s, got = f?.got ?? {}, was = !under && !s.fresh;
    const of = ({ key, state, tokens }, name, words, places) => {
        const now = under && run?.state === state, value = now ? speed(s) : got[key] ?? null;
        return { name, unit: "tok/s", now, was, got: or(value, places), sub: !now && value && key !== "tool" ? `${whole(tokens)} tokens in ${one(tokens / value)} s` : words, share: now ? (measured(run, live) ? done(live) : 0) : under && value ? 1 : 0 };
    };
    // While the reply is written, the passes so far; an engine without a drafting head counts none.
    const pass = under && run?.key === "writing" ? (measured(run, live) && live.passes ? live.tokens / live.passes : null) : got.pass ?? null, d = f?.drafts, start = app.starts?.[pick?.word], drafter = pick?.blocks ? "draft model" : "drafting head";
    const head = start?.used?.some(drafts) ? `with the ${drafter}` : start?.without?.some(drafts) || f?.verdict?.limit === "head" ? `no ${drafter}` : "\u00a0";
    return [of(RUNS[0], "Writing", "3,000 tokens of code", one), of(RUNS[1], "Reading a tool's result", "1,200 tokens, 300 at a time", whole), of(RUNS[2], "Reading a long prompt", "16,384 tokens", whole),
        { name: "Tokens a pass", unit: "", now: false, was, got: or(pass, two), sub: d?.made && !(under && run?.key === "writing") ? `${whole(d.made)} drafts, ${Math.round(100 * d.kept / d.made)}% kept` : head, share: 0 }];
}

/** The pieces that the prompt goes through the model in: their size, how many there are, and the first and the last of those under way, from 1. */
function pieces(live) {
    const size = live.size ?? live.pieces?.[0] ?? live.of, first = Math.floor(live.tokens / size) + 1;
    return { size, all: Math.ceil(live.of / size), first, last: first + (live.pieces?.length ?? 1) - 1, whole: size >= live.of };
}

/** What the engine does, in a few words; `ui`: the clicks on their way (`work`), `now`: the time, for an engine that tells no progress. */
export function doing(app, pick, ui = {}, now = Date.now(), s = stand(app, pick)) {
    const { job, under, run, live } = s;
    if (ui.asked && !under) return "waiting for the engine to stop";
    if (!under) return { done: "done", stopped: "stopped", error: "failed" }[job?.state] ?? "not measuring";
    if (ui.stops) return "stopping";
    if (job.state === "waiting") return job.holder ? "waiting for the GPU" : "starting";
    const nth = `run ${RUNS.indexOf(run) + 1} of 3`, went = `${Math.max(0, Math.round((now - job.stepSince) / 1000))} s`;
    if (!live) return `${nth}, ${job.step === "loading" ? "loading" : run.key === "writing" ? "writing" : "reading"}, ${went}`;
    if (live.at === "loading") return `${nth}, loading, ${Math.floor(100 * (sum(live.vram) + sum(live.ram)) / Math.max(1, sum(live.all)))}%`;
    if (live.at === "loaded") return `${nth}, loaded`;
    if (live.at === "read") return `${nth}, read`;
    if (live.at === "reading") {
        const p = pieces(live);
        return `reading, ${p.whole && live.layer != null ? `layer ${live.layer + 1} of ${live.layers}` : `${p.first < p.last ? `pieces ${p.first} and ${p.last}` : `piece ${p.first}`} of ${p.all}`}`;
    }
    return `writing, ${live.passes ? `pass ${whole(live.passes)}` : `token ${whole(live.tokens)}`}`;
}

/** The line under the map: how long what the light shows takes, or how the prompt goes through. */
function slow({ under, live }) {
    if (!under || !live) return "";
    if (/^writ/.test(live.at) && live.s > 0) return `a ${live.passes ? "pass" : "token"} takes ${one(1000 * live.s / (live.passes || live.tokens))} ms, shown slower`;
    if (live.at !== "reading") return "";
    const p = pieces(live);
    return p.first < p.last ? "two pieces at once" : p.whole ? "the whole prompt in one pass" : `${whole(p.size)} tokens a pass`;
}

const LIMITS = { gpu: ["the GPU", "gpu"], cpu: ["the CPU's experts", "cpu"], drive: ["the drive", "drive"], memory: ["the GPU's memory is overfull"], head: ["no drafting head"], ram: ["the blocks in RAM"] };
/** A verdict (app/bench/verdict.mjs, whole.mjs) in one line, and the change that it names, or what a token and a pass take; of a model without experts
 *  (`blocks`) the passes, for its details have the token. */
function verdict(f, blocks) {
    const limit = f.verdict?.limit ?? f.limit, [what, part] = blocks && limit === "head" ? ["no draft model"] : LIMITS[limit] ?? [], ms = f.runs?.writing?.ms, share = part && ms ? Math.round(100 * ms[part] / sum(Object.values(ms))) : null;
    const token = f.got?.writing ? 1000 / f.got.writing : null, pass = token && f.drafts?.passes ? token * 3000 / f.drafts.passes : null;
    return [what ? `Limit: ${what}${share ? `, ${share}% of a written token's time` : ""}.` : ms ? "No one part limits it." : "",
        f.verdict?.change ?? (blocks ? pass && `${whole(f.drafts.passes)} passes of ${one(pass)} ms.` : token && `${one(token)} ms a token${pass ? `, ${one(pass)} ms a pass` : ""}.`) ?? ""];
}

/** What stands in the box under the bars: the reply's `text` with the `newest` pass's behind it, the prompt's `blocks` (0 read, 1 under way, 2 to
 *  come) with their words, or a `note` of two lines (`bad`: a refusal or a failure; `title`: the whole of what it shortens). */
function box(pick, { asked, said, writes }, s) {
    const { job, under, live, figures: f, run } = s, note = (first, second = "", more = {}) => ({ kind: "note", lines: [first, second], ...more });
    const about = writes ? "A reply is being written: it stops with the engine." : "About two minutes. The engine does not serve meanwhile.";
    if (said) return note(said, "", { bad: true, title: said });
    if (asked && !under) return note("The engine stops first.", about);
    if (!under) {
        if (!pick) return note("No model file here can be measured.", "The Models tab downloads one.");
        if (pick.tuneOnly) return note("This file can be tuned, not measured.");
        if (job?.state === "error") return note(`The measurement failed: ${job.error}.`, job.log ? `What the engine printed is in ${job.log}` : "", { bad: true, title: job.error });
        if (job?.state === "stopped") return note("Stopped: nothing of it was kept.", f ? "The figures are the last measurement's again." : about);
        const [limit, change] = f ? verdict(f, pick.blocks) : [];
        if (!limit) return note("Three runs: writing, a tool's result, a long prompt.", about);
        return note(limit, writes ? about : s.fresh || f.verdict?.change ? change : "Measuring takes about two minutes. The engine does not serve then.", { title: f.verdict?.line ?? "" });
    }
    if (job.state === "waiting") return job.holder ? note("Another job has the GPU: the first run waits for it.", job.holder, { title: job.holder }) : note("The first run starts.", about);
    if (/^writ/.test(live?.at) && run.key === "writing") return { kind: "text", text: live.text, newest: live.newest };
    if (/^read/.test(live?.at)) {
        const p = pieces(live), read = live.at === "read", layers = p.whole && live.layers != null, all = layers ? live.layers : p.all, from = read ? all : layers ? live.layer ?? 0 : p.first - 1, to = layers ? from : p.last - 1;
        return { kind: "pieces", blocks: Array.from({ length: Math.min(all, 64) }, (_, i) => (i < from ? 0 : i <= to ? 1 : 2)),
            words: read ? `${whole(live.of)} tokens read in ${one(live.s)} s` : layers ? `${whole(live.of)} tokens through layer ${from + 1} of ${all}` : `${whole(live.tokens)} of ${whole(live.of)} tokens read, ${whole(p.size)} a piece` };
    }
    if (job.step !== "loading" && (!live || live.at === "loaded")) return note(run.key === "writing" ? "A prompt of code is read, and 3,000 tokens written." : `${whole(run.tokens)} tokens are read.`, live ? "" : "This engine does not say how far it is.");
    return note(run.key === "writing" ? "The model loads." : "The model loads again: each run is a start of its own.", live?.all ? `${whole(live.all[0])} experts into VRAM, ${whole(live.all[1])} into RAM` : "");
}

const TIERS = ["VRAM", "RAM", "drive"], PARTS = ["GPU", "CPU", "drive"];
/** A bar under the map: its name, each part in words, and their shares, null where they are not known. */
const bar = (name, values, words, given) => ({ name, words: words.map((w, i) => [w, or(values?.[i] ?? null, given)]), shares: values && sum(values) > 0 ? values.map(v => 100 * v / sum(values)) : null });
/** The engine at work: what the map shows (`held`: each layer's experts in VRAM and in RAM of its `each`, null where not known; `words`: the same said) and
 *  `lights` (what goes through it now, null: nothing), the experts by tier, the two bars and the box under them. `ui`: the click of
 *  Measure on its way (`asked`), its refusal (`said`), whether the engine that it stops is writing a reply (`writes`), and a click of Stop on its way
 *  (`stops`). Of a model without experts there are the two bars and the box alone: its blocks by where they lie, in the run under way or that of the reply, and a
 *  written pass's milliseconds by its parts. */
export function work(app, pick, ui = {}, now = Date.now()) {
    const s = stand(app, pick), { under, run, live, figures: f } = s;
    if (pick?.blocks) {
        const vram = (under ? live?.blocks : f?.got?.blocks) ?? null, p = f?.runs?.writing?.pass;
        return { doing: doing(app, pick, ui, now, s), box: box(pick, ui, s),
            bars: [bar("The model's blocks", vram == null ? null : [vram, pick.blocks - vram], TIERS.slice(0, 2), whole), bar("Writing, ms a pass", p && [p.model, p.drafts, p.sampling], ["model", "drafts", "sampling"], one)] };
    }
    const layers = pick?.layers ?? 40, each = (pick?.experts ?? 10240) / layers;
    const held = under ? (live?.vram ? live : null) : f?.experts ?? null, vram = held ? sum(held.vram) : under ? null : f?.got?.vram ?? null, ram = held ? sum(held.ram) : null;
    // Of the run under way what its engine told of the part it measures, else of the reply of the figures shown.
    const of = under ? run ?? RUNS[0] : RUNS[0], at = under ? (measured(run, live) ? live : null) : f?.runs?.writing ?? null, ms = at?.ms ?? null, from = at?.from ?? null;
    const words = `${layers} layers from left to right, a column each: ${under ? "its experts in VRAM from below, those in RAM over them, lit as they are used" : !held ? "where its experts lie is known once this file is measured"
        : `its experts in VRAM from below, ${whole(vram)} in all, those in RAM over them, ${whole(ram)}, the rest on the drive`}`;
    return {
        doing: doing(app, pick, ui, now, s), slow: slow(s), layers, each, held, words, lights: under && /^(reading|writing)$/.test(live?.at) ? { ...live, whole: live.at === "reading" && live.layer != null } : null,
        tiers: [["VRAM", or(vram, whole)], ["RAM", or(ram, whole)], ["Drive", or(ram == null ? null : layers * each - vram - ram, whole)]],
        bars: [bar(`${of.name}, ms a token`, ms && [ms.gpu, ms.cpu, ms.drive], PARTS, one), bar("Its picks", from && [from.vram, from.ram, from.drive], TIERS, pct)],
        box: box(pick, ui, s),
    };
}

/** The details: when they were measured (`title`: the last time's sentence), the rows of the three runs, and the report to share, or null. A model without experts
 *  has a token's milliseconds whole, for all of them are the GPU's, and each run's load. */
export function details(app, pick, now = Date.now()) {
    const s = stand(app, pick), { under, job, fresh, figures: f } = s, changed = fresh && job.changed?.writing != null ? job.changed.writing : null;
    const beside = changed == null ? "" : Math.abs(changed) < 0.01 ? `; as on ${day(job.before.at)}` : `; ${one(Math.abs(100 * changed))}% ${changed > 0 ? "faster" : "slower"} than on ${day(job.before.at)}`;
    const cell = (part, key, words) => RUNS.map(r => or(f?.runs?.[r.key]?.[part]?.[key] ?? null, words)), each = of => RUNS.map(r => or(of(r.key) ?? null, one));
    return {
        when: under ? "measuring" : fresh ? `${now - job.since < 600000 ? "just now" : day(job.since)}, ${job.version}${beside}` : f ? `${day(f.at)}, ${f.version}` : "not measured yet", title: (fresh ? job.lastTime : f?.line) ?? "",
        rows: pick?.blocks ? [["ms a token", ...each(run => f?.got?.[run] && 1000 / f.got[run])], ["Load, s", ...each(run => f?.runs?.[run]?.load)]] : [["GPU, ms a token", ...cell("ms", "gpu", one)], ["CPU, ms a token", ...cell("ms", "cpu", one)], ["Drive, ms a token", ...cell("ms", "drive", one)], ["Picks from VRAM", ...cell("from", "vram", pct)]],
        report: under ? null : f?.report ?? null,
    };
}

/** The other graphics cards that were measured with the file, and this PC among them: its rows from the fastest writer down, each { name, writes, reads,
 *  shares, me }. While a measurement runs this PC keeps its place. A card with this PC's parts gives way to this PC's own numbers. */
export function cards(app, pick) {
    const s = stand(app, pick), { under, run, figures: f } = s, others = app.bench?.cards?.[pick?.word] ?? [], kept = under ? app.bench.last?.[pick.word]?.got : f?.got;
    const now = key => (under && run?.key === key ? speed(s) : f?.got?.[key] ?? null), mine = { name: "This PC", me: true, writes: now("writing"), reads: now("long") };
    const listed = others.filter(c => !c.own || !kept).map(c => ({ name: c.card, me: false, writes: c.writes, reads: c.reads, plain: !!c.plain })), place = kept?.writing ?? -1;
    const rows = [...listed.filter(c => c.writes >= place), mine, ...listed.filter(c => c.writes < place)], best = key => Math.max(1, ...rows.map(r => r[key] ?? 0)), [writes, reads] = [best("writes"), best("reads")];
    return { plain: rows.some(r => r.plain), rows: rows.map(r => ({ ...r, writes: or(r.writes, whole), reads: `${or(r.reads, whole)}${r.plain ? "*" : ""}`, shares: [100 * (r.writes ?? 0) / writes, 100 * (r.reads ?? 0) / reads] })),
        note: !pick ? "What a file gives on other PCs stands here." : pick.own ? "A file of your own: its numbers compare with no other PC's." : !others.length ? "No other card has been measured with this file yet." : "" };
}
