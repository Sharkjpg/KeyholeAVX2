// What the Benchmark tab says of a measurement in each of its states (app/web/screens/benchmark-view.js), from states made here: a part of the suite
// app/tests/bench.mjs, which needs no page for it.
import assert from "node:assert/strict";
import { cards, details, doing, kpis, stand, work } from "../web/screens/benchmark-view.js";

export function tabWords() {
    // The Benchmark tab's words and figures for a file, from the app's state alone. Never measured: dashes, and what a measurement is.
    const IQ = { word: "qwen4-35b-iq4xs", file: "Qwen4-35B-A3B-UD-IQ4_XS", layers: 2, experts: 512 }, at = (job, last = {}, more = {}) => ({ bench: { files: [IQ], last, cards: {}, job: job && { word: IQ.word, got: {}, runs: {}, step: "running", stepSince: 0, live: null, ...job } }, ...more });
    const says = (app, now, ui) => { const w = work(app, IQ, ui, now); return [w.doing, w.slow, w.tiers.map(t => t[1]).join(" "), w.bars.map(b => `${b.name}: ${b.words.map(x => x[1]).join(" ")}`), w.box.kind === "note" ? w.box.lines : w.box.kind === "text" ? w.box.text + "|" + w.box.newest : [w.box.blocks.join(""), w.box.words]]; };
    const two = "About two minutes. The engine does not serve meanwhile.", runs3 = ["Three runs: writing, a tool's result, a long prompt.", two];
    assert.deepEqual(says(at(null)), ["not measuring", "", "– – –", ["Writing, ms a token: – – –", "Its picks: – – –"], runs3]);
    assert.deepEqual(kpis(at(null, {}, { starts: { [IQ.word]: { used: ["mtp-Qwen4-35B-A3B-Q4_0"], without: [] } } }), IQ).map(k => [k.got, k.sub]), [["–", "3,000 tokens of code"], ["–", "1,200 tokens, 300 at a time"], ["–", "16,384 tokens"], ["–", "with the drafting head"]]);
    assert.deepEqual([details(at(null), IQ).when, details(at(null), IQ).report], ["not measured yet", null]);
    // Clicked, the engine that serves being stopped first; refused; waiting for a job that holds the GPU.
    assert.deepEqual([says(at(null), 0, { asked: true })[0], says(at(null), 0, { asked: true })[4][0], says(at(null), 0, { said: "Not measured: no." })[4][0], says(at(null), 0, { writes: true })[4][1]], ["waiting for the engine to stop", "The engine stops first.", "Not measured: no.", "A reply is being written: it stops with the engine."]);
    assert.deepEqual(says(at({ state: "waiting", holder: "a build" })).toSpliced(1, 3), ["waiting for the GPU", ["Another job has the GPU: the first run waits for it.", "a build"]]);
    // A run as its engine tells it: the load by its experts, a prompt in pieces two at a time, one that goes through the layers at once, the reply.
    const run = (state, live, more) => at({ state, step: live?.at === "loading" ? "loading" : "running", live, ...more }), both = { each: 256, picks: 8, vram: [200, 100], ram: [56, 100] }, split = { ms: { gpu: 0.6, cpu: 0.3, drive: 0.1 }, from: { vram: 91.3, ram: 8.6, drive: 0.1 } };
    assert.deepEqual(says(run("writing", { at: "loading", each: 256, vram: [200, 28], ram: [0, 0], all: [300, 156] })), ["run 1 of 3, loading, 50%", "", "228 0 284", ["Writing, ms a token: – – –", "Its picks: – – –"], ["The model loads.", "300 experts into VRAM, 156 into RAM"]]);
    assert.equal(says(run("long", { at: "loading", each: 256, vram: [0, 0], ram: [0, 0], all: [300, 156] }))[4][0], "The model loads again: each run is a start of its own.");
    assert.deepEqual(says(run("long", { at: "reading", ...both, tokens: 4096, of: 16384, pieces: [1024, 1024], s: 2, ...split })), ["reading, pieces 5 and 6 of 16", "two pieces at once", "300 156 56", ["Long prompt, ms a token: 0.6 0.3 0.1", "Its picks: 91.3% 8.6% 0.1%"], ["0000112222222222", "4,096 of 16,384 tokens read, 1,024 a piece"]]);
    assert.deepEqual(says(run("long", { at: "reading", ...both, tokens: 0, of: 16384, pieces: [16384], layer: 4, layers: 28, s: 1, from: split.from })), ["reading, layer 5 of 28", "the whole prompt in one pass", "300 156 56", ["Long prompt, ms a token: – – –", "Its picks: 91.3% 8.6% 0.1%"], [`0000${"1".padEnd(24, "2")}`, "16,384 tokens through layer 5 of 28"]]);
    assert.deepEqual(says(run("reading", { at: "reading", ...both, tokens: 900, of: 1200, pieces: [300], layer: 4, layers: 28, s: 1 })).toSpliced(2, 2), ["reading, piece 4 of 4", "300 tokens a pass", ["0001", "900 of 1,200 tokens read, 300 a piece"]]);
    assert.equal(says(run("writing", { at: "reading", ...both, tokens: 1024, of: 1354, pieces: [330], size: 1024, s: 1 }))[0], "reading, piece 2 of 2"); // the last piece is short
    assert.deepEqual(says(run("long", { at: "read", ...both, tokens: 16384, of: 16384, pieces: [1024, 1024], s: 7.57, ...split })).at(-1), ["0".repeat(16), "16,384 tokens read in 7.6 s"]);
    const wrote = { at: "writing", ...both, tokens: 924, of: 3000, passes: 219, s: 2.8, text: "let a = 1;", newest: "\n}", ms: { gpu: 2.5, cpu: 0.5, drive: 0.1 }, from: { vram: 96.6, ram: 3.3, drive: 0 } };
    assert.deepEqual(says(run("writing", wrote)), ["writing, pass 219", "a pass takes 12.8 ms, shown slower", "300 156 56", ["Writing, ms a token: 2.5 0.5 0.1", "Its picks: 96.6% 3.3% 0.0%"], "let a = 1;|\n}"]);
    assert.deepEqual(says(run("writing", { ...wrote, passes: 0 })).slice(0, 2), ["writing, token 924", "a token takes 3.0 ms, shown slower"]); // no drafting head
    assert.equal(says(run("writing", wrote), 0, { stops: true })[0], "stopping");
    // The figures on top: the run's under way as far as it is, those behind it done, those before it to come.
    const half = kpis(run("long", { at: "reading", ...both, tokens: 0, of: 16384, pieces: [16384], layer: 14, layers: 28, s: 5 }, { got: { writing: 325.74, pass: 4.22, tool: 1528.43 }, drafts: { passes: 711, made: 2815, kept: 2289 } }), IQ);
    assert.deepEqual(half.map(k => [k.got, k.sub, k.now, k.share, k.was]), [["325.7", "3,000 tokens in 9.2 s", false, 1, false], ["1,528", "1,200 tokens, 300 at a time", false, 1, false], ["–", "16,384 tokens", true, 0.5, false], ["4.22", "2,815 drafts, 81% kept", false, 0, false]]);
    assert.deepEqual(kpis(run("writing", wrote), IQ).map(k => [k.got, k.now]), [["330.0", true], ["–", false], ["–", false], ["4.22", false]]);
    assert.deepEqual(kpis(run("writing", { ...wrote, at: "reading", tokens: 1024, of: 1354, pieces: [330] }), IQ).map(k => k.got), ["–", "–", "–", "–"]); // the reply's prompt is not what the run measures
    // An engine that does not say how far it is: the run, what it does and its seconds.
    assert.deepEqual([["writing", "loading"], ["writing", "running"], ["long", "running"]].map(([state, step]) => doing(at({ state, step, stepSince: 1000 }), IQ, {}, 13400)), ["run 1 of 3, loading, 12 s", "run 1 of 3, writing, 12 s", "run 3 of 3, reading, 12 s"]);
    assert.deepEqual(says(at({ state: "long", got: { vram: 300 } }), 0)[4], ["16,384 tokens are read.", "This engine does not say how far it is."]);
    // Done: the verdict in a line, with the change it names or what a token and a pass take; what changed since the last time; and as a result kept, after a restart.
    const done = { at: "2026-12-18T10:00:00Z", version: "0.1.30", got: { writing: 325.74, pass: 4.22, vram: 300, tool: 1528, long: 2163 }, drafts: { passes: 711, made: 2815, kept: 2289 }, runs: { writing: { ms: { gpu: 2.5, cpu: 0.5, drive: 0.1 }, from: { vram: 96.6, ram: 3.3, drive: 0 } }, long: split }, experts: both, verdict: { limit: "gpu", line: "The whole of it.", change: null }, line: "Last measured.", report: { title: "T", text: "R" } };
    const over = more => at({ ...done, state: "done", version: "0.1.31", since: 1000, ...more });
    assert.deepEqual(says(over()), ["done", "", "300 156 56", ["Writing, ms a token: 2.5 0.5 0.1", "Its picks: 96.6% 3.3% 0.0%"], ["Limit: the GPU, 81% of a written token's time.", "3.1 ms a token, 13.0 ms a pass."]]);
    assert.deepEqual([["cpu", null], ["drive", "RAM."], ["memory", "Close them."], ["head", "Get it."], [null, null]].map(([limit, change]) => says(over({ verdict: { limit, line: "", change } }))[4]), [["Limit: the CPU's experts, 16% of a written token's time.", "3.1 ms a token, 13.0 ms a pass."], ["Limit: the drive, 3% of a written token's time.", "RAM."],
        ["Limit: the GPU's memory is overfull.", "Close them."], ["Limit: no drafting head.", "Get it."], ["No one part limits it.", "3.1 ms a token, 13.0 ms a pass."]]);
    assert.deepEqual([null, 0.004, 0.012, -0.03].map(writing => details(over({ before: { at: done.at }, changed: writing == null ? null : { writing } }), IQ, 2000).when), ["just now, 0.1.31", "just now, 0.1.31; as on 18 Dec", "just now, 0.1.31; 1.2% faster than on 18 Dec", "just now, 0.1.31; 3.0% slower than on 18 Dec"]);
    assert.deepEqual(details(over(), IQ, 2000).rows, [["GPU, ms a token", "2.5", "–", "0.6"], ["CPU, ms a token", "0.5", "–", "0.3"], ["Drive, ms a token", "0.1", "–", "0.1"], ["Picks from VRAM", "96.6%", "–", "91.3%"]]);
    const kept18 = at(null, { [IQ.word]: done });
    assert.deepEqual([says(kept18)[0], says(kept18)[4], details(kept18, IQ).when, details(kept18, IQ).title, details(kept18, IQ).report, kpis(kept18, IQ)[0].was], ["not measuring", ["Limit: the GPU, 81% of a written token's time.", "Measuring takes about two minutes. The engine does not serve then."], "18 Dec, 0.1.30", "Last measured.", done.report, true]);
    // Of a result that an earlier release kept only the numbers and the limit are there.
    const old = at(null, { [IQ.word]: { at: done.at, version: "0.1.30", got: done.got, limit: "gpu" } });
    assert.deepEqual([says(old)[2], says(old)[4][0], details(old, IQ).rows[0], details(old, IQ).report], ["300 – –", "Limit: the GPU.", ["GPU, ms a token", "–", "–", "–"], null]);
    // Stopped or failed: the last result kept is back. One of another kind (Faster reading switched on since) is not this file's now.
    assert.deepEqual(["stopped", "error"].map(state => { const app = at({ state, error: "the drive is gone" }, { [IQ.word]: done }); return [says(app)[0], says(app)[4][0], kpis(app, IQ)[0].got]; }), [["stopped", "Stopped: nothing of it was kept.", "325.7"], ["failed", "The measurement failed: the drive is gone.", "325.7"]]);
    const switched = { ...IQ, fast: true };
    assert.equal(kpis(over(), switched)[0].got, "–");
    // Whether the tab says Faster reading: as a measurement would ask for it now, and of one under way, done or kept as its engine said it, so that a card that cannot reads exactly.
    assert.deepEqual([[at(null), IQ], [at(null), switched], [run("writing", wrote, { asked: true, fast: true }), switched], [run("writing", wrote, { asked: true, fast: false }), switched], [over({ asked: true, fast: true }), switched], [over({ asked: true, fast: false }), switched], [over(), IQ],
        [at(null, { [IQ.word]: { ...done, asked: true } }), switched], [at(null, { [IQ.word]: { ...done, fast: true } }), switched]].map(([app, pick]) => stand(app, pick).fast), [false, true, true, false, true, false, false, false, true]);
    assert.equal(kpis(over({ asked: true, fast: false }), switched)[0].got, "325.7"); // measured with the switch on
    // One of the other cards whose long prompt was read without Faster reading is marked, where this PC's is read with it.
    const marks = plain => { const app = at(null); app.bench.cards = { [IQ.word]: [{ card: "A", writes: 419, reads: 2989, ...(plain && { plain }) }] }; const c = cards(app, IQ); return [c.rows[0].reads, c.plain]; };
    assert.deepEqual([marks(true), marks(false)], [["2,989*", true], ["2,989", false]]);
    // This PC among the other cards: last while nothing of it is known, at its last result's place while it is measured again, by its writing after. A PC of its parts gives way.
    const others3 = [{ card: "A", writes: 419, reads: 2989 }, { card: "B", writes: 326, reads: 2163, own: true }, { card: "C", writes: 47, reads: null }], ranks = (job, last) => { const app = at(job, last); app.bench.cards = { [IQ.word]: others3 }; return cards(app, IQ).rows.map(r => `${r.name} ${r.writes} ${r.reads}`); };
    assert.deepEqual(ranks(null), ["A 419 2,989", "B 326 2,163", "C 47 –", "This PC – –"]);
    assert.deepEqual(ranks({ state: "writing", live: { ...wrote, tokens: 1500, s: 3 } }), ["A 419 2,989", "B 326 2,163", "C 47 –", "This PC 500 –"]);
    assert.deepEqual(ranks({ state: "writing", live: { ...wrote, tokens: 1500, s: 3 } }, { [IQ.word]: done }), ["A 419 2,989", "This PC 500 –", "C 47 –"]);
    assert.deepEqual(ranks({ ...done, state: "done", got: { writing: 500, long: 3000 } }), ["This PC 500 3,000", "A 419 2,989", "C 47 –"]);
    assert.match(cards(at(null), { ...IQ, own: true }).note, /^A file of your own/);
}
