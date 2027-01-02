// The Benchmark tab: Measure this PC (app/bench.mjs), which measures a file as the README does, and Tune this card (app/tune.mjs). On top the file, chosen from
// a list, and Measure, or Stop while it runs; four figures; the engine at work beside the details and the tune; and what other graphics cards gave with the
// same file. The tab is the same before, during and after a measurement: it is made once, and its words, bars and cells are written in place. While one runs
// the engine tells how far it is (`bench` events, ten a second at most), and what moves here moves in steps (benchmark-map.js).
import { release } from "../figures.js";
import { el, fill, put } from "../ui/dom.js";
import { drew, whenFree } from "../ui/hold.js";
import { page, post, redraw } from "../ui/page.js";
import { othersCard } from "./benchmark-cards.js";
import { detailsCard } from "./benchmark-details.js";
import { tuneCard } from "./benchmark-tune.js";
import { cards, details, kpis, one, stand, underWay, work } from "./benchmark-view.js";
import { wide, workCard } from "./benchmark-work.js";
import { chosenWord } from "./engine.js";
import { turn } from "./parts.js";
import { fileOf, running, tuning } from "./tune.js";

/** The steps of what moves, in ms. */
const STEP = 80;
let chosen = "", asked = false, said = null, ticking = 0, steps = 0, turned = 0; // the file chosen here; Measure's click on its way, until the measurement is told of; a refusal ({ word, text }); the timer; when the button last changed
let stops = false; // a click of Stop on its way: the run's engine ends within three seconds
let told = 0, seen = 0; // a measurement that stopped or failed, by its end's time: the one said here now, and one that was said before the person left the tab and is no more

/** The files of the list: those that can be measured, then those here that only a tune covers (fine-tunes of the catalog's). */
function files(app) {
    const measured = app.bench?.files ?? [], here = new Set((app.models ?? []).filter(i => i.here).map(i => i.id)), taken = new Set(measured.map(f => f.file));
    const rest = (app.catalog ?? []).flatMap(m => m.files).filter(f => !f.checking && f.modes.length && here.has(f.id) && !taken.has(f.id) && app.tune?.files?.[f.id]?.covers);
    return [...measured, ...rest.map(f => ({ word: f.modes[0].word, file: f.id, tuneOnly: true, layers: /NemoChonk/.test(f.id) ? 28 : 40, experts: /NemoChonk/.test(f.id) ? 14336 : 10240 }))];
}
/** The file shown: the one being measured, else the one chosen here, the last one measured, the Start page's, the first that other PCs measured. */
function pickOf(app, list) {
    const job = app.bench?.job, by = word => word && (list.find(f => f.word === word) ?? list.find(f => f.file === fileOf(app, word)?.id));
    return (underWay(job) && by(job.word)) || by(chosen) || by(job?.word) || by(chosenWord()) || list.find(f => f.reference) || list[0] || null;
}
/** The app's state for this tab. */
function state() {
    const app = page.state.app, job = app.bench?.job;
    return job && job.since === seen ? { ...app, bench: { ...app.bench, job: null } } : app;
}
const nameOf = (app, f) => [f.file.replace("NemoChonk-Nano-95B-A7B-Preview-", "NemoChonk-Nano-"), !f.own && release((app.catalog ?? []).flatMap(m => m.files).find(x => x.id === f.file), (app.models ?? []).find(i => i.id === f.file)), f.own && "(own file)"].filter(Boolean).join(" ");
const again = () => redraw.screens();

async function act() {
    if (asked || stops || performance.now() - turned < 500) return; // the second click of a double one, on a button that says another thing by now
    const app = state(), pick = pickOf(app, files(app));
    if (!pick) return redraw.go("models");
    if (underWay(app.bench?.job)) {
        stops = true;
        await post("/api/app/bench-stop");
        stops = false;
        return again();
    }
    [asked, said, chosen] = [true, null, pick.word];
    again();
    const answer = await post("/api/app/bench", { word: pick.word, stop: running(app) || app.phase === "stopping" }); // one that stops already is waited for
    if (answer.status === 200) return setTimeout(() => { asked = false; again(); }, 2000); // the host's word of it comes at once, and takes its place (`draw`)
    [asked, said] = [false, { word: pick.word, text: `Not measured: ${answer.error}.` }];
    again();
}

const lede = el("p", { class: "lede" }), list = el("select", { "data-name": "benchmark-file", "aria-label": "The file to measure", onchange: e => { [chosen, said] = [e.target.value, null]; again(); } });
const go = el("button", { type: "button", class: "btn primary", "data-name": "benchmark-go", onclick: act }), spoken = el("p", { class: "sr-only", role: "status" });
const figures = Array.from({ length: 4 }, () => {
    const name = el("span", {}), got = el("b", {}), unit = el("span", {}), sub = el("small", {}), bar = el("span", {});
    return { name, got, unit, sub, bar, node: el("div", { class: "benchmark-figure" }, name, el("div", {}, got, unit), sub, el("div", { class: "benchmark-line", "aria-hidden": "true" }, bar)) };
});
const working = workCard(), detail = detailsCard(), tune = tuneCard(again), others = othersCard();
const column = el("div", { class: "benchmark" },
    el("div", { class: "screen-head benchmark-head" }, el("div", {}, el("h1", {}, "Benchmark"), lede), el("div", { class: "benchmark-pick" }, list, go)), spoken,
    el("div", { class: "benchmark-kpis" }, figures.map(f => f.node)),
    el("div", { class: "benchmark-middle" }, working.node, el("div", { class: "benchmark-beside" }, detail.node, tune.node)),
    others.node);

const RUNNING = { waiting: "The measurement waits for the GPU.", writing: "Run 1 of 3: writing.", reading: "Run 2 of 3: reading a tool's result.", long: "Run 3 of 3: reading a long prompt.", stopped: "The measurement is stopped.", error: "The measurement failed." };
let listed = "";
/** The tab's words and figures brought up to the state as it is now. */
function draw() {
    const app = state(), all = files(app), pick = pickOf(app, all), s = stand(app, pick), busy = underWay(app.bench?.job), serves = running(app), key = JSON.stringify(all.map(f => [f.word, nameOf(app, f), !!f.tuneOnly]));
    if (["stopped", "error"].includes(s.job?.state)) told = s.job.since;
    if (busy) asked = false;
    goes(app, pick, s);
    if (key !== listed) {
        listed = key;
        const option = f => el("option", { value: f.word }, nameOf(app, f)), only = all.filter(f => f.tuneOnly);
        fill(list, all.filter(f => !f.tuneOnly).map(option), only.length > 0 && el("optgroup", { label: "Tune only" }, only.map(option)), !all.length && el("option", { value: "" }, "No file here"));
    }
    if (pick) put(list, pick.word, "value");
    put(list, busy || asked || !all.length, "disabled");
    put(lede, !pick ? "Measures a model file on this PC, and tunes the graphics card for it" : pick.tuneOnly ? "The card's kernel shapes for this file, as the app starts it" : `Exact, ${s.fast ? "with" : "without"} Faster reading, at a context of 32,768`);
    const label = asked ? go.textContent : !pick ? "Go to Models" : busy ? "Stop" : serves ? "Stop the engine and measure" : "Measure";
    if (go.textContent !== label) { if (go.textContent) turned = performance.now(); go.textContent = label; go.className = `btn ${busy ? "danger" : "primary"}`; }
    put(go, !busy && (!!pick?.tuneOnly || tuning(app)), "disabled");
    put(go, busy ? "" : tuning(app) ? "This card is being tuned" : pick && !pick.tuneOnly ? `${s.fast ? "Four" : "Three"} runs, about two minutes` : "", "title");
    detail.draw(details(app, pick));
    tune.draw(pick, busy || asked);
    put(spoken, s.job?.state === "done" ? `The measurement is done: writing ${one(s.job.got.writing)} tokens a second.` : RUNNING[s.job?.state] ?? "");
}

/** What goes on by itself while a measurement runs: the figures, the engine at work, and this PC among the other cards. */
function goes(app, pick, s = stand(app, pick)) {
    kpis(app, pick, s).forEach((k, i) => {
        const f = figures[i];
        put(f.name, k.name); put(f.got, k.got); put(f.unit, k.unit); put(f.sub, k.sub);
        wide(f.bar, 100 * k.share);
        put(f.node, `benchmark-figure${k.now ? " benchmark-now" : ""}${k.was ? " benchmark-was" : ""}`, "className");
    });
    working.draw(work(app, pick, { asked, stops, said: said?.word === pick?.word ? said?.text : "", writes: running(app) && page.state.busy }));
    others.draw(cards(app, pick));
}

const shown = () => redraw.shown?.() === "benchmark";
/** A step of what moves. The top bar's speed goes along, more slowly. */
function step() {
    if (!shown() || document.hidden) return halt();
    const app = page.state.app, busy = underWay(app?.bench?.job);
    if (busy) goes(app, pickOf(app, files(app)));
    if (busy && ++steps % 5 === 0) redraw.top?.();
    if (!working.step(performance.now(), page.still.matches) && !busy) halt();
}
const halt = () => { clearInterval(ticking); ticking = 0; };
const move = () => { ticking ||= setInterval(step, STEP); };
document.addEventListener("visibilitychange", () => { if (shown()) move(); });

/** The Benchmark tab, brought up to date; its parts stay as they were made. */
export function drawBenchmark(root) {
    if (root.dataset.screen !== "benchmark") {
        root.dataset.screen = "benchmark";
        [seen, said] = [told, null];
        tune.back();
        turn(root);
        whenFree(root, () => { fill(root, column); root.scrollTop = 0; drew(root); });
    }
    draw();
    move();
}
/** The tab with the file of `word` chosen, unless one is being measured; with `tunes`, at its card "Tune this card". */
redraw.benchmark = (word, tunes) => {
    if (word) chosen = word;
    redraw.go("benchmark");
    if (tunes) tune.call();
};
