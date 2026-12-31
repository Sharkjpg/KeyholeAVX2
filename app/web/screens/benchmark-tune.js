// The Benchmark tab's card "Tune this card" (app/tune.mjs): Tune, Re-check and Forget for the file chosen, a run's progress with Stop, what the file's tune
// comes to in three rows, one sentence of its state or of what goes on, and the report of a finished one to share. For a model that has nothing to tune, a sentence that
// says so stands alone. A question (a reply being written stops
// with the engine; Forget) takes the buttons' place. The words are tune.js's.
import { el, put } from "../ui/dom.js";
import { page, post } from "../ui/page.js";
import { shareRow } from "./benchmark-share.js";
import { wide } from "./benchmark-work.js";
import { ended, fileOf, progress, results, running, sentence, stateWords, tuneOf, tuning } from "./tune.js";

/** The card: its `node`, `draw(pick, measuring)` for the file chosen on the tab, `back()` as the person comes to the tab again, and `call()`, which leads
 *  them to the card. `again` draws the screen anew. */
export function tuneCard(again) {
    // `asked`: a question, { word, what }; `said`: a refusal, or what Forget and Share say, { word, text, bad }; `going`: a click is on its way, `stops`: one of Stop.
    let pick = null, asked = null, said = null, going = false, stops = false, told = 0, seen = 0; // `told`: the tune whose end is said here now, by its time; `seen`: one whose end was said before
    let left = false; // the focus was left on one of the buttons by a click: the one that stands there next takes it
    const word = () => pick?.word ?? "";
    const button = (name, words, does) => el("button", { type: "button", class: "btn small", "data-name": `tune-${name}`, onclick: () => { left = true; does(); } }, words);
    const tune = button("go", "Tune", () => begin(false)), check = button("recheck", "Re-check", () => begin(true)), forgets = button("forget", "Forget", () => ask("forget"));
    const stop = button("stop", "Stop", async () => { stops = true; again(); await post("/api/app/tune-stop"); stops = false; again(); }), yes = button("yes", "", () => (asked.what === "forget" ? forget() : begin(asked.what === "check", true))), no = button("cancel", "Cancel", () => { asked = null; again(); });

    /** Asks before what the person may not expect. */
    function ask(what) { [asked, said] = [{ word: word(), what }, null]; again(); }
    /** Begins a tune (`checks`: its saved tune judged again): the engine is stopped first where it runs, and a reply being written is asked about first. */
    async function begin(checks, sure = false) {
        const app = page.state.app, of = word();
        if (running(app) && page.state.busy && !sure) return ask(checks ? "check" : "tune");
        [asked, said, going] = [null, null, true];
        again();
        const answer = await post("/api/app/tune", { word: of, check: checks, stop: running(app), reply: sure });
        going = false;
        if (answer.status !== 200) said = { word: of, text: `${checks ? "Not checked" : "Not tuned"}: ${answer.error}.`, bad: true };
        again();
    }
    async function forget() {
        const of = word(), runs = running(page.state.app);
        asked = null;
        again();
        const answer = await post("/api/app/tune-forget", { word: of });
        said = { word: of, text: answer.status === 200 ? `${sentence(answer.said)}${runs ? " The engine that runs keeps its shapes until its next start." : ""}` : `Not forgotten: ${answer.error}.`, bad: answer.status !== 200 };
        again();
    }

    const count = el("span", { class: "benchmark-count", "data-name": "tune-count" }), line = el("span", {}), words = el("p", { class: "benchmark-words", role: "status", "data-name": "tune-words" });
    const rows = Array.from({ length: 3 }, () => ({ name: el("span", {}), got: el("span", {}) }));
    const share = shareRow("tune", "It holds the card, its driver and the verdict, no folder or name of yours: each one helps choose the shapes a release builds in.",
        done => { said = { word: word(), text: done ? "The rest of the report is on the clipboard: paste it where the form asks for it." : "The rest of the report could not be copied: use Copy report, and paste the whole of it.", bad: !done }; again(); });
    const buttons = [yes, no, stop, tune, check, forgets], head = el("div", { class: "card-head" }, el("h2", {}, "Tune this card"), count, buttons);
    const table = el("div", { class: "benchmark-rows" }, el("span", { class: "benchmark-line", "aria-hidden": "true" }, line), rows.map(r => el("div", { class: "benchmark-between" }, r.name, r.got)));
    const node = el("section", { class: "card benchmark-tune", "aria-label": "Tune this card", "data-name": "benchmark-tune" }, head, table, words, share.node);

    function draw(chosen, measuring) {
        const st = page.state, app = st.app, job = app.tune?.job;
        if (chosen?.word !== pick?.word) asked = null;
        pick = chosen;
        const none = !!pick?.blocks; // Muse Glimmer's kernels have no shapes to choose
        for (const part of [table, share.node]) put(part, none, "hidden");
        if (none) {
            for (const b of [count, ...buttons]) put(b, true, "hidden");
            put(words, "Nothing to tune for this model: its kernels are the same on every card.");
            put(words, "", "title");
            return put(words, "benchmark-words", "className");
        }
        const file = fileOf(app, word()), t = tuneOf(st, word()), under = tuning(app), mine = !!job && job.file === file?.id, far = under ? progress(job) : null, end = mine && job.since !== seen ? ended(job) : null, own = !!pick?.own;
        if (end) told = job.since;
        const off = under || going || measuring || !!app.tune?.forgetting || !file || t?.covers === false, saved = !!t?.entry;
        // Re-check judges a tune that runs or that a driver's update left unverified; a checked entry runs as it is, and one that the engine's defaults
        // outgrew has nothing left to judge (the engine forgets it). Forget takes any entry out.
        const question = asked?.word === word() && !under ? asked.what : "";
        for (const [b, no] of [[tune, off], [check, off || !saved || !["tuned", "unverified"].includes(t.state)], [forgets, off || !saved]]) { put(b, no, "disabled"); put(b, under || !!question, "hidden"); }
        for (const [b, there] of [[stop, under], [count, under], [yes, !!question], [no, !!question]]) put(b, !there, "hidden");
        put(yes, question === "forget" ? "Forget it" : "Stop it and go on");
        const why = measuring ? "This PC is being measured" : "";
        put(tune, why || (running(app) ? "The engine stops for it and starts again after" : "A few minutes"), "title");
        put(check, why || "The verdict alone on the saved tune, under a minute", "title");
        put(forgets, why || "Back to the defaults", "title");
        put(count, !far ? "" : stops ? "stopping" : far.count);
        wide(line, 100 * (far?.share ?? 0));
        results(t, app.pc?.gpu?.name).forEach(([name, got], i) => { put(rows[i].name, name); put(rows[i].got, got); });
        const [text, more] = !pick ? ["Choose a file to tune this card for."] : question === "forget" ? ["Forget this card's tune of this file? The defaults run from the engine's next start."]
            : question ? ["A reply is being written: the engine stops for the tune, and the reply with it."] : going ? ["The tune begins."]
            : under ? [mine ? far.words : `A tune of ${job.file} is under way: this file waits for it.`] : said?.word === word() ? [said.text, said] : end ? [end.words, end]
            : own ? ["A file of your own is not tuned here."] : [`${stateWords(t)}${t?.covers && running(app) ? " The engine stops for a tune and starts again after." : ""}`];
        put(words, text);
        put(words, more?.title ?? "", "title");
        put(words, `benchmark-words${more?.bad ? " bad" : ""}`, "className");
        share.draw(mine && job.state === "done" ? job.report : null);
        const at = document.activeElement;
        left &&= at === document.body || head.contains(at);
        if (left && (at === document.body || at.hidden || at.disabled)) buttons.find(b => !b.hidden && !b.disabled)?.focus({ preventScroll: true });
    }
    /** What was said before the person left the tab is said no more: the state is. */
    const back = () => { [seen, said, asked] = [told, null, null]; };
    /** The card in the middle of the screen, its first button with the focus, and marked for a moment. */
    function call() {
        node.scrollIntoView({ block: "center" });
        buttons.find(b => !b.hidden && !b.disabled)?.focus({ preventScroll: true });
        node.classList.remove("benchmark-called");
        void node.offsetWidth; // the mark begins again where it was already shown
        node.classList.add("benchmark-called");
    }
    return { node, draw, back, call };
}
