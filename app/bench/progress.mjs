// What the engine tells of a measurement's run while it goes on: its lines `progress {JSON}` (engine/src/progress.rs says what each has; app/bench.mjs
// sets the variable that asks for them), read and put together into what holds now, for the Benchmark tab (app/web/screens/benchmark.js). An engine of a
// release before them tells none, and the tab then shows the step and its seconds.

/** The characters kept of the text a reply has so far: more than the tab has room for. */
const TEXT = 400;
/** The parts of a run, by the `at` of a line. */
const PART = { loading: "load", loaded: "load", reading: "read", read: "read", writing: "write", written: "write" };

/** What this line of the engine's output tells, or null where it is one of its other lines. */
export function toldOf(line) {
    if (!line.startsWith("progress {")) return null;
    try { return JSON.parse(line.slice("progress ".length)); } catch { return null; }
}

/** What holds of the run after `told`: with `live`, what held before it (null: nothing yet), the experts by layer as they were last told of (or how many of its blocks a
 *  model without experts has in VRAM, by its load's line: app/bench.mjs, `heard`), and of
 *  the same part of the run whatever `told` does not say anew. `size` is that of a prompt's pieces, of which the last may be shorter. A reply's text is
 *  `text` and then `newest`, what the last pass wrote. */
export function merged(live, told) {
    const part = PART[told.at], goesOn = PART[live?.at] === part, { each, picks, vram, ram, blocks } = live ?? {};
    const now = { ...(goesOn ? live : { each, picks, vram, ram, blocks }), ...told };
    if (told.pieces) now.size = Math.max(0, ...told.pieces, ...(goesOn ? [live.size ?? 0] : []));
    if (told.pieces && told.layer == null) delete now.layer; // it was of the pieces before these
    if (told.at === "read") delete now.layer; // every piece is through every layer
    if (part === "write") now.text = `${goesOn ? live.text + live.newest : ""}${told.text}`.slice(-TEXT).replace(/^[\udc00-\udfff]/, "");
    return now;
}

/** `tell` called at once, and at most every `ms` while it is asked for more often; the last time asked for is never left out. */
export function paced(tell, ms) {
    let last = 0, due = null;
    return () => { due ??= setTimeout(() => { [last, due] = [Date.now(), null]; tell(); }, Math.max(0, last + ms - Date.now())).unref(); };
}
