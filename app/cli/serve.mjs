// `keyhole-cli serve` (app/cli.mjs): a model file served to other programs as the app would start it.
import fs from "node:fs";
import path from "node:path";
import { KEYHOLE, engineExe } from "../common.mjs";
import { othersNow } from "../bench.mjs";
import { status, whyEnded } from "../engine/ended.mjs";
import { asked } from "../engine/faster.mjs";
import { address } from "../engine/lan.mjs";
import { served } from "../engine/modes.mjs";
import { says, take } from "../engine/rig.mjs";
import { running } from "../engine/running.mjs";
import { launch as launchEngine } from "../engine/serve.mjs";
import { dense, fitHere } from "../fit.mjs";
import { releaseHome, tidy } from "../host/update-install.mjs";
import { appOpen } from "../logs.mjs";
import { ITEMS, MODELS } from "../models/catalog.mjs";
import { lacking } from "../models/own.mjs";
import { ONLY, goesBy, takes } from "../settings.mjs";
import { SIGNS, gb, say } from "../terminal.mjs";
import { VERSION } from "../version.mjs";
import { asStarted, drafting } from "../web/figures.js";
import { choices, looked, noLoad, planned, startFor } from "./plan.mjs";
import { portTaken } from "./port.mjs";
import { inWords } from "./words.mjs";

/** Whether the engine at `port` has loaded its model (GET /health, 503 until then). */
const ready = port => fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(2000) }).then(r => r.status === 200, () => false);

/** What a start of a file of one's own goes without, by its kind ("mtp", "vision"), each with why: the file that was named for it is gone, or the engine found none
 *  that fits. A pull brings neither: it is of the list's files. */
function ownLacks({ own, file, said }, made, vars) {
    const extras = MODELS.find(m => m.id === file.of)?.extras ?? [], kinds = { mtp: ["head", own.mtpFile, "KEYHOLE_HEAD"], vision: ["vision", own.vision, "KEYHOLE_VISION"] }, none = lacking(own, said);
    return Object.entries(kinds).flatMap(([id, [kind, named, off]]) => {
        const x = extras.find(e => e.kind === kind && !e.made);
        return made.without.includes(id) ? [{ ...x, id, why: `there is no ${named}` }] : none.includes(x?.id) && vars[off] !== "0" ? [{ ...x, id, why: "none that fits lies beside the file or in the models' folder" }] : [];
    });
}

/** Serves a file as the app would start it, its engine's lines on this terminal, until it is asked to stop (Ctrl+C, a
 *  signal, `keyhole-cli stop`) or ends by itself; gives the exit status. Without `name`, the file the app would start.
 *  The rig is held meanwhile, as for every start (engine/rig.mjs); should this process be ended hard, the engine's watcher
 *  stops the engine and frees it (engine/watch.mjs). With `json` it says what it does as one JSON object a line on standard
 *  output (docs/other-tools.md, "A serve, as JSON lines"), and the engine's lines go to standard error. */
export async function serve(name, given, { engine = [engineExe()], json = false } = {}) {
    const line = json ? event => process.stdout.write(`${JSON.stringify(event)}\n`) : () => {};
    const start = await looked(startFor(name, given), given, engine);
    // A model that lies whole in VRAM finds its room beside what other programs hold of the card: its context is reckoned with that, where no engine is among them.
    if (dense(start.file) && given.pc?.gpu && !(await running(KEYHOLE)).line) given = { ...given, pc: { ...given.pc, gpu: { ...given.pc.gpu, others: await othersNow(engine) } } };
    if (dense(start.file) && given.flags?.KEYHOLE_RAM_GB != null) say(`--ram-gb is for models with experts: ${start.file.id} lies in the GPU's memory`);
    const chosen = choices(start, given), { vars } = chosen, { file, own } = start, made = planned(start, chosen, given, engine);
    if (!name) say(`${file.id}: no name was given, so the file that the app would start`);
    const f = dense(file) ? asStarted(fitHere(file, given.pc, +vars.KEYHOLE_CTX, given.loads), own ? vars.KEYHOLE_HEAD !== "0" && !!start.said.mtp?.file : drafting(made.used)) : null, not = f ? noLoad(file, f) : "";
    if (not) say(not); // the engine is started all the same, and ends where there is no room
    if (f?.fits && f.moved > 0) say(`${file.id}: the card has no room for ${gb(f.moved)} of the model, which lie in RAM: each GB there slows replies down`);
    if (f?.fits && f.slowsAt > 0) say(`${file.id}: the older part of this context lies in RAM, which takes ${gb(f.old)}: a chat slows down faster past ${f.slowsAt.toLocaleString("en-US")} tokens`);
    if (asked(vars) && !takes(ONLY.quick, goesBy(start.word, own?.family))) {
        say(`--faster-reading is for the exact modes of Qwen4-35B-A3B's files and for NemoChonk-Nano's and Muse Glimmer's: ${file.id} is read as without it`);
        delete vars.KEYHOLE_READ16;
    }
    const lacks = own ? ownLacks(start, made, vars) : [...made.without, ...made.faster].map(id => ({ ...ITEMS.find(i => i.id === id), why: `keyhole-cli pull ${file.id} brings it` }));
    for (const x of lacks) say(`${x.what} is not here${x.lack ? `, so ${x.lack}` : ", which writes faster"}: ${x.why}`);
    const end = new AbortController(), port = +(vars.KEYHOLE_PORT ?? 8080), url = `http://127.0.0.1:${port}/v1`, context = +vars.KEYHOLE_CTX, key = vars.KEYHOLE_LAN_KEY;
    let run = null;
    const stop = () => { end.abort(); run?.stop(); };
    for (const sign of SIGNS) process.on(sign, stop);
    const lan = key ? { url: `http://${await address()}:${port}/v1`, key } : null;
    line({ event: "start", version: VERSION, model: file.id, mode: start.word, url, port, context, ram_gb: made.args.includes("--ram-gb") ? +made.args[made.args.indexOf("--ram-gb") + 1] : null, lan, without: lacks.map(x => x.id) });
    const over = () => { line({ event: "done", model: file.id, stopped: true, exit_code: 0 }); return 0; };
    const rig = await take(KEYHOLE, { signal: end.signal, told: async who => {
        if (!who) return;
        line({ event: "waiting", for: says(who) });
        // By whom it was started, for how it is ended: the app open beside this terminal is the likeliest.
        const how = json ? "" : { app: "the app's Engine page stops it, ", "keyhole-cli": "keyhole-cli stop ends it, " }[(await running(KEYHOLE)).engine?.by] ?? "";
        if (!json) say(`waiting for the rig, held by ${says(who)}: this start goes on once that has ended; ${how}Ctrl+C ends this wait`);
    } });
    if (!rig) return over();
    try {
        const taken = await portTaken(port);
        if (taken) throw new Error(taken);
        // What an update left to finish or to delete here: no other update runs while the rig is held, but the app's own.
        if (releaseHome(KEYHOLE) && !(await appOpen(path.join(KEYHOLE, "results", "cache", "app.running")))) tidy(KEYHOLE, { say });
        if (lan && !json) say(`other devices on the network reach it at ${lan.url}, with the API key ${lan.key}`);
        for (let words = ""; ; words = "") {
            run = launchEngine({ root: KEYHOLE, program: engine, args: served(made.args, vars, port, made.family), env: { ...process.env, ...vars, ...made.env }, rig, by: "keyhole-cli",
                ...(json && { heard: text => { process.stderr.write(text); words = (words + text).slice(-8192); } }) });
            if (end.signal.aborted) run.stop(); // asked while the engine was being started
            if (run.child.pid) line({ event: "loading", pid: run.child.pid });
            // A stop asked by `keyhole-cli stop`, through the engine's stop file, is taken as this command's own: an engine that
            // does not see it (it looks from its GPU's opening on) is ended a little later. And the model loaded, for a program and for what follows.
            let loaded = false;
            const looking = setInterval(async () => {
                if (!end.signal.aborted && fs.existsSync(run.file)) return stop();
                if (!loaded && !end.signal.aborted && await ready(port) && !loaded) { loaded = true; line({ event: "ready", model: file.id, url, context }); }
            }, 250);
            const code = await run.ended, was = loaded;
            clearInterval(looking);
            loaded = true;
            if (!run.child.pid) throw new Error(`the engine could not be started: ${run.error() ? inWords(run.error()) : engine[0]}`);
            if (end.signal.aborted || run.stopped()) return over();
            // A load that ended with Faster reading on goes again without it (engine/faster.mjs): the card or its driver may not bear it.
            if (!was && asked(vars)) {
                say("the engine ended as it loaded, with Faster reading on: it is started again without it (--no-faster-reading leaves out this try)");
                vars.KEYHOLE_READ16 = "0";
                continue;
            }
            throw new Error(json && words ? whyEnded(words, code) : `the engine ended by itself, with ${status(code)}: its last lines above say why, and "What can go wrong" in docs/setup.md what to do`);
        }
    } finally {
        rig.release();
    }
}
