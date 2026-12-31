// The Benchmark tab in each of its states, for app/tests/preview.mjs: nothing measured, waiting for the GPU, loading, the three runs of each model where they
// differ, done, stopped, failed, measured by an engine that does not say how far it is, a file of one's own, a file that only a tune covers, a model without
// experts, whole in VRAM and with blocks of it in RAM, the engine serving, the tune's own states, and no file here. The scripted engine stands still where a picture is taken (FAKE_RUN_HOLD, app/tests/fake.mjs).
import fs from "node:fs";
import path from "node:path";
import { take } from "../engine/rig.mjs";
import { STARTS } from "../models/catalog.mjs";
import { sparse } from "./scratch.mjs";

/** The window as it opens, and larger ones that hold the whole tab at each width it is looked at. */
const SIZES = [[1240, 860], [1240, 1020], [760, 1480], [480, 1960], [1920, 1080], [1000, 1300]];
const QWEN = "qwen4-35b-iq4xs", NEMO = "nemochonk-gsq-iq3xxs", SWIFT = "qwen4-35b-swift", GLIMMER = "muse-glimmer-gsq-iq3xxs";
const DRIVERS = ["AMD proprietary driver 26.12.1 (LLPC)", "AMD proprietary driver 26.20.1 (LLPC)"];

/** Draws them: `page` the browser's (app/tests/browser.mjs), `every(name, sizes)` a picture in both looks at each size, `go(place)` a place of the top
 *  bar, `box` the scratch copy, `settings` its store and `models` its models' folder. */
export async function benchmark({ page, every, go, box, settings, models }) {
    const env = vars => { for (const [name, value] of Object.entries(vars)) if (value == null) delete process.env[name]; else process.env[name] = value; };
    const api = (route, body = {}) => page.run(`fetch(${JSON.stringify(route)}, { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: ${JSON.stringify(JSON.stringify(body))} }).then(r => r.json())`);
    const doing = (words, what) => page.until(`${words}.test(document.querySelector("[data-name=benchmark-doing]").textContent)`, what, 1600);
    const press = name => page.run(`document.querySelector("[data-name=${name}]").click()`);
    const pick = word => page.run(`(() => { const list = document.querySelector("[data-name=benchmark-file]"); list.value = "${word}"; list.dispatchEvent(new Event("change")); })()`);
    /** Measure pressed, once the button's half second is over in which a second click is not taken. */
    const act = async () => { await new Promise(resolve => setTimeout(resolve, 600)); await press("benchmark-go"); };
    const state = async (name, hold, words) => { env({ FAKE_RUN_HOLD: hold }); await act(); await doing(words, name); await every(`benchmark-${name}`, SIZES); env({ FAKE_RUN_HOLD: null }); await act(); await doing(/^stopped$/, "the measurement stopped"); };
    const file = word => STARTS.find(s => s.word === word).file, put = word => sparse(path.join(models, file(word).folder), Object.fromEntries(file(word).shards.map(s => [s.name, s.size])));

    for (const word of [QWEN, NEMO, SWIFT, GLIMMER]) put(word);
    sparse(path.join(models, "Qwen4-35B-A3B-GGUF"), { "mtp-Qwen4-35B-A3B-Q4_0.gguf": 1000 });
    sparse(path.join(models, "NemoChonk-Nano-95B-A7B-Preview-GGUF"), { "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf": 1000 });
    sparse(path.join(models, "Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"), { "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf": 1000 });
    env({ FAKE_RUN_MS: "400", FAKE_TUNE_FAIL: null, FAKE_TUNE_MS: "400" });
    await api("/api/app/check");
    await go("Benchmark");
    await page.until(`document.querySelector("[data-name=benchmark-file] optgroup option")`, "the files, those that only a tune covers too");
    await pick(QWEN);
    await every("benchmark-new", SIZES);

    const held = await take(box.repo, { what: "a longer benchmark" });
    await act();
    await doing(/^waiting for the GPU$/, "the measurement to wait");
    await every("benchmark-waiting", SIZES);
    await act();
    await doing(/^stopped$/, "the measurement stopped");
    held.release();
    await state("loading", "load", /loading, 40%/);
    await state("writing", "write", /^writing, pass 286$/);
    await state("tool", "tool", /^reading, pieces 1 and 2 of 4$/);
    await state("long", "long", /^reading, pieces 7 and 8 of 16$/);
    env({ FAKE_RUN_FAIL: "1" });
    await act();
    await doing(/^failed$/, "the measurement failed");
    await every("benchmark-failed", SIZES);
    env({ FAKE_RUN_FAIL: null });
    await act();
    await doing(/^done$/, "the measurement's end");
    await every("benchmark-done", SIZES);
    await state("again", "write", /^writing, pass 286$/); // the second time, beside the first one's place among the cards
    await every("benchmark-stopped", SIZES);
    env({ FAKE_NO_PROGRESS: "1", FAKE_RUN_MS: "20000" });
    await act();
    await doing(/^run 1 of 3, writing, /, "an engine that does not say how far it is");
    await every("benchmark-older-engine", SIZES);
    env({ FAKE_NO_PROGRESS: null, FAKE_RUN_MS: "400" });
    await act();
    await doing(/^stopped$/, "the measurement stopped");

    await pick(NEMO);
    await state("nemo-long", "long", /^reading, layer 12 of 28$/);
    await act();
    await doing(/^done$/, "the measurement's end");
    await every("benchmark-nemo-done", SIZES);
    await pick(GLIMMER);
    await state("glimmer-writing", "write", /^writing, pass 259$/);
    await state("glimmer-long", "long", /^reading, piece 13 of 32$/);
    await act();
    await doing(/^done$/, "the measurement's end");
    await every("benchmark-glimmer-done", SIZES);
    env({ FAKE_ASIDE: "8" });
    await act();
    await doing(/^(?!done)/, "the next one's begin");
    await doing(/^done$/, "its end");
    await every("benchmark-glimmer-ram", SIZES);
    env({ FAKE_ASIDE: null });
    const mine = path.join(box.home, "my models", "A-fine-tune-of-my-own-with-a-long-name-Qwen4-35B-A3B-UD-IQ4_XS.gguf");
    fs.mkdirSync(path.dirname(mine), { recursive: true });
    fs.writeFileSync(mine, "GGUF a fine-tune of the model");
    settings.set({ own: [{ id: "a1", name: path.basename(mine, ".gguf"), model: mine, ple: "", mtp: "default", mtpFile: "", vision: "", family: "Qwen4-35B-A3B" }] });
    await api("/api/app/check");
    await page.until(`document.querySelector("[data-name=benchmark-file] [value='own:a1']")`, "the file of one's own");
    await pick("own:a1");
    await act();
    await doing(/^done$/, "the measurement's end");
    await every("benchmark-own", SIZES);
    await pick(SWIFT);
    await every("benchmark-tune-only", SIZES);

    // The tune: on its way, its end, forgotten, a driver's update after it, one that failed with words longer than a line, and the question before it.
    await pick(QWEN);
    env({ FAKE_TUNE_MS: "30000" });
    await press("tune-go");
    await page.until(`/^kernel/.test(document.querySelector("[data-name=tune-count]").textContent)`, "a tune's progress", 1200);
    await every("benchmark-tune-run", SIZES);
    await press("tune-stop");
    await page.until(`/^Stopped/.test(document.querySelector("[data-name=tune-words]").textContent)`, "the tune stopped", 1200);
    env({ FAKE_TUNE_MS: "400" });
    await press("tune-go");
    await page.until(`document.querySelector("[data-name=tune-share]").href`, "the tune's end", 1200);
    await page.until(`!document.querySelector("[data-name=tune-forget]").disabled`, "the tune kept", 1200);
    await every("benchmark-tune-done", SIZES);
    await press("tune-forget");
    await every("benchmark-tune-forget", SIZES);
    await press("tune-cancel");
    const kept = JSON.parse(fs.readFileSync(process.env.FAKE_TUNE, "utf8"));
    fs.writeFileSync(process.env.FAKE_TUNE, JSON.stringify({ ...kept, driver: DRIVERS[1], entry: { ...kept.entry, driver: DRIVERS[0] } }));
    env({ FAKE_TUNE_FAIL: `the verdict ended with exit code: 1 (error: the device was lost); what it printed is in ${["D:", "Programs", "a_folder_whose_name_takes_more_than_a_line_by_itself_in_the_narrowest_window_and_most_of_one_in_the_widest", "tune-last.log"].join("\\")}` });
    await press("tune-go");
    await page.until(`/^The tune failed/.test(document.querySelector("[data-name=tune-words]").textContent)`, "the tune's failure", 1200);
    await every("benchmark-tune-failed", SIZES);
    env({ FAKE_TUNE_FAIL: null });
    await pick(NEMO); // its words are the state's again: no tune of this file was tried
    await page.until(`/^Unverified/.test(document.querySelector("[data-name=tune-words]").textContent)`, "a tune left unverified", 1200);
    await every("benchmark-tune-unverified", SIZES);

    // With the engine serving, and a reply being written as Tune is pressed.
    await pick(QWEN);
    await api("/api/app/start", { mode: QWEN, effort: "medium", context: 0, folder: box.work });
    await page.until(`document.querySelector(".top-state .state").textContent === "Ready"`, "the engine ready", 1200);
    await go("Benchmark");
    await every("benchmark-serving", SIZES);
    await api("/api/app/stop");
    await page.until(`document.querySelector(".top-state .state").textContent === "Not running"`, "the engine stopped", 1200);

    fs.mkdirSync(path.join(box.home, "no models"));
    settings.set({ models: path.join(box.home, "no models"), own: [] });
    await api("/api/app/check");
    await page.until(`document.querySelector("[data-name=benchmark-go]").textContent === "Go to Models"`, "no file here");
    await every("benchmark-empty", SIZES);
    settings.set({ models });
}
