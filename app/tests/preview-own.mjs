// The Start page's card with model files of one's own, for app/tests/preview.mjs (`--own`: these alone): a fine-tune that has all it needs, one whose n-gram table is
// missing, the fold that names the files beside one, another maker's file of Muse Glimmer without its draft model, one that runs, one that is gone from its drive, and
// a PC with no model at all, where the card offers to add one. The scripted engine (app/tests/fake.mjs, `inspect`) says of each what the real one would.
import fs from "node:fs";
import path from "node:path";
import { sparse } from "./scratch.mjs";

const SIZES = [[1240, 860], [760, 1000], [480, 1180]];

/** Draws them: `page` the browser's (app/tests/browser.mjs), `every(name, sizes)` a picture in both looks at each size, `go(place)` a place of the top bar, `box` the scratch
 *  copy, `settings` its store, `models` its models' folder and `picks.file` what its file dialog gives. */
export async function own({ page, every, go, box, settings, models, picks }) {
    const api = (route, body = {}) => page.run(`fetch(${JSON.stringify(route)}, { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: ${JSON.stringify(JSON.stringify(body))} }).then(r => r.json())`);
    const at = path.join(box.home, "My models"), put = (name, text) => { fs.mkdirSync(at, { recursive: true }); const file = path.join(at, name); fs.writeFileSync(file, text); return file; };
    const press = name => page.run(`document.querySelector("[data-name='${name}']").click()`);
    const pick = async (word, shown) => {
        await page.run(`(() => { const list = document.querySelector("[data-name=file]"); list.value = "${word}"; list.dispatchEvent(new Event("change")); })()`);
        await page.until(shown, `${word} shown`);
    };
    const add = async (name, text) => (await api("/api/app/own-add", { file: put(name, text) })).word;
    picks.file = put("mtp-Fable-5-Q4_0.gguf", "head");
    const whole = await add("Fable-5-35B-A3B-IQ4_XS.gguf", "whole"), bare = await add("Nightly-Coder-Q4_K_M.gguf", "no-table"), muse = await add("Muse-Glimmer-1.5-30B-Storyteller-i1-IQ3_XXS.gguf", "muse");
    await go("Engine");
    await page.until(`document.querySelector(".screen:not([hidden]) [data-name=file] option[value='${muse}']")`, "the files of one's own in the list");
    await pick(whole, `document.querySelector(".own-beside")`);
    await every("own-start", SIZES);
    await pick(bare, `document.querySelector("[data-name=own-table]")`);
    await every("own-start-table", SIZES);
    await press("own-change");
    await page.until(`document.querySelector("[data-name=own-edit]")`, "the fold");
    await press("own-mtp-custom");
    await page.until(`document.querySelector("[data-name=own-mtpFile]")`, "the head named by hand");
    await every("own-start-edit", SIZES);
    await press("own-change");
    await pick(muse, `document.querySelector(".sp-leaves") && document.querySelector(".own-beside")`);
    await every("own-start-muse", SIZES);
    await press("start");
    await page.until(`document.querySelector(".top-state .state").textContent === "Ready"`, "the engine ready");
    await every("own-chat", [SIZES[0]]);
    await go("Engine");
    await every("own-engine", [SIZES[0]]);
    await page.click("Stop");
    await page.until(`document.querySelector(".top-state .state").textContent === "Not running"`, "the engine to stop");
    // The Models screen: the families and their kinds, and the tab of one's own files; then a folder looked through that has two more.
    await go("Models");
    await page.until(`document.querySelector("[data-name=family-own]")`, "the tab of one's own files");
    await press("family-qwen4-35b");
    await every("own-models-kinds", SIZES);
    await press("family-own");
    await page.until(`document.querySelector("[data-panel='${whole}']")`, "a file of one's own in the panel");
    await every("own-models", SIZES);
    const downloads = path.join(box.home, "Downloads"), two = { "Muse-Glimmer-1.5-30B-Abliterated-Q4_K_M.gguf": 16.9e9, "Muse-Glimmer-1.5-30B-RP-i1-IQ3_M.gguf": 13.4e9 };
    sparse(downloads, two);
    for (const name of Object.keys(two)) { const f = fs.openSync(path.join(downloads, name), "r+"); fs.writeSync(f, "muse"); fs.closeSync(f); }
    picks.folder = downloads;
    await press("import-models");
    await page.until(`document.querySelector("[data-name=models-offered]")`, "the two files offered");
    await every("own-import", [SIZES[0], SIZES[2]]);
    await press("add-offered");
    await page.until(`document.querySelectorAll(".mfiles tbody tr").length === 5`, "the two added");
    await go("Engine");
    fs.rmSync(path.join(at, "Nightly-Coder-Q4_K_M.gguf"));
    await new Promise(resolve => setTimeout(resolve, 1500)); // a look at a file stands for a second
    await api("/api/app/check");
    await page.until(`document.querySelector(".screen:not([hidden]) [data-name=file]")`, "the Start page again");
    for (const p of settings.get().own) await api("/api/app/own-delete", { id: p.id });
    settings.set({ models: fs.mkdtempSync(path.join(box.home, "empty-")) });
    await api("/api/app/check");
    await page.until(`document.querySelector(".none-do [data-name=own-add]")`, "a PC with no model");
    await every("own-none", [SIZES[0], SIZES[2]]);
    settings.set({ models });
    await api("/api/app/check");
}
