// Faster reading where a card does not bear it (app/engine/faster.mjs): the scripted engine ends by itself with it on, as it loads or as it reads its first prompt, and the app starts it
// again without it, a message under way included; the page says so, with the way back. Where a start without it ends too, or a long prompt has been read so here before, it is left on.
// A real browser without a window, the real host.
//
//   node app/tests/faster.mjs
import assert from "node:assert";
import fs from "node:fs";
import path from "node:path";
import { leftOut, proven } from "../engine/faster.mjs";
import { start } from "../host/start.mjs";
import { store } from "../settings.mjs";
import { gitBash } from "../tools/run.mjs";
import { open } from "./browser.mjs";
import { MODEL_FILES, removed, scratch, sparse } from "./scratch.mjs";

// The rule by itself: an engine that was asked for it and ended by itself before it had read a long prompt so, unless its words name a cause that a start without it would meet too; and one
// whose scores were no numbers, whatever it had read.
const env = { KEYHOLE_READ16: "1" }, BROKEN = "no score of the next token is a number: what the GPU computed is broken", LOST = "Error: the device was lost", FILE = "error: x.gguf: not a GGUF file";
assert.deepStrictEqual([[env, "", false], [env, LOST, false], [env, BROKEN, true], [env, LOST, true], [env, FILE, false], [{}, BROKEN, false], [{ KEYHOLE_READ16: "0" }, LOST, false]].map(([env, words, worked]) => leftOut({ env, words, worked })),
    [true, true, true, false, false, false, false]);
const record = run => `msg_3: 9000 prompt tokens, ${9000 - run} kept, ${run} run in 1.20 s = 1000.0 tok/s; 5 written in 0.10 s = 50.0 tok/s; finish_reason stop`;
assert.deepStrictEqual([proven([record(300)]), proven(["loaded in 3.0 s", record(4096)]), proven(["now msg_3: read 4096 of 9000 in 1.2 s"])], [false, true, false]);

const box = await scratch("keyhole-faster-"), settings = store(box.settings), models = path.join(box.home, "models"), WORD = "qwen4-35b-iq4xs";
sparse(models, MODEL_FILES);
settings.set({ models, mode: WORD, context: 32768 });
process.chdir(box.work);
const host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: true,
    claudeConfig: path.join(box.home, "claude.json"), app: { repo: box.repo, bash: gitBash(), settings, engine: box.engine, events: async () => "" } });
const page = await open(host.url + "/", box.home, { width: 1240, height: 860 });
const call = (route, body = {}) => page.run(`fetch(${JSON.stringify(route)}, { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: ${JSON.stringify(JSON.stringify(body))} }).then(r => r.status)`);
const field = name => `document.querySelector("[data-name='${name}']")`, state = `document.querySelector(".top-state .state")?.textContent`, reads = () => box.starts().map(s => s.env.KEYHOLE_READ16);
const go = name => page.run(`[...document.querySelectorAll(".place")].find(p => p.textContent.includes(${JSON.stringify(name)})).click()`);
const stopped = async () => { assert.strictEqual(await call("/api/app/stop"), 200); await page.until(`${state} === "Not running" && ${field("start")}`, "the engine stopped"); };
try {
    // Its switch is with the settings, on, and not on the Start page.
    await page.until(`${field("start")}`, "the Start page");
    assert.strictEqual(await page.run(`/Faster reading/.test(document.querySelector(".screen").textContent)`), false);
    await go("Settings");
    await page.until(`${field("faster")}?.checked`, "the switch, on");
    await go("Engine");
    await page.until(`${field("start")}`, "the Start page again");
    // A start whose load ends so, with and without it: tried once without, and said as any end is; the setting stays as it was.
    process.env.FAKE_BREAK16 = "any";
    await page.run(`${field("start")}.click()`);
    await page.until(`${field("ended")}`, "the start that ended for good");
    assert.deepStrictEqual([reads(), settings.get().faster, await page.run(`!!${field("slowed")}`)], [["1", undefined], true, false]);

    // Gone without a word as it loads: started again without it, which the page says once that engine runs; one click has it on again.
    process.env.FAKE_BREAK16 = "load";
    await page.run(`${field("start")}.click()`);
    await page.until(`${state} === "Ready"`, "the engine that reads without it");
    assert.deepStrictEqual([reads().slice(2), settings.get().faster], [["1", undefined], false]);
    await go("Engine");
    await page.until(`${field("slowed")}`, "the notice");
    assert.match(await page.run(`${field("slowed")}.textContent`), /^Faster reading is off now\. The engine ended by itself with it on, so Keyhole started it again without\. Its log's last word: .+\. Switch it on again Dismiss$/);
    await page.run(`${field("slowed-back")}.click()`);
    await page.until(`!${field("slowed")}`, "the notice gone");
    assert.strictEqual(settings.get().faster, true);
    await stopped();

    // As it reads its first prompt: the message goes to the engine started in its place, and its reply comes as if nothing had been.
    process.env.FAKE_BREAK16 = "read";
    await page.run(`${field("start")}.click()`);
    await page.until(`${state} === "Ready"`, "the engine that will end");
    assert.strictEqual(await call("/api/send", { text: "a first message" }), 200);
    await page.until(`/\\(the script is over\\)/.test(document.body.innerText)`, "the reply of the engine in its place");
    await page.until(`${state} === "Ready"`, "the turn's end");
    assert.deepStrictEqual([reads().slice(4), settings.get().faster, await page.run(`document.querySelectorAll(".note.error").length`)], [["1", undefined], false, 0]);
    await go("Engine");
    await page.until(`/no score of the next token is a number/.test(${field("slowed")}?.textContent)`, "why");
    await page.run(`${field("slowed-seen")}.click()`);
    await page.until(`!${field("slowed")}`, "the notice put away");
    assert.strictEqual(settings.get().faster, false);
    await stopped();

    // Once a long prompt was read so on this card and driver, an engine that ends does so for another reason: nothing is started again, and the setting stays.
    delete process.env.FAKE_BREAK16;
    settings.set({ faster: true });
    Object.assign(process.env, { FAKE_DEMO: "1", FAKE_END_MS: "4000" });
    await page.run(`${field("start")}.click()`);
    await page.until(`${state} === "Stopped by itself"`, "the end of an engine that had read well");
    assert.deepStrictEqual([reads().slice(6), settings.get().faster], [["1"], true]);
    const loads = JSON.parse(fs.readFileSync(path.join(path.dirname(box.settings), "loads.json"), "utf8"));
    assert.ok(loads[`${WORD} 32768`].faster, JSON.stringify(loads));
    if (page.errors.length) throw new Error("the page's errors:\n" + [...new Set(page.errors)].join("\n"));
    console.log("ok: an engine that ends with Faster reading on, as it loads or as it reads, is started again without it, its message with it; the page says so and has the way back; left on where it was something else");
} finally {
    page?.close();
    host?.quit();
    await host?.ended;
    process.chdir(path.dirname(box.home));
    await removed(box.home);
}
process.exit(0);
