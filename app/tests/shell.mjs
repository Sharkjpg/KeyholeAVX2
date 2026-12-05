// The host's link to Keyhole.exe (app/host/shell.mjs), as Keyhole.exe holds it, with no window and no engine:
// `node app/main.mjs --app --shell` with settings and conversations of a scratch folder says its page's address on its
// standard output; the page's claim works once; a folder and a file asked for by the page's calls come to the standard
// output as dialogs, whose answers on the standard input are what the calls give (a cancel gives none); and when the
// standard input ends, the host ends by itself.
//
//   node app/tests/shell.mjs
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { APP } from "../common.mjs";
import { removed } from "./scratch.mjs";

const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-shell-")), work = path.join(home, "work"), adapter = path.join(home, "adapter.gguf");
fs.mkdirSync(work);
fs.writeFileSync(adapter, "");
fs.writeFileSync(path.join(home, "settings.json"), JSON.stringify({ v: 1, folder: work }));
let failed = 0;
const check = (ok, words) => { failed += !ok; console.log(`${ok ? "ok  " : "FAIL"} ${words}`); };
const t0 = Date.now();
const host = spawn(process.execPath, [path.join(APP, "main.mjs"), "--app", "--shell", "--settings", path.join(home, "settings.json"), "--chats", path.join(home, "chats")], { stdio: ["pipe", "pipe", "ignore"] });
const said = [], answers = [];
let rest = "";
host.stdout.setEncoding("utf8").on("data", chunk => {
    const lines = (rest + chunk).split("\n");
    rest = lines.pop();
    for (const line of lines) {
        const m = JSON.parse(line);
        said.push(m);
        if (m.dialog) host.stdin.write(JSON.stringify({ id: m.id, path: answers.shift() ?? "" }) + "\n");
    }
});
const ended = new Promise(resolve => host.on("exit", code => resolve({ code, at: Date.now() })));
try {
    for (let i = 0; i < 200 && !said.some(m => m.address); i++) await new Promise(resolve => setTimeout(resolve, 50));
    const address = said.find(m => m.address)?.address ?? "";
    check(/^http:\/\/127\.0\.0\.1:\d+\/$/.test(address), `the address, ${Date.now() - t0} ms after the start: ${address}`);
    const origin = new URL(address).origin, post = (route, body, token) => fetch(origin + route, { method: "POST", headers: { "content-type": "application/json", ...(token && { authorization: "Bearer " + token }) }, body: JSON.stringify(body) });
    const { token } = await (await post("/api/claim", {})).json();
    check(!!token && (await post("/api/claim", {})).status === 403, "the page's claim works once");
    answers.push(home);
    const folder = await (await post("/api/app/pick", { from: work }, token)).json();
    check(folder.folder === fs.realpathSync.native(home) && said.some(m => m.dialog === "folder" && m.from === work), `a folder: asked for at ${work}, given ${folder.folder}`);
    answers.push(adapter);
    const file = await (await post("/api/app/pick", { from: adapter, file: true }, token)).json();
    check(file.file === fs.realpathSync.native(adapter) && said.some(m => m.dialog === "file" && m.from === home), `a file: asked for in its folder, given ${file.file}`);
    answers.push("");
    const cancelled = await (await post("/api/app/pick", { from: work }, token)).json();
    check(cancelled.folder === "", "a cancelled dialog gives no folder");
    const released = Date.now();
    host.stdin.end();
    const end = await Promise.race([ended, new Promise(resolve => setTimeout(() => resolve(null), 15000))]);
    check(end?.code === 0, end ? `the host ended ${end.at - released} ms after its standard input did, code ${end.code}` : "the host did NOT end within 15 s of its standard input");
} finally {
    host.kill();
    await removed(home);
}
console.log(failed ? `${failed} FAILED` : "all ok");
process.exit(failed ? 1 : 0);
