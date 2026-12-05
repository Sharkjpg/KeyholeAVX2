// The check of the models' downloads and of writing them anew (app/models): `node app/tests/models.mjs`. No outside
// request: a server of its own on 127.0.0.1 stands in for the repositories, and small files of random bytes for the
// models, in a folder of their own under the system's temporary one.
import assert from "node:assert";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { downloads } from "../models/download.mjs";
import { rewriter } from "../models/rewrite.mjs";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-models-")), models = path.join(home, "models"), root = path.join(home, "keyhole");
fs.mkdirSync(path.join(root, "results", "cache"), { recursive: true }); // the rig's lock goes here: no git
const bytes = n => crypto.randomBytes(n), sha = b => crypto.createHash("sha256").update(b).digest("hex");
const big = bytes(6 << 20), small = bytes(300 << 10);
// A file of two shards, and another whose second shard is the same bytes as the first file's (as two quantizations'
// second parts are one n-gram table): that one is linked, not fetched.
const other = bytes(200 << 10);
const catalog = [{ id: "m", folder: "A-GGUF", repo: "someone/A-GGUF", revision: "abc", shards: [{ name: "a.gguf", size: big.length, sha256: sha(big) }, { name: "mmproj-a.gguf", size: small.length, sha256: sha(small) }] },
    { id: "n", folder: "B-GGUF", repo: "someone/A-GGUF", revision: "abc", shards: [{ name: "b.gguf", size: other.length, sha256: sha(other) }, { name: "b-2.gguf", size: small.length, sha256: sha(small) }] }];

// The repository's stand-in: each file by its name, from a byte on if asked for a range; `slow` makes it send in small
// pieces with a pause between them (for a pause to come in the middle); `wrong` sends other bytes.
let slow = 0, wrong = false;
const asked = [];
const server = http.createServer(async (req, res) => {
    const name = req.url.split("/").pop(), body = { "a.gguf": big, "mmproj-a.gguf": small, "b.gguf": other, "b-2.gguf": small }[name];
    asked.push([name, req.headers.range ?? ""]);
    if (!body) return res.writeHead(404).end();
    const from = +(/^bytes=(\d+)-$/.exec(req.headers.range ?? "")?.[1] ?? 0), part = (wrong ? bytes(body.length) : body).subarray(from);
    res.writeHead(from ? 206 : 200, { "content-length": part.length });
    for (let at = 0; at < part.length; at += 256 << 10) {
        if (!res.writable) return;
        res.write(part.subarray(at, at + (256 << 10)));
        if (slow) await sleep(slow);
    }
    res.end();
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const get = (url, options) => fetch(url.replace(/^https:\/\/huggingface\.co/, `http://127.0.0.1:${server.address().port}`), options);
let finished = 0;
const d = downloads({ folder: () => models, tell: () => {}, done: () => finished++, get, catalog });
const state = () => d.view()[0];
const until = async (test, what) => { for (let i = 0; i < 400; i++, await sleep(25)) if (test()) return; throw new Error("waited in vain for " + what + ": " + JSON.stringify(state())); };
const dir = path.join(models, "A-GGUF");
try {
    // 1. A download: both files come, are checked, and take their names; the address is the repository's at the revision.
    assert.deepStrictEqual([state().here, state().shards.map(f => f.here)], [false, [false, false]]);
    await d.start("m");
    assert.deepStrictEqual([state().here, finished, fs.readdirSync(dir).sort(), asked.map(([name, range]) => `${name} ${range}`)], [true, 1, ["a.gguf", "mmproj-a.gguf"], ["a.gguf ", "mmproj-a.gguf "]]);
    assert.ok(fs.readFileSync(path.join(dir, "a.gguf")).equals(big));
    // A file there at its size is left alone: a second start asks for nothing.
    asked.length = 0;
    await d.start("m");
    assert.deepStrictEqual(asked, []);
    // The second file: its own shard fetched, the shared one a hard link to the first file's (no request for it).
    await d.start("n");
    const linked = path.join(models, "B-GGUF", "b-2.gguf");
    assert.deepStrictEqual([d.view()[1].here, asked.map(([name]) => name), fs.statSync(linked).nlink, fs.readFileSync(linked).equals(small)], [true, ["b.gguf"], 2, true]);
    // A check reads each shard against its SHA-256; one changed since is named, not deleted. A delete takes the file's
    // shards, and the first file's copy of the shared one stays.
    await d.check("n");
    assert.strictEqual(d.view()[1].job ?? null, null);
    fs.writeFileSync(path.join(models, "B-GGUF", "b.gguf"), bytes(other.length));
    await d.check("n");
    assert.deepStrictEqual([d.view()[1].job.state, d.view()[1].job.error], ["error", "b.gguf differs from the SHA-256 expected: delete the file and download it again"]);
    d.remove("n");
    assert.deepStrictEqual([fs.readdirSync(path.join(models, "B-GGUF")), fs.existsSync(path.join(dir, "mmproj-a.gguf")), d.view()[1].here], [[], true, false]);
    let busy = true;
    assert.throws(() => downloads({ folder: () => models, tell: () => {}, get, catalog, running: () => busy }).remove("m"), /stop it first/);
    busy = false;

    // 2. A pause in the middle keeps what came, and the next start goes on from there with a range.
    fs.rmSync(dir, { recursive: true });
    [slow, asked.length] = [40, 0];
    const first = d.start("m");
    await until(() => state().job?.got > 1 << 20, "a part of the file");
    d.pause("m");
    await first;
    const kept = fs.statSync(path.join(dir, "a.gguf.part")).size;
    assert.deepStrictEqual([state().job.state, kept > 0 && kept < big.length], ["paused", true]);
    slow = 0;
    await d.start("m");
    assert.deepStrictEqual([state().here, asked[1], fs.readFileSync(path.join(dir, "a.gguf")).equals(big)], [true, ["a.gguf", `bytes=${kept}-`], true]);

    // 3. Bytes that are not the file's: it is deleted, never named, and the state says why.
    fs.rmSync(dir, { recursive: true });
    wrong = true;
    await d.start("m");
    assert.deepStrictEqual([state().job.state, /is not the file expected \(its SHA-256 differs\), so it was deleted/.test(state().job.error), fs.readdirSync(dir)], ["error", true, []]);
    wrong = false;

    // 4. A cancel in the middle deletes what came. A cancel of a file whose first shard came whole and whose second has
    // not come deletes that shard too: what came of the file is gone, not left unseen.
    slow = 40;
    const third = d.start("m");
    await until(() => state().job?.got > 1 << 20, "a part of the file");
    d.cancel("m");
    await third;
    assert.deepStrictEqual([state().job ?? null, fs.readdirSync(dir)], [null, []]);
    slow = 0;
    fs.writeFileSync(path.join(dir, "a.gguf"), big);
    assert.deepStrictEqual([state().here, state().got, state().part], [false, big.length, 0]);
    d.cancel("m");
    assert.deepStrictEqual(fs.readdirSync(dir), []);
    await d.start("m");

    // 5. Writing anew: refused while the engine runs; done, the files are the same bytes and nothing else is left.
    let running = true;
    const r = rewriter({ folder: () => models, root, tell: () => {}, running: () => running, catalog, big: 1 });
    assert.throws(() => r.start("m"), /the engine reads these files: stop it first/);
    running = false;
    r.start("m");
    await until(() => !r.busy(), "the files written anew");
    assert.deepStrictEqual([r.view().state, fs.readdirSync(dir).sort(), fs.readFileSync(path.join(dir, "a.gguf")).equals(big), fs.readFileSync(path.join(dir, "mmproj-a.gguf")).equals(small),
        fs.existsSync(path.join(root, "results", "cache", "rig.lock"))], ["done", ["a.gguf", "mmproj-a.gguf"], true, true, false]);
    console.log("ok");
} finally {
    server.close();
    fs.rmSync(home, { recursive: true, force: true });
}
