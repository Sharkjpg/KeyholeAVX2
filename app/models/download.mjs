// The models' downloads, from their repositories at pinned revisions (catalog.mjs). A shard comes into NAME.part, which
// a pause keeps: the next start goes on from its end (an HTTP range); a cancel deletes what came. A shard whole is
// checked by its SHA-256 before it takes its name: one that differs is deleted, never used. A shard already there at its
// right size is left alone, and one whose bytes another file of the catalog already has here (the same SHA-256: two
// files' second parts that are one n-gram table) is made a hard link to it, not fetched again. One file downloads at a
// time: a file asked for meanwhile waits its turn, queued, in the order asked, so that a part two files share comes
// once. A download is refused at once where the drive lacks room for what is still to come of it and of the downloads
// before it, with 2 GB to spare. Besides: a file's shards checked against their SHA-256 on demand, and a file deleted.
// The only requests the app makes of its own are these, and only when the person asks for a file.
import fs from "node:fs";
import path from "node:path";
import { ITEMS, url, where } from "./catalog.mjs";
import { sha256 } from "./hash.mjs";

const MARGIN = 2e9; // bytes left free on the drive beyond a file's: for Windows and the rest
/** The bytes free on the drive of `dir`, or of its nearest folder that is there (a model's folder comes with its first
 *  download); Infinity where none can be read. */
export const free = dir => {
    for (let d = path.resolve(dir); ; d = path.dirname(d)) {
        try { const s = fs.statfsSync(d); return s.bavail * s.bsize; } catch {}
        if (path.dirname(d) === d) return Infinity;
    }
};
const size = file => fs.statSync(file, { throwIfNoEntry: false })?.size;
const refuse = (status, words) => Object.assign(new Error(words), { status });
const gb = n => `${(n / 1e9).toFixed(1)} GB`;
/** Whether an item's shard is here, in the models' folder `models`: at its size, or for a file made on this PC at any
 *  size (a tool of another version may have made it). */
export const present = (models, item, shard) => {
    const n = size(path.join(where(models, item), shard.name));
    return item.made ? n != null : n === shard.size;
};
/** The states of a job that is under way, and of a download that waits its turn. */
const UNDER_WAY = ["starting", "downloading", "checking"];

/** The downloads of the app: `folder()` is the models' folder now, `tell()` asks the page to be told (at most twice a
 *  second while bytes come), `done(id)` hears of a file whose shards are all there. `get` fetches and `catalog` is what
 *  can be downloaded (fetch and ITEMS, or the checks' stand-ins). `running()`: whether the engine runs (no delete then). */
export function downloads({ folder, tell, done = () => {}, say = () => {}, get = fetch, catalog = ITEMS, running = () => false }) {
    const jobs = new Map(); // an item's id: { kind, state, file, got, of, rate, error, abort }
    const queue = []; // the ids of the downloads that wait their turn, in the order asked
    let told = 0;
    const soon = (force = false) => { if (force || Date.now() - told > 500) { told = Date.now(); tell(); } };
    const at = (item, shard) => path.join(where(folder(), item), shard.name);
    const here = (item, shard) => present(folder(), item, shard);
    const find = id => { const item = catalog.find(i => i.id === id); if (!item) throw refuse(400, "no such file"); return item; };
    const underWay = j => !!j && UNDER_WAY.includes(j.state);
    /** The download under way, if one is: its item's id. */
    const current = () => [...jobs].find(([, j]) => j.kind === "download" && underWay(j))?.[0];

    /** What the page shows: each item, whether its shards are here, how much of them came, and its job's state (a
     *  queued download with its place in the queue). */
    function view() {
        return catalog.map(item => {
            const job = jobs.get(item.id), shards = item.shards.map(s => ({ name: s.name, size: s.size, here: here(item, s), part: size(at(item, s) + ".part") ?? 0 }));
            return { id: item.id, folder: where(folder(), item), here: shards.every(s => s.here), size: item.shards.reduce((n, s) => n + s.size, 0),
                got: shards.reduce((n, s) => n + (s.here ? s.size : s.part), 0), part: shards.reduce((n, s) => n + (s.here ? 0 : s.part), 0), shards,
                job: job && { state: job.state, file: job.file, got: job.got, of: job.of, rate: job.rate, error: job.error, bad: job.bad, place: job.state === "queued" ? queue.indexOf(item.id) + 1 : 0 } };
        });
    }

    /** Another item's shard here with these bytes, by the catalog's hash, at its full size: the shard to link to. */
    const twin = shard => {
        for (const other of catalog) for (const s of other.shards) if (s.sha256 && s.sha256 === shard.sha256 && s !== shard && size(at(other, s)) === s.size) return at(other, s);
        return null;
    };
    /** What is still to come of an item: each shard that is not here, has no twin here and none coming in a download
     *  before it (`before`, those items), less what of it came already. */
    const owed = (item, before = []) => item.shards.reduce((n, s) => {
        if (here(item, s) || twin(s) || before.some(b => b.shards.some(o => o.sha256 === s.sha256 && !here(b, o)))) return n;
        return n + s.size - Math.min(size(at(item, s) + ".part") ?? 0, s.size);
    }, 0);
    /** Refuses a download the drive has no room for: what is still to come of it and of the downloads before it, and 2 GB
     *  to spare. */
    function room(item, before) {
        const want = before.reduce((n, b, i) => n + owed(b, before.slice(0, i)), 0) + owed(item, before), has = free(where(folder(), item));
        if (has < want + MARGIN) {
            throw refuse(507, `${item.id} needs ${gb(want)} more on the drive${before.length ? ", with the downloads before it," : ""} and 2 GB to spare; the drive has ${gb(has)} free`);
        }
    }

    /** One shard: linked to its twin where there is one, else into its .part from where that ends, then checked, then named. */
    async function fetchShard(job, item, shard) {
        const dir = where(folder(), item), target = at(item, shard), part = target + ".part";
        if (here(item, shard)) return;
        fs.mkdirSync(dir, { recursive: true });
        const same = twin(shard);
        if (same) {
            try { fs.linkSync(same, target); say(`models: ${shard.name} linked to the same bytes already here`); return; } catch {} // another drive: fetched
        }
        let have = size(part) ?? 0;
        if (have > shard.size) { fs.rmSync(part, { force: true }); have = 0; }
        if (free(dir) < shard.size - have + MARGIN) throw new Error(`${dir} has ${(free(dir) / 1e9).toFixed(1)} GB free; ${shard.name} needs ${((shard.size - have) / 1e9).toFixed(1)} GB more and 2 GB to spare`);
        Object.assign(job, { state: "downloading", file: shard.name, got: have, of: shard.size, rate: 0 });
        soon(true);
        if (have < shard.size) {
            const res = await get(url(item, shard), { headers: have ? { range: `bytes=${have}-` } : {}, signal: job.abort.signal });
            if (!res.ok) throw new Error(`the server answered ${res.status} for ${shard.name}`);
            if (have && res.status !== 206) have = 0; // the server sent the whole file: it is written from its start
            const out = fs.createWriteStream(part, { flags: have ? "a" : "w" });
            const closed = new Promise((resolve, reject) => out.on("close", resolve).on("error", reject));
            let mark = { at: Date.now(), got: have };
            job.got = have;
            try {
                for await (const piece of res.body) {
                    if (!out.write(piece)) await new Promise(resolve => out.once("drain", resolve));
                    job.got += piece.length;
                    const now = Date.now();
                    if (now - mark.at >= 1000) { job.rate = ((job.got - mark.got) * 1000) / (now - mark.at); mark = { at: now, got: job.got }; soon(); }
                }
            } finally {
                out.end();
                await closed;
            }
        }
        if (size(part) !== shard.size) throw new Error(`${shard.name} came to ${size(part)} bytes of ${shard.size}: start it again to go on from there`);
        Object.assign(job, { state: "checking", file: shard.name, got: 0, of: shard.size, rate: 0 });
        soon(true);
        const hash = await sha256(part, { signal: job.abort.signal, progress: n => { job.got = n; soon(); } });
        if (hash !== shard.sha256) {
            fs.rmSync(part, { force: true });
            throw new Error(`${shard.name} is not the file expected (its SHA-256 differs), so it was deleted: start the download again`);
        }
        fs.renameSync(part, target);
    }

    /** Runs `work` as the item's job of `kind` (a download or a check): its state told as it goes, its end said in the
     *  host's log. A download's end, however it ends, lets the next queued one begin. */
    async function job(id, kind, what, work) {
        const item = find(id);
        if (underWay(jobs.get(id))) return;
        const j = { kind, state: "starting", file: "", got: 0, of: 0, rate: 0, error: "", abort: new AbortController() };
        jobs.set(id, j);
        soon(true);
        const t0 = Date.now();
        try {
            await work(j, item);
            if (!j.bad) jobs.delete(id);
            else Object.assign(j, { state: "error", error: `${j.bad.join(", ")} differ${j.bad.length === 1 ? "s" : ""} from the SHA-256 expected: delete the file and ${item.made ? "make" : "download"} it again` });
            say(`models: ${what} of ${item.id} done after ${((Date.now() - t0) / 1000).toFixed(0)} s`);
            if (!j.bad) done(id);
        } catch (e) {
            if (j.abort.signal.aborted) Object.assign(j, { state: j.cancelled ? "cancelled" : "paused", rate: 0 });
            else Object.assign(j, { state: "error", error: e.cause?.message ?? e.message, rate: 0 });
            if (j.cancelled) { jobs.delete(id); drop(item); }
            say(`models: ${what} of ${item.id} ${j.cancelled ? "was cancelled" : j.abort.signal.aborted ? "was paused" : "failed"}`);
        }
        soon(true);
        if (kind === "download") next();
    }
    /** The next queued download, once none is under way. */
    function next() {
        if (current()) return;
        const id = queue.shift();
        if (id) begin(id);
    }
    /** A download under way: the room for it looked at again (others may have filled the drive meanwhile), then its
     *  missing shards, one after another. */
    const begin = id => job(id, "download", "a download", async (j, it) => { room(it, []); for (const shard of it.shards) await fetchShard(j, it, shard); });

    /** Downloads a file's missing shards, or queues it while another downloads. A file made on this PC is not
     *  downloaded; one the drive has no room for is refused. */
    function start(id) {
        const item = find(id), j = jobs.get(id);
        if (item.made || item.checking || item.shards.some(s => !s.sha256)) throw refuse(409, item.made ? `${item.id} is not downloaded: it is ${item.made}` : `${item.id} is being checked on the engine: not offered yet`);
        if (j?.state === "queued" || (j?.kind === "download" && underWay(j))) return; // asked for already
        if (underWay(j)) throw refuse(409, `${item.id} is being checked: stop the check first`);
        const now = current(), before = [now, ...queue].filter(Boolean).map(find);
        room(item, before);
        if (!now) return begin(id);
        jobs.set(id, { kind: "download", state: "queued", file: "", got: 0, of: 0, rate: 0, error: "" });
        queue.push(id);
        say(`models: ${item.id} queued after ${before.length} download${before.length === 1 ? "" : "s"}`);
        soon(true);
    }
    /** Reads each shard that is here and compares its SHA-256 with the catalog's; one that differs is named, not deleted. */
    function check(id) {
        const item = find(id);
        if (!item.shards.some(s => s.sha256 && here(item, s))) throw refuse(409, `none of ${item.id}'s shards with a known SHA-256 is here`);
        if (jobs.get(id)?.state === "queued") throw refuse(409, `${item.id} is queued for its download`);
        return job(id, "check", "a check", async j => {
            j.bad = null;
            for (const shard of item.shards.filter(s => s.sha256 && here(item, s))) {
                Object.assign(j, { state: "checking", file: shard.name, got: 0, of: shard.size });
                soon(true);
                if ((await sha256(at(item, shard), { signal: j.abort.signal, progress: n => { j.got = n; soon(); } })) !== shard.sha256) (j.bad ??= []).push(shard.name);
            }
        });
    }
    /** Deletes a file's shards and what came of them (a shard linked from another file stays that file's). */
    function remove(id) {
        const item = find(id), j = jobs.get(id);
        if (running()) throw refuse(409, "the engine may read this file: stop it first");
        if (underWay(j) || j?.state === "queued") throw refuse(409, "pause or cancel its download first");
        jobs.delete(id);
        for (const s of item.shards) for (const f of [at(item, s), at(item, s) + ".part"]) fs.rmSync(f, { force: true });
        say(`models: ${item.id} deleted`);
        soon(true);
    }
    /** What a cancel deletes of a file: its shards' parts, and while the file is not whole, the shards that came whole
     *  (a file made on this PC keeps its shards; a shard linked from another file is only this file's name for it). */
    function drop(item) {
        const whole = item.shards.every(s => here(item, s));
        for (const s of item.shards) {
            fs.rmSync(at(item, s) + ".part", { force: true });
            if (!whole && !item.made) fs.rmSync(at(item, s), { force: true });
        }
    }
    /** Takes a queued download out of the queue: nothing of it was under way. */
    const unqueue = id => { const i = queue.indexOf(id); if (i >= 0) queue.splice(i, 1); jobs.delete(id); };
    /** A pause keeps what came, and the next start goes on from there; a queued download leaves the queue. A cancel
     *  stops a download and deletes what came of the file, the shards that came whole before it included (a queued one
     *  leaves the queue the same way); a check it only stops. */
    function pause(id) {
        const j = jobs.get(id);
        if (j?.state === "queued") { unqueue(id); say(`models: ${id} left the queue`); return soon(true); }
        j?.abort?.abort();
    }
    function cancel(id) {
        const j = jobs.get(id);
        if (underWay(j)) { j.cancelled = true; j.abort.abort(); return; }
        unqueue(id);
        const item = catalog.find(i => i.id === id);
        if (item) { drop(item); say(`models: what came of ${item.id} was deleted`); }
        soon(true);
    }
    return { view, start, check, remove, pause, cancel, busy: () => [...jobs.values()].some(j => underWay(j) || j.state === "queued") };
}
