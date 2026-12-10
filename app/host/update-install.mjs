// Keyhole's update in one click, in a release only: the folder the app runs from holds Keyhole.exe and runtime\node.exe
// and no .git (a git checkout is updated by git, never here). The release's zip (host/updates.mjs found it) is downloaded
// with its progress told, checked against the SHA-256 GitHub gives for it, and unpacked by Windows' own tar.exe (Git
// Bash's tar reads no zip) into this folder's .update\Keyhole-X.Y.Z, first into .update\part until it is whole.
// At the person's word the new version takes the old one's place in this same folder (`swap`): each file of the new
// release, and each file the old release listed (LIST) that the new one has not, is first moved aside into .update\old
// (Windows lets a running program's file be moved, though not deleted), then the new file is moved in. Nothing else in
// the folder is touched: the models, the logs, whatever the person keeps there; the settings and conversations are in
// %LOCALAPPDATA%\Keyhole. A move that fails undoes every move made, and this version runs on as it was. The plan is
// written to .update\journal.json before the first move and marked done after the last, so that a start that finds it
// unfinished (the PC went off midway) finishes it, and a start that finds it done deletes what was moved aside (`tidy`).
// Then the new Keyhole.exe, at the same path as the old one, starts once this app's window is gone, and this app quits,
// the engine stopped first (host/start.mjs, `restart`). Shortcuts to Keyhole.exe keep working.
import { execFile } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { VERSION } from "../version.mjs";
import { later, numbers } from "./updates.mjs";

const TAR = path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe");
const refuse = (status, words) => Object.assign(new Error(words), { status });
const run = (exe, args) => new Promise(resolve => execFile(exe, args, { windowsHide: true, maxBuffer: 64 << 20 }, (e, out, err) => resolve({ ok: !e, out: String(out), err: String(err || e?.message || "") })));

/** A release's list of its own files, one a line with /, written by app/release/pack.mjs: what a later update replaces,
 *  and what it moves away where the later release has it no more. The releases before 0.1.7 have none: an update from
 *  one of them replaces and adds, and removes nothing. */
export const LIST = "files.txt";
const DIR = ".update";

/** Whether `home` is a release's folder, which can update itself: Keyhole.exe and runtime\node.exe in it, and no .git. */
export const releaseHome = home => fs.existsSync(path.join(home, "Keyhole.exe")) && fs.existsSync(path.join(home, "runtime", "node.exe")) && !fs.existsSync(path.join(home, ".git"));
/** Whether a folder holds Keyhole whole: its window's program and its host. */
const whole = dir => fs.existsSync(path.join(dir, "Keyhole.exe")) && fs.existsSync(path.join(dir, "app", "main.mjs"));

/** Every file under `dir`, as paths with / from it. */
const walk = (dir, at = "") => fs.readdirSync(path.join(dir, at), { withFileTypes: true }).flatMap(e => {
    const rel = at ? `${at}/${e.name}` : e.name;
    return e.isDirectory() ? walk(dir, rel) : [rel];
});
/** The paths of the release's list in `dir` (LIST) that stay inside it; none where it has no list. */
function listed(dir) {
    let text;
    try { text = fs.readFileSync(path.join(dir, LIST), "utf8"); } catch { return []; }
    return text.split(/\r?\n/).map(l => l.trim()).filter(l => l && !path.isAbsolute(l) && !l.includes(":") && !l.split(/[\\/]/).includes(".."));
}
/** The update's places in `home` for `version`: its folder, where the zip is unpacked, where that version waits, where
 *  the old files go, and the plan of the moves. */
function places(home, version) {
    const dir = path.join(home, DIR);
    return { dir, part: path.join(dir, "part"), staged: path.join(dir, `Keyhole-${version}`), old: path.join(dir, "old"), journal: path.join(dir, "journal.json") };
}
const keep = (file, value) => { fs.writeFileSync(file + ".part", JSON.stringify(value)); fs.renameSync(file + ".part", file); };

/** The moves that put the release waiting in `staged` in place in `home`: its files, then those of the old release's
 *  list that it has not (`gone`). */
function plan(home, staged) {
    const files = walk(staged), have = new Set(files.map(f => f.toLowerCase()));
    return { files, gone: listed(home).filter(f => !have.has(f.toLowerCase())) };
}

/** The release waiting in `staged` put in place in `home`, by `plan`'s moves, each old file first moved into `old`. A
 *  file whose new copy is in place already (no longer in `staged`) is passed over, so that a swap cut short goes on from
 *  where it stopped. Answers the moves made, in order; a failure carries them (`made`) for `undo`. */
export function swap(home, staged, old, { files, gone }, rename = fs.renameSync) {
    const made = [];
    const move = (from, to) => { fs.mkdirSync(path.dirname(to), { recursive: true }); rename(from, to); };
    try {
        for (const f of files) {
            const from = path.join(staged, f), to = path.join(home, f), aside = path.join(old, f);
            if (!fs.existsSync(from)) continue;
            if (fs.existsSync(to)) {
                if (fs.existsSync(aside)) throw new Error(`${f} has an old copy moved aside already`);
                move(to, aside);
                made.push(["aside", f]);
            }
            move(from, to);
            made.push(["placed", f]);
        }
        for (const f of gone) {
            const at = path.join(home, f), aside = path.join(old, f);
            if (!fs.existsSync(at) || fs.existsSync(aside)) continue;
            move(at, aside);
            made.push(["aside", f]);
        }
        return made;
    } catch (e) {
        throw Object.assign(e, { made });
    }
}

/** The moves `made` undone, the last first: each new file back into `staged`, each old one back to its place. Answers
 *  the files that could not be moved back. */
export function undo(home, staged, old, made, rename = fs.renameSync) {
    const stuck = [];
    for (const [what, f] of [...made].reverse()) {
        const [from, to] = what === "placed" ? [path.join(home, f), path.join(staged, f)] : [path.join(old, f), path.join(home, f)];
        try {
            fs.mkdirSync(path.dirname(to), { recursive: true });
            rename(from, to);
        } catch {
            stuck.push(f);
        }
    }
    return stuck;
}

/** At a start of the app in a release's folder: an update cut short (its journal not marked done) is finished; then
 *  what is in .update goes, but a later version waiting whole, which the next Update takes at once. What is still in
 *  use (the old version's programs may still be ending) is left for the next try. */
export function tidy(home, { version = VERSION, say = () => {}, rename = fs.renameSync } = {}) {
    const dir = path.join(home, DIR);
    if (!fs.existsSync(dir)) return;
    let saved = null;
    try { saved = JSON.parse(fs.readFileSync(path.join(dir, "journal.json"), "utf8")); } catch {}
    if (saved?.state === "swapping" && numbers(saved.version) && Array.isArray(saved.files) && Array.isArray(saved.gone)) {
        const at = places(home, saved.version);
        try {
            swap(home, at.staged, at.old, saved, rename);
            keep(at.journal, { ...saved, state: "done" });
            say(`update: ${saved.version} put in place at this start, where the last start of it stopped midway`);
        } catch (e) {
            say(`update: ${saved.version} could not be put in place yet (${e.message}); the next start tries again`);
            return;
        }
    }
    for (const name of fs.readdirSync(dir)) {
        const v = /^Keyhole-(.+)$/.exec(name)?.[1];
        if (v && later(v, version) && whole(path.join(dir, name))) continue;
        try {
            fs.rmSync(path.join(dir, name), { recursive: true, force: true });
        } catch {
            say(`update: ${DIR}\\${name} is still in use; a later start deletes it`);
        }
    }
    try { fs.rmdirSync(dir); } catch {} // where nothing is left in it
}

/** The update of the release in `home`: `fetch` downloads, `scratch` takes the zip while it is checked, `tell` tells the
 *  page, `say` writes a line of the host's log, and `restart(exe)` starts the new version and quits this one. `rename`
 *  moves a file (the checks give one that fails). */
export function installer({ home, fetch, scratch = os.tmpdir(), tar = TAR, tell = () => {}, say = () => {}, restart, rename = fs.renameSync }) {
    let now = { phase: "idle" }; // idle, downloading, checking, unpacking, ready, failed
    const set = fields => { now = fields; tell(); };
    /** Whether the release `r` can be installed here: a release's folder, and a zip with its SHA-256. */
    const can = r => !!(r?.zip?.sha && fetch && releaseHome(home));
    return {
        can,
        /** Where it stands: its phase; while it downloads, the bytes got of all; why it failed. */
        view: () => ({ ...now }),
        /** Downloads, checks and unpacks the release `r` into .update, where it waits for the restart. Answers at once;
         *  the page follows the progress. */
        install(r) {
            if (!can(r)) throw refuse(409, releaseHome(home) ? "this release has no zip with a checksum to install from: download it from its page" : "only a release's folder updates itself; a git checkout is updated by git");
            if (["downloading", "checking", "unpacking"].includes(now.phase)) throw refuse(409, "the update is under way already");
            const at = places(home, r.version);
            // The old files of the last update, while the old version's programs still ran: deleted first.
            if (fs.existsSync(at.old)) {
                try {
                    fs.rmSync(at.old, { recursive: true, force: true });
                } catch {
                    throw refuse(409, "the last update's old files are still in use: start Keyhole again, then update");
                }
            }
            if (whole(at.staged)) return set({ phase: "ready", version: r.version }); // unpacked whole before
            go(r, at).catch(e => {
                say(`update: failed (${e.message})`);
                set({ phase: "failed", version: r.version, why: e.message });
            });
        },
        /** The new version put in place in this folder, then started, and this app quits; where that cannot be done
         *  whole, every move is undone and this version runs on. */
        restart() {
            if (now.phase !== "ready") throw refuse(409, "no update is ready to restart into");
            const version = now.version, at = places(home, version), moves = plan(home, at.staged);
            keep(at.journal, { v: 1, version, state: "swapping", ...moves });
            try {
                swap(home, at.staged, at.old, moves, rename);
            } catch (e) {
                const stuck = undo(home, at.staged, at.old, e.made ?? []);
                if (stuck.length) {
                    say(`update: ${version} could not be put in place (${e.message}), and ${stuck.length} files could not be moved back: the next start finishes the update`);
                    return set({ phase: "failed", version, why: `its files could not all be put in place (${e.message}); start Keyhole again to finish it` });
                }
                fs.rmSync(at.journal, { force: true }); // nothing changed: nothing for a start to finish
                say(`update: ${version} could not be put in place (${e.message}); every move undone`);
                return set({ phase: "failed", version, why: `its files could not be put in place (${e.message}); nothing was changed` });
            }
            keep(at.journal, { v: 1, version, state: "done", ...moves });
            say(`update: ${version} put in place, ${moves.files.length} files${moves.gone.length ? `, ${moves.gone.length} of the old version's moved away` : ""}; restarting`);
            restart(path.join(home, "Keyhole.exe"));
        },
    };

    async function go(r, at) {
        const zip = path.join(scratch, `keyhole-update-${r.version}.zip`), top = r.zip.name.replace(/-windows-x64\.zip$/, "");
        fs.mkdirSync(scratch, { recursive: true });
        try {
            const free = fs.statfsSync?.(home);
            if (free && free.bavail * free.bsize < 3 * r.zip.size) throw new Error(`the drive this folder is on has less room than the update needs (${Math.ceil((3 * r.zip.size) / 1e6)} MB)`);
            // The download, its SHA-256 reckoned as it comes.
            set({ phase: "downloading", version: r.version, got: 0, of: r.zip.size });
            const res = await fetch(r.zip.url, { headers: { "user-agent": "Keyhole" }, redirect: "follow" });
            if (!res.ok || !res.body) throw new Error(`the download was answered ${res.status}`);
            const hash = crypto.createHash("sha256"), out = fs.openSync(zip, "w");
            let got = 0, told = 0;
            try {
                for await (const chunk of res.body) {
                    hash.update(chunk);
                    fs.writeSync(out, chunk);
                    got += chunk.length;
                    if (Date.now() - told > 250) { told = Date.now(); set({ phase: "downloading", version: r.version, got, of: r.zip.size }); }
                }
            } finally {
                fs.closeSync(out);
            }
            set({ phase: "checking", version: r.version, got, of: r.zip.size });
            const sha = hash.digest("hex");
            if (got !== r.zip.size || sha !== r.zip.sha) throw new Error(`the download is not the release's zip (its SHA-256 ${sha.slice(0, 12)}…, ${got} bytes; the release's ${r.zip.sha.slice(0, 12)}…, ${r.zip.size}): nothing was unpacked`);
            // Every name in the zip under its one top folder, and none that climbs out of it.
            const listing = await run(tar, ["-t", "-f", zip]);
            const names = listing.out.split(/\r?\n/).filter(Boolean);
            if (!listing.ok || !names.length || names.some(n => !(n === top + "/" || n.startsWith(top + "/")) || n.split(/[\\/]/).includes("..") || n.includes(":"))) throw new Error(`the zip does not hold one folder ${top} alone`);
            set({ phase: "unpacking", version: r.version });
            fs.rmSync(at.part, { recursive: true, force: true }); // what an earlier try left
            fs.mkdirSync(at.part, { recursive: true });
            const unpacked = await run(tar, ["-x", "-f", zip, "-C", at.part]);
            if (!unpacked.ok) throw new Error(`tar could not unpack the zip: ${unpacked.err.trim().split("\n")[0]}`);
            if (!whole(path.join(at.part, top))) throw new Error("the zip does not hold Keyhole: no Keyhole.exe or app\\main.mjs in it");
            fs.rmSync(at.staged, { recursive: true, force: true }); // a copy of that version that was not whole
            fs.renameSync(path.join(at.part, top), at.staged);
            set({ phase: "ready", version: r.version });
        } finally {
            fs.rmSync(zip, { force: true });
            fs.rmSync(at.part, { recursive: true, force: true });
        }
    }
}
