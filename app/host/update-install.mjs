// Keyhole's update in one click, in a release only: the folder the app runs from holds Keyhole.exe and runtime\node.exe
// and no .git (a git checkout is updated by git, never here). The release's zip (host/updates.mjs found it) is downloaded
// with its progress told, checked against the SHA-256 GitHub gives for it, and unpacked by Windows' own tar.exe (Git
// Bash's tar reads no zip) into a folder of its own beside this one, the zip's top folder (Keyhole-X.Y.Z), never over the
// folder that runs: first into Keyhole-X.Y.Z.part, which becomes Keyhole-X.Y.Z once it is whole. The setting "Model
// files" is set to this install's own models folder where it names none, so that the new version finds the same files;
// settings and conversations are in %LOCALAPPDATA%\Keyhole and shared already. Then, at the person's word, the new
// Keyhole.exe is started and this app quits as its window's close makes it quit, the engine stopped first (host/start.mjs,
// `restart`). The old folder stays as it is.
import { execFile } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const TAR = path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe");
const refuse = (status, words) => Object.assign(new Error(words), { status });
const run = (exe, args) => new Promise(resolve => execFile(exe, args, { windowsHide: true, maxBuffer: 64 << 20 }, (e, out, err) => resolve({ ok: !e, out: String(out), err: String(err || e?.message || "") })));

/** Whether `home` is a release's folder, which can update itself: Keyhole.exe and runtime\node.exe in it, and no .git. */
export const releaseHome = home => fs.existsSync(path.join(home, "Keyhole.exe")) && fs.existsSync(path.join(home, "runtime", "node.exe")) && !fs.existsSync(path.join(home, ".git"));
/** Whether a folder holds Keyhole whole: its window's program and its host. */
const whole = dir => fs.existsSync(path.join(dir, "Keyhole.exe")) && fs.existsSync(path.join(dir, "app", "main.mjs"));

/** The update of the release in `home`: `fetch` downloads, `settings` is the app's store, `scratch` takes the zip while it
 *  is checked and unpacked, `tell` tells the page, `say` writes a line of the host's log, and `restart(exe)` starts the
 *  new version and quits this one. */
export function installer({ home, fetch, settings, scratch = os.tmpdir(), tar = TAR, tell = () => {}, say = () => {}, restart }) {
    let now = { phase: "idle" }; // idle, downloading, checking, unpacking, ready, failed
    const set = fields => { now = fields; tell(); };
    /** Whether the release `r` can be installed here: a release's folder, and a zip with its SHA-256. */
    const can = r => !!(r?.zip?.sha && fetch && releaseHome(home));
    return {
        can,
        /** Where it stands: its phase; while it downloads, the bytes got of all; when ready, the new folder; why it failed. */
        view: () => ({ ...now }),
        /** Downloads, checks and unpacks the release `r` beside this folder. Answers at once; the page follows the progress. */
        install(r) {
            if (!can(r)) throw refuse(409, releaseHome(home) ? "this release has no zip with a checksum to install from: download it from its page" : "only a release's folder updates itself; a git checkout is updated by git");
            if (["downloading", "checking", "unpacking"].includes(now.phase)) throw refuse(409, "the update is under way already");
            const parent = path.dirname(home), top = r.zip.name.replace(/-windows-x64\.zip$/, ""), folder = path.join(parent, top);
            if (path.resolve(folder).toLowerCase() === path.resolve(home).toLowerCase()) throw refuse(409, `this folder is named ${top} already: rename it, then update again`);
            if (fs.existsSync(folder)) {
                // An earlier update unpacked it whole: it is ready. Anything else of that name is not ours to replace.
                if (whole(folder)) { settle(); return set({ phase: "ready", version: r.version, folder }); }
                throw refuse(409, `a folder ${top} is beside this one already: move it away, then update again`);
            }
            go(r, parent, top, folder).catch(e => {
                say(`update: failed (${e.message})`);
                set({ phase: "failed", version: r.version, why: e.message });
            });
        },
        /** The new version started, and this app quits. */
        restart() {
            if (now.phase !== "ready") throw refuse(409, "no update is ready to restart into");
            say(`update: restarting into ${now.version}`);
            restart(path.join(now.folder, "Keyhole.exe"));
        },
    };

    /** The models' folder kept: a setting that names none means this install's own `models`, which the new one would not see. */
    function settle() {
        const own = path.join(home, "models");
        if (!settings.get().models && fs.existsSync(own)) settings.set({ models: own });
        say(`update: ready in a folder of its own beside this one; the models' folder ${settings.get().models ? "is named in the settings" : "is the new folder's own"}`);
    }

    async function go(r, parent, top, folder) {
        const zip = path.join(scratch, `keyhole-update-${r.version}.zip`), part = folder + ".part";
        fs.mkdirSync(scratch, { recursive: true });
        try {
            const free = fs.statfsSync?.(parent);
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
            const listed = await run(tar, ["-t", "-f", zip]);
            const names = listed.out.split(/\r?\n/).filter(Boolean);
            if (!listed.ok || !names.length || names.some(n => !(n === top + "/" || n.startsWith(top + "/")) || n.split(/[\\/]/).includes("..") || n.includes(":"))) throw new Error(`the zip does not hold one folder ${top} alone`);
            set({ phase: "unpacking", version: r.version });
            fs.rmSync(part, { recursive: true, force: true }); // what an earlier try left
            fs.mkdirSync(part);
            const unpacked = await run(tar, ["-x", "-f", zip, "-C", part]);
            if (!unpacked.ok) throw new Error(`tar could not unpack the zip: ${unpacked.err.trim().split("\n")[0]}`);
            if (!whole(path.join(part, top))) throw new Error("the zip does not hold Keyhole: no Keyhole.exe or app\\main.mjs in it");
            fs.renameSync(path.join(part, top), folder);
            settle();
            set({ phase: "ready", version: r.version, folder });
        } finally {
            fs.rmSync(zip, { force: true });
            fs.rmSync(part, { recursive: true, force: true });
        }
    }
}
