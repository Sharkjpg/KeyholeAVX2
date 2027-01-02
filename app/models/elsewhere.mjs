// The model files that other programs on this PC have downloaded already, for the downloads to link to instead of fetching
// them again (download.mjs): in Hugging Face's cache, where its own tools and Lemonade keep them, in the folders
// Lemonade and LM Studio are set to, and in a folder the person names. A file is taken for one of the catalog's by its
// SHA-256, which Hugging Face's cache names it by, or by its size to the byte (and by its name too, where two files of the
// catalog have one size). That only finds it: the downloads read its SHA-256 before they use it. Another program's files
// are read and linked to, never written, moved or deleted. In a folder the person names, the model files that are none of the catalog's are told too: one of a model
// that Keyhole runs can be added as a file of one's own (own.mjs).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fold } from "../common.mjs";
import { ITEMS } from "./catalog.mjs";

const HUB = "the Hugging Face cache", LEMONADE = "Lemonade's folder", STUDIO = "LM Studio's folder";
/** Where Lemonade's service has its home on Linux: a folder that systemd opens to the user and the group `lemonade` alone. */
const SERVICE = "/var/lib/lemonade";
const read = file => { try { return JSON.parse(fs.readFileSync(file, "utf8")) ?? {}; } catch { return {}; } };

/** The folders other programs keep their models in on this PC, whether they are there or not, each once: { by, dir }, `by`
 *  naming it for a person. First the one that KEYHOLE_ELSEWHERE names; with KEYHOLE_ELSEWHERE=0 none at all. Hugging Face's
 *  own order for its cache (HF_HUB_CACHE, HF_HOME, the user's); Lemonade's by its config.json (`models_dir`, "auto" for
 *  Hugging Face's cache, and `extra_models_dir`), LM Studio's by its settings.json. */
export function places({ env = process.env, home = os.homedir(), service = process.platform === "linux" ? SERVICE : "" } = {}) {
    const asked = env.KEYHOLE_ELSEWHERE;
    if (asked === "0") return [];
    const hub = cache => path.join(cache, "huggingface", "hub");
    const lemonade = [path.join(home, ".config", "lemonade"), service].filter(Boolean).map(dir => read(path.join(dir, "config.json")));
    let studio = "";
    try { studio = fs.readFileSync(path.join(home, ".lmstudio-home-pointer"), "utf8").trim(); } catch {}
    studio ||= path.join(home, ".lmstudio");
    const all = [[asked, asked], [HUB, env.HF_HUB_CACHE], [HUB, env.HF_HOME && path.join(env.HF_HOME, "hub")], [HUB, env.XDG_CACHE_HOME && hub(env.XDG_CACHE_HOME)], [HUB, hub(path.join(home, ".cache"))],
        ...lemonade.flatMap(set => [set.models_dir, set.extra_models_dir]).map(dir => [LEMONADE, dir]), [LEMONADE, service && hub(path.join(service, ".cache"))],
        [STUDIO, read(path.join(studio, "settings.json")).downloadsFolder], [STUDIO, path.join(studio, "models")], [STUDIO, path.join(home, ".cache", "lm-studio", "models")]];
    const once = new Map();
    for (const [by, dir] of all) if (typeof dir === "string" && path.isAbsolute(dir) && !once.has(fold(path.resolve(dir)))) once.set(fold(path.resolve(dir)), { by, dir: path.resolve(dir) });
    return [...once.values()];
}

const DEEP = 6; // how many folders deep a place is looked into: a file in Hugging Face's cache lies in the fifth
const MOST = 50000; // the names looked at in a place: far more than a folder of models has, a second or two of a drive's time
const PASS = /^(\.|(datasets|spaces)--|node_modules$)/i; // folders with no model in them, left out
const SUM = /^[0-9a-f]{64}$/;
const LEAST = 1e9, PART = /-(\d{5})-of-\d{5}\.gguf$/i, ASIDE = /^(mmproj|mtp|dflash|imatrix)|[-_.](mmproj|imatrix)[-_.]/i; // a model's file: of a GB and more, the first of its parts, and not a part beside one

/** What other programs have of the catalog's files. `folder()`: Keyhole's own models' folder, left out of the search. */
export function elsewhere({ catalog = ITEMS, folder = () => "", list = places } = {}) {
    // Each file that a download brings, by its SHA-256: its size, and the names it is published under.
    const wanted = new Map(), sized = new Map();
    for (const item of catalog.filter(i => !i.made && !i.checking)) for (const s of item.shards.filter(s => s.sha256)) {
        const w = wanted.get(s.sha256) ?? { sha256: s.sha256, size: s.size, names: new Set() };
        for (const name of [s.name, path.posix.basename(s.at ?? s.name)]) w.names.add(name.toLowerCase());
        wanted.set(s.sha256, w);
        sized.set(s.size, new Set([...(sized.get(s.size) ?? []), w]));
    }
    let found = new Map(), closed = [], cut = new Set(), rest = new Map(), under = null; // rest: by its place, the other model files there; found: by SHA-256, [{ file, by, dir }]; closed: the places this user may not open; cut: those of more names than are looked at
    const named = []; // the folders the person named, while the app runs
    const wrong = new Map(); // a file whose SHA-256 was not the one it was found for: its size and time of writing then
    const stat = file => { try { return fs.statSync(file, { bigint: true, throwIfNoEntry: false }); } catch { return undefined; } };
    const stamp = s => `${s.size} ${s.mtimeMs}`, ident = s => `${s.dev}:${s.ino}`;

    /** Looks through one place: each file there that is one of the catalog's, by its SHA-256. A link to a file is the file;
     *  one to a folder is not followed. `left.names`: how many names more are looked at. */
    async function through({ by, dir }, got, own, left, at = dir, depth = DEEP) {
        for await (const e of await fs.promises.opendir(at)) {
            if (left.names <= 0) return void (left.cut = true);
            left.names--;
            const file = path.join(at, e.name);
            if (e.isDirectory()) {
                if (depth > 1 && !PASS.test(e.name) && fold(file) !== own) await through({ by, dir }, got, own, left, file, depth - 1).catch(() => {}); // a folder in it that is closed: passed over
                continue;
            }
            const sum = SUM.test(e.name) && wanted.get(e.name);
            if (!sum && !/\.gguf$/i.test(e.name)) continue;
            const size = await fs.promises.stat(file).then(s => (s.isFile() ? s.size : -1), () => -1);
            const ones = sum ? [sum].filter(w => w.size === size) : [...(sized.get(size) ?? [])];
            if (!ones.length && size >= LEAST && (PART.exec(e.name)?.[1] ?? "00001") === "00001" && !ASIDE.test(e.name)) left.rest.push(file);
            for (const w of ones.length > 1 ? ones.filter(w => w.names.has(e.name.toLowerCase())) : ones) got.set(w.sha256, [...(got.get(w.sha256) ?? []), { file, by, dir }]);
        }
    }
    /** Looks through every place anew, those a person named first; one look at a time. */
    const look = () => (under ??= (async () => {
        const got = new Map(), shut = [], long = new Set(), others = new Map(), own = fold(path.resolve(folder() || "."));
        for (const place of [...named, ...list()]) {
            if (fold(place.dir) === own) continue;
            const left = { names: MOST, cut: false, rest: [] };
            try { await through(place, got, own, left); } catch (e) { if (["EACCES", "EPERM"].includes(e.code)) shut.push(place); } // not there: nothing is
            if (left.cut) long.add(fold(place.dir));
            others.set(fold(place.dir), left.rest);
        }
        [found, closed, cut, rest] = [got, shut, long, others];
    })().finally(() => (under = null)));

    return {
        look,
        /** Looks through a folder the person names too, from now on: { ids, cut, others }, the catalog's items it has a file of,
         *  whether it has more names than are looked at (MOST), and the model files there that are none of the catalog's. */
        async name(dir) {
            await under;
            if (!named.some(p => fold(p.dir) === fold(dir))) named.unshift({ by: dir, dir });
            await look();
            const has = s => (found.get(s.sha256) ?? []).some(f => fold(f.dir) === fold(dir));
            return { ids: catalog.filter(i => !i.made && i.shards.some(has)).map(i => i.id), cut: cut.has(fold(dir)), others: rest.get(fold(dir)) ?? [] };
        },
        /** Whether the place `dir` has more names than are looked at (MOST), so that a file may be there and not be found. */
        cut: dir => cut.has(fold(dir)),
        /** Another program's file with a shard's bytes, there now at its size: { file, by }; null where there is none. */
        of: shard => (found.get(shard.sha256) ?? []).find(f => { const s = stat(f.file); return !!s && Number(s.size) === shard.size && wrong.get(f.file) !== stamp(s); }) ?? null,
        /** Whose file a shard here at `file` is as well, by a link to it (`by`): "" where it is Keyhole's alone. */
        whose(shard, file) {
            const mine = stat(file), theirs = mine && (found.get(shard.sha256) ?? []).find(f => { const s = stat(f.file); return !!s && ident(s) === ident(mine); });
            if (theirs) return theirs.by;
            try { return mine && fs.lstatSync(file).isSymbolicLink() ? path.dirname(fs.realpathSync(file)) : ""; } catch { return ""; }
        },
        /** A file that was found for a shard and has other bytes: not offered again until it is written anew. */
        not(file) { const s = stat(file); if (s) wrong.set(file, stamp(s)); },
        /** The places that are there and that this user may not open, with what opens one where that is known. */
        closed: () => closed.map(({ by, dir }) => ({ by, dir, todo: dir.startsWith(`${SERVICE}/`) ? "sudo usermod -aG lemonade $USER" : "" })),
    };
}
