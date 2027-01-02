// The model files of one's own (app/settings.mjs, `own`) as files of the catalog: another maker's file of a model that Keyhole runs, a fine-tune, an uncensored
// copy. What the catalog says of its own files, the engine says of one of these from its header (`keyhole-engine inspect`, app/engine/inspect.mjs): its
// family, its packings, what it takes of this PC, and the draft model, the vision file and the n-gram table that a start of it would use. So the host, the
// screens, keyhole-cli and the terminal app take one as they take any file of the list (`entry`): its word is "own:" and its id, and its settings,
// contexts and efforts are those of the catalog's start that its family goes by (modes.mjs, FAMILIES).
//
// What the engine said is kept beside the settings (own-files.json), by the files and the release that it is of, so that nothing is asked twice; it is asked
// again where a file has changed, where the release is another, and after a download, which may have brought what the file lacked.
import fs from "node:fs";
import path from "node:path";
import { FAMILIES, longestOf } from "../engine/modes.mjs";
import { ownFiles, ownWord } from "../settings.mjs";
import { MODELS } from "./catalog.mjs";

/** The catalog's model of a family, whose drafting head and vision file serve its other files too. */
const modelOf = family => MODELS.find(m => m.id === FAMILIES[family]?.model) ?? null;
/** The packings of a file's experts, or of its matrices where it has none, in words: the one of the most bytes first, as the engine gives them (`packed`). */
function packings(family, said) {
    const some = said?.packed ?? [], words = some.length > 4 ? `${some.slice(0, 3).join(", ")} and ${some.length - 3} others` : some.length > 1 ? `${some.slice(0, -1).join(", ")} and ${some.at(-1)}` : some[0] ?? "";
    return words && family?.warm ? `experts ${words}` : words;
}

/** Bytes of VRAM that Muse Glimmer takes beside its blocks and its output matrix, for what its passes write and what makes its pictures: the listed files' `whole`
 *  (catalog.mjs, as Windows counted it on the RX 7900 GRE) less these two, 0.854 and 0.852 GB. */
const MUSE_BESIDE = 0.853e9;
/** Bytes of VRAM that Qwen4-35B-A3B's experts and its other weights had together in the records' loads on a 16 GB card at a context of 32,768 (catalog.mjs, `vram`):
 *  12.5 to 12.6 GB of six files in K-quants, 12.1 and 11.5 of those whose other weights are all in Q8_0. */
const Q35_HOLDS = 12.3e9;
/** The same of NemoChonk-Nano with its drafting head, at any context: 13.5 to 13.7 GB of three of the catalog's files. */
const NEMO_HOLDS = 13.6e9;
/** What a start takes of this PC, as the catalog's `fit` of its own files, by the engine's word; null where it said nothing that is reckoned with. */
function fitOf(family, said) {
    const { kind } = FAMILIES[family] ?? {}, like = modelOf(family)?.files[0].fit, v = said?.vram;
    if (kind === "muse" && v?.blocks) return { whole: Math.round(v.blocks.reduce((sum, b) => sum + b, 0) + v.output + MUSE_BESIDE), draft: like.draft, position: like.position, blocks: v.blocks.map(b => Math.round(b / 1e6)) };
    if (["q35-4bit", "nemo"].includes(kind) && v?.experts) {
        const nemo = kind === "nemo", layers = v.sizes.reduce((n, [, , l]) => n + l, 0), mean = Math.round(v.sizes.reduce((sum, [stored, , l]) => sum + stored * l, 0) / layers), room = Math.floor(((nemo ? NEMO_HOLDS : Q35_HOLDS) - v.beside) / mean);
        return { experts: v.experts, slot: Math.max(...v.sizes.map(([, r]) => r)), mean, vram: Math.min(room, v.experts), ...(room > v.experts && { room }), ...(nemo && { fixed: v.beside, head: like.head }), ...((nemo ? v.sizes.length > 1 : v.rooms) && { sizes: v.sizes.map(([, r, l]) => [r, l]) }) };
    }
    return null;
}

/** A file of one's own, `p` of the settings' `own`, as a file of the catalog; `said`, what the engine said of it (null: not asked yet). `own`: its id in the
 *  settings; `path`: where it is; `of`: the catalog's model that it is a file of, "" before its family is known. */
export function entry(p, said = null) {
    const family = FAMILIES[p.family], model = modelOf(p.family), size = said?.gb ? Math.round(said.gb * 1e9) : 0;
    return { id: ownWord(p), name: p.name, own: p.id, path: p.model, folder: path.dirname(p.model), of: model?.id ?? "", family: model?.name ?? "", familyShort: model?.short ?? model?.name ?? "", kind: family?.kind ?? "",
        quant: packings(family, said), size, shards: [], longest: longestOf(p.family), modes: [{ word: ownWord(p), name: "Exact" }], fit: fitOf(p.family, said) };
}
/** What of a model's extras a start of `p` would not find, by the catalog's ids: those of a kind that the engine found none of, where the file does not go
 *  without by the person's choice. Downloaded, the engine finds them in the models' folder. */
export function lacking(p, said) {
    const has = { head: p.mtp !== "default" || said?.mtp?.file, vision: p.vision !== "" || said?.vision?.file };
    return said?.ok ? (modelOf(p.family)?.extras ?? []).filter(x => !x.made && has[x.kind] == null).map(x => x.id) : [];
}

/** Keeps what the engine says of each file of one's own. `list()`: the settings' `own`; `ask(files)`: the engine's check of one (inspect.mjs); `kept`: the file it is
 *  kept in; `release`: the app's version; `learned(id, family)`: a file's family, as the check found it; `tell()`: the page is told. */
export function keeper({ list, ask, kept, release, learned = () => {}, tell = () => {} }) {
    let all = {}, looking = null, after = false, more = false, now = ""; // after: another look was asked for during this one, and more: one with `again`
    try { all = JSON.parse(fs.readFileSync(kept, "utf8")); } catch {}
    // The host's view is made many times a minute, and a file may lie on a network drive that does not answer: a look at one stands for a second, and one that
    // took long for a hundred times as long.
    const seen = new Map();
    function stamp(file) {
        if (!file || file === "off") return null;
        const had = seen.get(file), at = performance.now();
        if (had && at < had.until) return had.is;
        let is = null;
        try { const s = fs.statSync(file, { throwIfNoEntry: false }); is = s ? [s.size, Math.round(s.mtimeMs)] : null; } catch {}
        const now = performance.now();
        seen.set(file, { is, until: now + Math.max(1000, 100 * (now - at)) });
        return is;
    }
    const sign = p => { const f = ownFiles(p, false); return JSON.stringify([release, f, [f.model, f.ple, f.mtpFile, f.vision].map(stamp)]); };
    const said = p => (all[p.id]?.of === sign(p) ? all[p.id].said : null);
    /** Keeps an answer about the file of profile `id` as it was then. */
    function put(id, of, answer) {
        const ids = new Set(list().map(p => p.id));
        all = Object.fromEntries(Object.entries({ ...all, [id]: { of, said: answer } }).filter(([key]) => ids.has(key)));
        try { fs.mkdirSync(path.dirname(kept), { recursive: true }); fs.writeFileSync(`${kept}.part`, JSON.stringify(all)); fs.renameSync(`${kept}.part`, kept); } catch {}
    }
    /** Asks the engine about `p` now, whatever it said before. */
    async function check(p) {
        const of = sign(p);
        now = p.id;
        tell();
        try {
            // The engine names the file in whatever it says of it. Without that it has said nothing (it took too long, or its
            // program was not there): kept as the file's answer, no start could be made of it, and nobody would ask again.
            const answer = await ask(ownFiles(p, false));
            if (answer.name) put(p.id, of, answer);
            if (FAMILIES[answer.family] && answer.family !== p.family) learned(p.id, answer.family);
            return answer;
        } finally {
            now = "";
            tell();
        }
    }
    /** Asks about those not asked yet, one after another; with `again`, about each that lacks something a download may have brought. A look asked for during one comes after it:
     *  a file may have been changed behind its turn. */
    function look(again = false) {
        if (looking) { [after, more] = [true, more || again]; return looking; }
        looking = (async () => {
            do {
                const anew = again || more;
                after = more = false;
                for (const p of list()) if (stamp(p.model) && (!said(p) || (anew && lacking(p, said(p)).length))) await check(p).catch(() => {});
                again = false;
            } while (after);
        })().finally(() => { looking = null; });
        return looking;
    }
    return { said, check, look, exists: file => stamp(file) != null, keep: (p, answer) => put(p.id, sign(p), answer), checking: () => now, entry: p => entry(p, said(p)) };
}
