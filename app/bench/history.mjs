// "Measure this PC"'s results kept on this PC (app/bench.mjs): each measurement's date, the app's version, the file, the
// GPU and its driver, the numbers and the verdict, in a file of the app's data folder (benchmarks.json, beside the
// settings), so that the Benchmark tab shows what the last one gave and what changed since: a driver or an update of the app that
// moved the speed shows at once. The newest of each file has its report and where its experts lay too, as the tab shows them. No path
// and no name of the person's. The newest 200 are kept.
import fs from "node:fs";
import path from "node:path";

export const MOST = 200;

/** Whether a result is one that a measurement now would be held to give, with Faster reading asked for (`asks`) or not: with it one that the engine read so
 *  (`fast`), or that was measured exactly since this card cannot (`asked`); without it every exact one. */
export const shows = (entry, asks) => (asks ? !!(entry.fast || entry.asked) : !entry.fast);
/** The edition of a file's `test` (tests.mjs) that a result with Faster reading (`fast`) or without it is of; undefined for the first. */
export const editionOf = (test, fast) => (fast ? test?.fastEdition : test?.edition);
/** The newest of `entries` for the start `word` by its `test` as it is now for which `is` holds; null where there is none. */
export const newest = (entries, word, test, is = () => true) => entries.filter(e => e.word === word && e.edition === editionOf(test, e.fast) && is(e)).at(-1) ?? null;

/** The results kept in `file` (null: none kept, nothing written): `all()` oldest first, `last(word, test, fast)` the newest of that
 *  start's by its `test` as it is now, with Faster reading or without (`fast`; undefined: either), `add(entry)` one more. A file that cannot be read or is damaged is taken as empty, and written anew. */
export function history(file) {
    const all = () => {
        if (!file) return [];
        try {
            const kept = JSON.parse(fs.readFileSync(file, "utf8"));
            return Array.isArray(kept) ? kept.filter(e => e && typeof e === "object" && typeof e.word === "string" && e.got) : [];
        } catch { return []; }
    };
    return {
        all,
        last: (word, test, fast) => newest(all(), word, test, e => fast === undefined || !!e.fast === fast),
        add(entry) {
            if (!file) return;
            const older = ({ report, experts, ...e }) => e, entries = [...all(), entry].slice(-MOST), shown = [true, false].map(asks => entries.findLast(e => e.word === entry.word && shows(e, asks)));
            const next = entries.map(e => (e.word !== entry.word || shown.includes(e) ? e : older(e)));
            fs.mkdirSync(path.dirname(file), { recursive: true });
            fs.writeFileSync(file + ".part", JSON.stringify(next, null, 1));
            fs.renameSync(file + ".part", file);
        },
    };
}

/** What changed from `before` (a kept result) to `now` (this one): the writing's change as a share (null where either has
 *  none), and the driver's and the app's versions where they differ ({ from, to }). */
export function since(now, before) {
    if (!before) return null;
    const a = before.got?.writing, b = now.got?.writing;
    const differ = key => (before[key] && now[key] && before[key] !== now[key] ? { from: before[key], to: now[key] } : null);
    return { writing: a > 0 && b > 0 ? b / a - 1 : null, driver: differ("driver"), version: differ("version") };
}
