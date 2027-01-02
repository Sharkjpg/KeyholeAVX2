// The files of a model with picks of its own, picked for this PC. First those of NemoChonk-Nano and of its uncensored copies, out of the reckoned figures of each (app/fit.mjs, `fits`): the one to begin with, the
// fastest, the nearest the full model and the smallest, of those whose experts VRAM and RAM hold or nearly hold; where they hold none
// so, those that load and read the least from the drive. A file being checked, or one that does not load here, is never picked; nor is, beside files that have both, one without a score or a measured speed.
// Three things order them: `tps`, the tok/s a file wrote on the reference PC over ordinary requests, where the drive was hardly read; `score`,
// which is its makers' own and was not measured here; and of files whose makers give none, the size.

/** A file's nearness to the full model, in percent of its makers' score of it; the file whose experts are the ones the makers released
 *  (`released`) stands for the full model. */
export const nearnessOf = f => (f.fit?.released ? 100 : f.fit?.score ?? 0);
/** The least of that score that the file to begin with keeps, where one here does. */
export const KEEPS = 99;

/** `files`: the model's, from the catalog. `by`: the figures of each by its id. Returns ids, null where there is none: { begin, fastest, nearest,
 *  smallest, nearer, least: [ids], keeps, scored }. `scored`: whether any file's makers give a score; `keeps`: whether the one to begin with is held here and keeps `KEEPS`. `least` is empty where a file is held; `fastest` needs a speed of each file it stands above; `nearer`, where
 *  none of those held keeps `KEEPS`, is the one that does and reads the least from the drive. */
export function picksOf(files, by) {
    const size = f => f.shards.reduce((n, s) => n + s.size, 0), first = (list, better) => [...list].sort(better)[0]?.id ?? null;
    const near = (a, b) => nearnessOf(b) - nearnessOf(a) || size(b) - size(a), quick = (a, b) => (b.fit.tps ?? 0) - (a.fit.tps ?? 0) || near(a, b);
    const scored = files.some(f => f.fit.score), loads = files.filter(f => !f.checking && (!scored || (f.fit.tps && nearnessOf(f))) && by[f.id]?.fits != null && !(by[f.id].short > 0) && !(by[f.id].more > 0));
    const held = loads.filter(f => by[f.id].fits || by[f.id].nearly);
    if (held.length) {
        const keep = held.filter(f => nearnessOf(f) >= KEEPS), others = keep.length ? [] : loads.filter(f => nearnessOf(f) >= KEEPS);
        return { begin: first(keep.length ? keep : held, keep.length ? quick : near), fastest: held.length > 1 && held.every(f => f.fit.tps) ? first(held, quick) : null,
            nearest: held.length > 1 ? first(held, near) : null, smallest: held.length > 1 ? first(held, (a, b) => size(a) - size(b)) : null, nearer: first(others, (a, b) => by[a.id].drive - by[b.id].drive), least: [], keeps: keep.length > 0, scored };
    }
    // The least from the drive, then each nearer the full model than those before it: three at most.
    const least = [];
    for (const f of [...loads].sort((a, b) => by[a.id].drive - by[b.id].drive || near(a, b))) if (least.length < 3 && least.every(l => near(f, l) < 0)) least.push(f);
    return { begin: least[0]?.id ?? null, fastest: null, nearest: null, smallest: null, nearer: null, least: least.map(f => f.id), keeps: false, scored };
}

/** The context, in positions, that a file of a model without experts leaves room for in VRAM where it is picked before a smaller one. */
const ROOM = 65536;
/** The same of a model without experts, Muse Glimmer's `files` by their figures (app/fit/dense.mjs): the one to begin with has the least of the model in RAM here; of
 *  those that have as little, room in VRAM for a context of `ROOM` beside it, or the most of it; and of these it is the largest, with the most bits a weight. `fastest`, where there are
 *  two: of those with the least in RAM the smallest, for every token reads all of it; `slower`: of the larger ones than the one to begin with the one that has the least in RAM. */
export function picksWhole(files, by) {
    const size = f => f.shards.reduce((n, s) => n + s.size, 0), loads = files.filter(f => !f.checking && by[f.id]?.fits), first = (better, list = loads) => [...list].sort(better)[0], moved = f => by[f.id].moved;
    const context = f => Math.min(by[f.id].inCard ?? 0, ROOM), begin = first((a, b) => moved(a) - moved(b) || context(b) - context(a) || size(b) - size(a));
    return { begin: begin?.id ?? null, fastest: loads.length > 1 ? first((a, b) => moved(a) - moved(b) || size(a) - size(b)).id : null, nearest: null, nearer: null, smallest: null,
        slower: first((a, b) => moved(a) - moved(b) || size(b) - size(a), loads.filter(f => size(f) > size(begin)))?.id ?? null, least: [], keeps: false };
}
