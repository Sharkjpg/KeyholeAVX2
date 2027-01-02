// The defaults this PC gives a file of the catalog (app/models/catalog.mjs), from its RAM and its GPU's memory as
// app/pc.mjs reads them: the RAM to lock for experts, the VRAM the engine takes, the longest context, whether the file
// fits this PC at its full speed, and the files the page tags "fastest" and "nearest the 8-bit file". Each is a reckoning from the records' figures that the
// catalog carries (a file's experts, the bytes of a slot, the experts a 16 GB card held at the load); a setting set by
// hand is used as it is. docs/app.md, "Defaults from this PC", says the same in words.
// NemoChonk-Nano's files are reckoned in a file of their own (app/fit/nemochonk.mjs), and picked in another (picks.mjs); those of a
// model without experts, which lies whole in VRAM, in a third (dense.mjs).
import { FILES, longest } from "./models/catalog.mjs";
import { fitDense, heldAt, vramShort as denseShort } from "./fit/dense.mjs";
import { fitNano, vramShort as nanoShort } from "./fit/nemochonk.mjs";
import { BUDGET, BUDGETED, CARD, CONTEXTS, GB, GIB, KV_SHARE, OTHERS, ramMost, reserve, sparing } from "./fit/pc.mjs";
import { picksOf, picksWhole } from "./fit/picks.mjs";
import { ramHolds, ramTakes } from "./web/figures.js";
export { CONTEXTS, heldAt, ramMost, reserve, sparing };


// "auto" is the longest context whose full keys take at most `KV_SHARE` of the card in 32 bits (`FAMILY`, below, has the
// bytes a position takes), and never past 131,072, where a start would hold them in 16 bits (KEYHOLE_KV16), which moves exact mode's
// output: that is on only where a person chooses 262,144. 131,072 on a 16 GB card, as the records ran it.
/** Qwen4-35B-A3B's full keys also fit what the driver's budget leaves beside the model's other parts: those took 4.61 GB
 *  with the drafting head (UD-IQ4_XS at 65,536 on the RX 7900 GRE, KEYHOLE_VRAM_WATCH=1: 4,613 MB since the load began),
 *  and the engine keeps 0.5 GB spare (engine/src/qwen4/layout.rs, MARGIN); the budget is the lowest share of a card seen,
 *  an RTX 3070 Laptop GPU's 7.60 GB of 8.59 (`kbench mem`; the RX 7900 GRE's 0.949). So 49,152 on an 8 GB card, where
 *  that laptop's load at 131,072 ended for want of room and 49,152 loaded with 1,915 experts in VRAM; 131,072 still on
 *  a 12 or 16 GB one. The 8-bit files and the IQ4_NL-experts file take more beside their experts: on an 8 GB card the
 *  load says how long a context fits. Flash-Next's other parts alone take more than an 8 GB card. */
const Q35_BESIDE = 4.61e9 + 0.5e9;
/** What the reckoning needs of each family beside a file's own figures, by its file's `kind`: `layers`, the layers that have
 *  experts, and `kv`, the bytes of VRAM a context's position takes for the attention's keys and values in 32 bits
 *  (Flash-Next's 52 KB, Qwen4-35B-A3B's 10.7 GB at 262,144). */
const FAMILY = { flash: { layers: 48, kv: 52e3 }, q35: { layers: 40, kv: 10.7e9 / 262144, beside: Q35_BESIDE } };
const familyOf = file => FAMILY[Object.keys(FAMILY).find(name => file.kind.startsWith(name))];
const nano = file => file.kind === "nemo";
/** Whether `file` is of a model without experts, all of it in VRAM: Muse Glimmer's. No start of it locks RAM. */
export const dense = file => file?.kind === "muse";
/** Whether a load of `file` makes the room of its context's keys all at once: NemoChonk-Nano's, whose experts RAM keeps each at its own size
 *  without being asked, and a model's without experts. */
export const keysAtOnce = file => nano(file) || dense(file);
/** The GB of VRAM that this PC's card lacks for a load of `file` at a context of `ctx`, whatever other programs hold: of the models
 *  whose load makes all its room at once; 0 for the other families, whose keys take the room of experts as the context fills. */
export const vramShort = (file, pc, ctx) => (dense(file) ? denseShort(file, pc, ctx) : nano(file) ? nanoShort(file, pc, ctx) : 0);
/** Past 131,072 positions Qwen4-35B-A3B's starts hold only a cache of 81,920 positions' keys and values in VRAM (1.68 GB in
 *  16 bits) and the rest, at least as many, in a pool in RAM that comes out of the RAM locked (KEYHOLE_KVRAM, which
 *  app/engine/modes.mjs sets for the exact modes; engine/src/qwen4/kvram.rs): 3.69 GB at 262,144, 9.06 at 524,288. The
 *  cache and the pool come to every position's keys, so the RAM is the one a reckoning of every key in VRAM gives, but
 *  for where those keys would take more than the experts' whole room in VRAM, as at 524,288, which this one keeps. */
const CACHE = 81920, KV16 = 20480; // positions; bytes a position takes of the ten layers' keys and values in 16 bits
/** Bytes of VRAM a position takes past 262,144 beside the keys, reserved at the load (engine/src/qwen4/layout.rs,
 *  `ledger`): the indexer's scores at batches of 1,024 (1,024), its pooled keys (1,280), the rotary table (256) and the
 *  head's cache with its raw and pooled keys (2,688). Up to 262,144 the 1 GB beside the experts holds it: the app's
 *  sessions there kept every expert at the RAM reckoned without it. */
const BESIDE = 5248;

/** This PC's defaults for `file` (a catalog file) at a context of `ctx` positions (0 or none: `context`, the auto one),
 *  given `pc` ({ ram, gpu: { bytes, integrated, others } }, null where not read) and `seen`, this PC's own last load of the
 *  file at that context (app.mjs's loads.json: { vram, stay, when }; `fitHere` finds it): `ram` the GB to lock (whole, 8 to `ramMost`; less on
 *  an integrated GPU that holds every expert with the context full, where only what the load needs beside them is locked;
 *  on any GPU the engine gives back what it finds it does not need: engine/src/qwen4/open.rs), `need` the GB that
 *  hold every expert VRAM does not once the context is full, `room` what this PC leaves the engine, `fits` (every expert
 *  in VRAM or RAM: the RAM locked holds every expert VRAM lacks with the context full), `drive` the GB of experts held nowhere, read from the drive when a token picks them (exact mode waits
 *  for them, never waiting stands in for them), `more` the GB of RAM it lacks to load at all (where this PC leaves the
 *  engine less than the 8 GB it locks at least, or than that integrated GPU's start locks), `context` the longest context, `vram` the GB the engine takes (all but
 *  the 0.6 GB left to other programs), `pool` the GB of the RAM locked that the old positions' keys and values take past
 *  131,072 (0 below), `lacks` the experts VRAM does not hold once the context is full (`loaded`: those a load holds there before the context
 *  fills; `full`: that context), `rooms` whether RAM keeps each of
 *  them at its own size (below). The experts in VRAM are the load's; as the context fills, its keys and values take
 *  the room of experts, which then need RAM: a full 262,144 of Qwen4-35B-A3B's 16-bit keys took 3,020 of a load's 4,934
 *  (results/archive/long-context-history.md, "What a long context costs a token"); `seen` the time of the load the figures took the experts
 *  in VRAM from, null where they are reckoned. Null figures where the file or the PC gives none; without the card's
 *  memory (no GPU read), only the RAM's: the room for experts in VRAM is not known, so no file is said to fit or not, and
 *  the context stays at the shortest (a 16 GB card's reckoning in its place said every file fit an 8 GB laptop).
 *  NemoChonk-Nano's figures are `fitNano`'s: these, `atOnce` (the load makes the context's keys their whole room, and every context is
 *  in one precision), `short` (the GB of VRAM this card lacks to load it at all at that context) and those that file names. A model's
 *  without experts are `fitDense`'s: no experts, no RAM for them and no drive, but `atOnce`, `short` and those that file names. */
export function fit(file, pc, ctx = 0, seen = null) {
    const f = file?.fit, total = pc?.ram, card = pc?.gpu?.bytes;
    if (!f || !total) return { ram: null, need: null, room: null, fits: null, more: null, drive: null, context: null, vram: null, pool: null, loaded: null, full: null, seen: null };
    if (dense(file)) return fitDense(file, pc, ctx);
    if (nano(file)) return fitNano(file, pc, ctx, seen);
    // Where a file's layers differ in size, an expert takes `mean` bytes of VRAM on average (app/models/catalog.mjs).
    const { layers, kv, beside: parts = 0 } = familyOf(file), inCard = f.mean ?? f.slot;
    // Qwen4-35B-A3B's keys also fit beside its other parts (Q35_BESIDE).
    const context = !card ? 32768 : CONTEXTS.filter(n => n <= 131072 && n * kv <= card * KV_SHARE && (!parts || n * kv <= card * BUDGET - parts)).at(-1) ?? 32768;
    // Past 131,072 a start holds the 35B's keys in 16 bits, the cache's in VRAM and the rest in RAM (CACHE, BESIDE).
    const full = ctx || context, pooled = file.kind.startsWith("q35") && full > 131072;
    const keys = pooled ? Math.min(full, CACHE) * KV16 + Math.max(0, full - 262144) * BESIDE : full * kv, pool = pooled ? Math.max(full - CACHE, CACHE) * KV16 : 0;
    // An integrated GPU's memory is the PC's RAM: what the engine takes of it (every expert, the keys, and what the records'
    // card held beside its experts) is no longer there to lock.
    const shares = !!pc.gpu?.integrated, taken = shares ? Math.min(card * BUDGET, f.experts * inCard + keys + CARD - f.vram * inCard) : 0;
    // So a start there locks no more than what the experts its GPU lacks take, and not 8 GB at least: every GB that RAM holds twice is one that Windows
    // lacks. On a PC of 32 GB with a Radeon 740M, whose GPU held 7,470 of UD-IQ2_XXS's experts, 11 GB were locked for the other 2,770, and the whole
    // PC was slow (issue #128). `least`: what the load needs of RAM whatever the GPU holds, the old positions' keys and values past 131,072 (`pool`) and
    // two layers' experts (a batch's layer and the next one's, read ahead: engine/src/qwen4/open.rs refuses less), and 1 GB more.
    const least = shares ? Math.ceil((pool + ramTakes(f, (2 * f.experts) / layers, false)) / GB) + 1 : 8;
    const free = Math.floor((total - reserve(total) - taken) / GB), room = Math.max(least, Math.min(ramMost(total), free));
    if (!card) return { ram: room, need: null, room, fits: null, more: Math.max(0, least - free), drive: null, context, vram: null, pool: Math.round(pool / GB * 100) / 100, lacks: null, rooms: false, loaded: null, full, seen: null };
    // The experts a load holds in VRAM: this PC's own last load of the file at this context (`seen`: its count, and the
    // engine's own count of those that stay as the context fills, where it said one), else the records' count, moved by
    // this card's bytes and by the VRAM this PC's other programs hold in place of the records' OTHERS. An integrated GPU's are the
    // PC's RAM, whose reserve takes them; its bytes stand against the records' card's budget, and its count is of the experts that card had
    // room for (`room`), where it held every one of the file: 6,162 and 3,826 reckoned for the 7,470 and 4,939 that the Radeon 740M held.
    const others = shares ? OTHERS : pc.gpu.others ?? OTHERS;
    const beside = shares ? (card - BUDGETED) / inCard : (card - CARD + OTHERS - others) / inCard, taking = Math.ceil(keys / inCard);
    const most = Math.max(0, Math.round((shares ? f.room ?? f.vram : f.vram) + beside)), loaded = seen?.vram ?? most;
    // Whether VRAM holds every expert with the context full too: this PC's own load held them all and said of none that it
    // leaves (it says how many stay where some do), or, reckoned, the card has the room, by what the records' card had room
    // for (`room`) where that card held every expert of the file: its count is then the file's own 10,240, and the keys
    // taken from it made every card look too small for them.
    const whole = seen ? seen.vram >= f.experts && seen.stay == null : Math.round((f.room ?? f.vram) + beside) - taking >= f.experts;
    const inVram = whole ? f.experts : seen?.stay ?? Math.min(f.experts, Math.max(0, loaded - taking)), lacks = Math.max(0, f.experts - inVram);
    // RAM holds the experts VRAM lacks in slots of the largest one's size. A file whose layers' experts differ (`sizes`)
    // can have each kept at its own size instead (KEYHOLE_RAM_ROOMS=1: `ramVars`), which takes up to a third less RAM
    // and a little time at each expert that enters: so only where whole slots do not fit this PC.
    const gbOf = bytes => Math.ceil(bytes / GB + 1); // and 1 GB more: the slots' pages, and a few experts more than a load's count
    const rooms = !!f.sizes && gbOf(ramTakes(f, lacks, false) + pool) > room, left = ramTakes(f, lacks, rooms) + pool, need = gbOf(left);
    // On an integrated GPU a figure too small is refused at the load in words (the engine's "RAM for N experts is too little"), not a crash.
    const ram = Math.max(least, Math.min(room, need));
    // It fits where the RAM locked holds every expert VRAM lacks: the GB more that `need` asks for sets the RAM default
    // where this PC has the room, and is no part of whether the experts fit (UD-IQ2_XXS's 10,240 take 9.5 GB, and an
    // 8 GB laptop's 10 GB of room held them all, where `need` said 11 and the page "reads 1 GB from the drive").
    const over = left - ram * GB, fits = !f.drive && over <= 0;
    return { ram, need, room, fits, more: Math.max(0, (shares ? ram : 8) - free), drive: fits ? 0 : Math.max(1, Math.round(over / GB)),
        context, vram: Math.round((card / GIB - 0.6) * 10) / 10, pool: Math.round(pool / GB * 100) / 100, lacks, rooms, loaded: whole ? f.experts : Math.min(loaded, f.experts), full, seen: seen ? seen.when ?? 0 : null };
}

/** This PC's last load of `file` at a context of `ctx`, of any of its modes, the latest: app.mjs keeps them by mode and
 *  context (loads.json); null where there is none. */
const seenOf = (file, ctx, loads) => (file?.modes ?? []).map(m => loads?.[`${m.word} ${ctx}`]).filter(l => Number.isFinite(l?.vram)).sort((a, b) => (b.when ?? 0) - (a.when ?? 0))[0] ?? null;
/** `fit` with this PC's own last load of the file at that context where it has one (`loads`, app.mjs's), else reckoned.
 *  Where `ctx`, the settings' for every file, is more than the file takes in any of its modes, at its longest: the
 *  figures are of a start it can make. */
export const fitHere = (file, pc, ctx = 0, loads = null) => {
    const n = file ? Math.min(ctx, Math.max(...file.modes.map(m => longest(file, m)))) : ctx, at = n || fit(file, pc).context;
    return fit(file, pc, n, at ? seenOf(file, at, loads) : null);
};

/** A start's RAM as the engine's variables, for `file` at a context of `ctx` on this PC: KEYHOLE_RAM_GB, the one `env`
 *  holds (the settings', a flag's) else this PC's own default where there is one; and KEYHOLE_RAM_ROOMS=1 for a file
 *  whose layers' experts differ in size, where whole slots of that RAM do not hold the experts VRAM lacks: RAM then
 *  keeps each expert at its own size (engine/src/store.rs, `own_rooms`). One that `env` holds stays as it is. Of a file of one's own that the engine has not
 *  said the sizes of (models/own.mjs), `most` is the GB its family's starts ask for (engine/modes.mjs), and where this PC leaves less, that. 16 GB asked of a
 *  PC of 16 left Windows nothing, and the engine ended for want of memory (issue #88). */
export function ramVars(file, pc, ctx, env = {}, loads = null, most = null) {
    if (dense(file)) return {}; // it has no experts for RAM, and takes the RAM of a long context by itself
    if (most != null && !file?.fit && env.KEYHOLE_RAM_GB == null) {
        const room = pc?.ram ? Math.max(8, Math.min(ramMost(pc.ram), Math.floor((pc.ram - reserve(pc.ram)) / GB))) : most;
        return room < most ? { KEYHOLE_RAM_GB: String(room) } : {};
    }
    const auto = fitHere(file, pc, ctx, loads), gb = env.KEYHOLE_RAM_GB ?? auto.ram;
    const own = env.KEYHOLE_RAM_ROOMS == null && gb != null && !!file?.fit?.sizes && !keysAtOnce(file) && auto.lacks != null && ramHolds(file.fit, (+gb - auto.pool) * GB, false) < auto.lacks;
    return { ...(gb != null && { KEYHOLE_RAM_GB: String(gb) }), ...(own && { KEYHOLE_RAM_ROOMS: "1" }) };
}

/** The context and the RAM that the app's first open settled into the settings before this version, from the file of the
 *  mode the settings had then, before any file was chosen: Flash-Next's, the default mode then. They stayed for whatever
 *  file was started later: 21 GB of RAM locked on a PC of 32 GB with a 16 GB card, where UD-IQ4_XS takes 14, and a
 *  context of 65,536 on an 8 GB card, where 49,152 fits. Settings `s` that still hold that pair as this PC `pc` gives it
 *  get both back to auto ({ context: 0, ramGb: null }), so that each start reckons them from its own file, as a first
 *  start does now; other settings, or a PC not read, give null. A start of Flash-Next reckons the same pair again. */
export function earlierFigures(s, pc) {
    const flash = FILES.find(f => f.id === "Qwen3.8-Flash-Next-IQ4_NL"), context = fit(flash, pc).context;
    if (!context || s.context !== context || s.ramGb == null || s.ramGb !== fit(flash, pc, context).ram) return null;
    return { context: 0, ramGb: null };
}

/** Of Qwen4-35B-A3B's files that fit this PC at a context of `ctx` (0: auto), the one that `better` puts first: of its
 *  files of 4 bits and more where one fits, else of its files under 4 bits (the catalog's `low`), which are for a PC
 *  that holds no other; none where fewer than two fit. */
const best = (pc, ctx, has, better, loads) => {
    const fitting = FILES.filter(f => f.model === "qwen4-35b" && !f.checking && has(f.fit) && fitHere(f, pc, ctx, loads).fits), full = fitting.filter(f => !f.low);
    const among = full.length ? full : fitting; // a tag compares: with one file that fits, none
    return among.length > 1 ? among.sort((a, b) => better(a.fit, b.fit))[0].id : null;
};
/** The page's two tags, each a fact of the records: "fastest", the file that wrote the same reply fastest (results/files.md,
 *  like for like: each file following the IQ4_NL-experts file's reply), and "nearest the 8-bit file", the lowest KL from the
 *  8-bit file's output on the code reply; each among the files that fit this PC. */
export const fastest = (pc, ctx = 0, loads = null) => best(pc, ctx, f => f?.tps != null, (a, b) => b.tps - a.tps, loads);
export const nearest = (pc, ctx = 0, loads = null) => best(pc, ctx, f => f?.kl != null, (a, b) => a.kl - b.kl, loads);

/** Every file's defaults at the context the settings name (0: auto), by its id, the two tags' files, and the files picked of a model that has
 *  picks of its own, by the model's id (`picks`: each of NemoChonk-Nano's and Muse Glimmer's kinds', app/fit/picks.mjs): what the page is told. `loads`: this PC's own
 *  (app.mjs), whose counts stand in for the reckoned ones. Where none loads at a context chosen, `auto` is the one to begin with at the auto one.
 *  A model without experts is reckoned at the context that a start of it would take in place of one that does not load here. `own`: the files of one's own,
 *  as files of the catalog (models/own.mjs). */
export const fits = (pc, ctx = 0, loads = null, own = []) => {
    const byFile = Object.fromEntries([...FILES, ...own].map(f => [f.id, fitHere(f, pc, dense(f) && f.fit ? heldAt(f, pc, ctx) : ctx, loads)]));
    return { byFile, fastest: pc ? fastest(pc, ctx, loads) : null, nearest: pc ? nearest(pc, ctx, loads) : null, picks: Object.fromEntries(Object.entries(PICKED).map(([id, { files, pick }]) => {
        const picks = pick(files, byFile);
        return [id, ctx && !picks.begin && pick === picksOf ? { ...picks, auto: beginOf(id, pc, 0, loads) } : picks];
    })) };
};
/** The models that have picks of their own, by id, with their files and how they are picked: a family's kinds each have theirs. */
const PICKED = Object.fromEntries(Object.entries(Object.groupBy(FILES.filter(f => nano(f) || dense(f)), f => f.model)).map(([id, files]) => [id, { files, pick: nano(files[0]) ? picksOf : picksWhole }]));
/** The file to begin with on this PC of a model that has picks of its own, by its id, or null where none loads here or this PC is not read; with `among`, of
 *  the files with those ids alone (the ones on this PC). */
export const beginNano = (pc, ctx = 0, loads = null, among = null) => beginOf("nemochonk", pc, ctx, loads, among);
export function beginOf(model, pc, ctx = 0, loads = null, among = null) {
    const { files, pick } = PICKED[model];
    return pick(files.filter(f => !among || among.includes(f.id)), Object.fromEntries(files.map(f => [f.id, fitHere(f, pc, ctx, loads)]))).begin;
}
/** Every file's defaults at each of `contexts`, by context and id: the Start page's RAM row follows the context chosen
 *  there before it is started (the settings' context changes only at a start). */
export const fitsAt = (pc, contexts, loads = null, own = []) => Object.fromEntries(contexts.map(n => [n, Object.fromEntries([...FILES, ...own].map(f => [f.id, fitHere(f, pc, n, loads)]))]));
