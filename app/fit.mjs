// The defaults this PC gives a file of the catalog (app/models/catalog.mjs), from its RAM and its GPU's memory as
// app/pc.mjs reads them: the RAM to lock for experts, the VRAM the engine takes, the longest context, whether the file
// fits this PC at its full speed, and the files the page tags "fastest" and "nearest the 8-bit file". Each is a reckoning from the records' figures that the
// catalog carries (a file's experts, the bytes of a slot, the experts a 16 GB card held at the load); a setting set by
// hand is used as it is. docs/app.md, "Defaults from this PC", says the same in words.
import { FILES } from "./models/catalog.mjs";

const GB = 1e9, GIB = 2 ** 30;
/** What Windows and the other programs keep of RAM: about 12 GB of a 32 GB PC was used by everything but the engine in a
 *  real session; three eighths of a smaller PC's. */
export const reserve = total => Math.min(12 * GIB, (3 * total) / 8);
/** The records' card: the experts in VRAM that the catalog gives were held by a 16 GB GPU. */
const CARD = 16 * GIB;
/** Bytes a context's position takes of VRAM for the attention's keys and values in 32 bits: Flash-Next's 52 KB,
 *  Qwen4-35B-A3B's 10.7 GB at 262,144. "auto" is the longest context whose full keys take at most this share of the card
 *  in 32 bits, and never past 131,072, where a start would hold them in 16 bits (KEYHOLE_KV16), which moves exact mode's
 *  output: that is on only where a person chooses 262,144. 131,072 on a 16 GB card, as the records ran it. */
const KV = { flash: 52e3, q35: 10.7e9 / 262144 }, KV_SHARE = 0.45;
export const CONTEXTS = [32768, 49152, 65536, 98304, 131072, 262144];

/** This PC's defaults for `file` (a catalog file) at a context of `ctx` positions (0 or none: `context`, the auto one),
 *  given `pc` ({ ram, gpu: { bytes } }, null where not read): `ram` the GB to lock (whole, 8 to 28), `need` the GB that
 *  hold every expert VRAM does not once the context is full, `room` what this PC leaves the engine, `fits` (every expert
 *  in VRAM or RAM), `drive` the GB of experts held nowhere, read from the drive when a token picks them (exact mode waits
 *  for them, never waiting stands in for them), `more` the GB of RAM it lacks to load at all (where this PC leaves the
 *  engine less than the 8 GB it locks at least), `context` the longest context, `vram` the GB the engine takes (all but
 *  the 1.2 GB left to other programs). The experts in VRAM are the load's; as the context fills, its keys and values take
 *  the room of experts, which then need RAM: a full 262,144 of Qwen4-35B-A3B's 16-bit keys took 3,020 of a load's 4,934
 *  (results/qwen4-35b.md, "What a long context costs a token"). Null figures where the file or the PC gives none. */
export function fit(file, pc, ctx = 0) {
    const f = file?.fit, total = pc?.ram, card = pc?.gpu?.bytes;
    if (!f || !total) return { ram: null, need: null, room: null, fits: null, more: null, drive: null, context: null, vram: null };
    const free = Math.floor((total - reserve(total)) / GB), room = Math.max(8, Math.min(28, free));
    const flash = file.kind.startsWith("flash"), kv = flash ? KV.flash : KV.q35, can = (card ?? CARD) * KV_SHARE;
    const context = CONTEXTS.filter(n => n <= 131072 && n * kv <= can).at(-1) ?? 32768;
    const full = ctx || context, keys = full * kv / (!flash && full > 131072 ? 2 : 1); // past 131,072 a start holds the 35B's keys in 16 bits
    const loaded = Math.max(0, Math.round(f.vram + (card ? (card - CARD) / f.slot : 0)));
    const inVram = Math.max(0, loaded - Math.ceil(keys / f.slot)), left = Math.max(0, f.experts - inVram) * f.slot;
    const need = Math.ceil(left / GB + 1); // and 1 GB more: the slots' pages, and a few experts more than a load's count
    const ram = Math.max(8, Math.min(room, need));
    return { ram, need, room, fits: !f.drive && need <= room, more: Math.max(0, 8 - free), drive: !f.drive && need <= room ? 0 : Math.max(1, Math.round((left - ram * GB) / GB)),
        context, vram: card ? Math.round((card / GIB - 1.2) * 10) / 10 : null };
}

/** Of Qwen4-35B-A3B's files that fit this PC at a context of `ctx` (0: auto), the one that `better` puts first. */
const best = (pc, ctx, has, better) => FILES.filter(f => f.model === "qwen4-35b" && !f.checking && has(f.fit) && fit(f, pc, ctx).fits).sort((a, b) => better(a.fit, b.fit))[0]?.id ?? null;
/** The page's two tags, each a fact of the records: "fastest", the file that wrote the same reply fastest (results/quants.md,
 *  like for like: each file following the IQ4_NL-experts file's reply), and "nearest the 8-bit file", the lowest KL from the
 *  8-bit file's output on the code reply; each among the files that fit this PC. */
export const fastest = (pc, ctx = 0) => best(pc, ctx, f => f?.tps != null, (a, b) => b.tps - a.tps);
export const nearest = (pc, ctx = 0) => best(pc, ctx, f => f?.kl != null, (a, b) => a.kl - b.kl);

/** Every file's defaults at the context the settings name (0: auto), by its id, and the two tags' files: what the page is
 *  told. */
export const fits = (pc, ctx = 0) => ({ byFile: Object.fromEntries(FILES.map(f => [f.id, fit(f, pc, ctx)])), fastest: pc ? fastest(pc, ctx) : null, nearest: pc ? nearest(pc, ctx) : null });
