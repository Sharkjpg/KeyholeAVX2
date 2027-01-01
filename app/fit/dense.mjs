// What a start of a model without experts takes on this PC: `fit` of app/fit.mjs for Muse Glimmer's files. Such a model belongs in VRAM, and its context's
// keys and values beside it, whose room its load makes whole; the drive has no part in a token. What the card has no room for lies in RAM, where the card
// reads it, in the engine's own order (engine/src/glimmer/open.rs): first the older part of the context, down to 32,768 positions in VRAM; then the matrices
// of the model's last blocks, as few as make the room. The older part costs a chat something once it is that long, a block in RAM costs every token. On the
// RX 7900 GRE, 17.16 GB, a load found its room up to 16.6 GB taken by all programs together, and wrote as fast there as with 14.9; one that would have come
// to 16.85 ended for want of room.
import { CONTEXTS, GB, GIB } from "./pc.mjs";

/** What no program gets of a card, which Windows keeps; and what the other programs hold where that is not read, or for what a card holds whatever they hold
 *  now: the desktop and a browser. */
const KEPT = 0.5e9, OTHERS = 1.2e9;
/** The contexts a start can choose, up to the longest that the model was made for; "auto" takes none past 131,072. */
const LENGTHS = [...CONTEXTS, 524288, 1048576], AUTO = 131072;
/** Of a context that the card does not hold whole it holds the last pieces of so many positions, and so many of them before any block of the model goes to
 *  RAM. */
const PIECE = 8192, LEAST = 4 * PIECE;
/** What a load leaves free, by Windows' count: the engine's 0.3 GB beside its buffers and the pictures' encoder, or 0.6 where it holds more than `LEAST` positions
 *  beside the whole model (`roomy`); for either what the person has set (`gpu.spare`, KEYHOLE_SPARE_GB), 0.3 at the least. The buffers come to 0.135 GB less than
 *  Windows counted of a load (the catalog's `whole` and `draft`), and what every program holds has the engine's own 0.068 GB in it, which a process takes as it opens
 *  the card (Gpu::vram_unheld). */
const left = (gpu, roomy) => Math.max(0.3e9, gpu.spare ?? (roomy ? 0.6e9 : 0.3e9)) - 0.135e9 + 0.068e9;

/** Where a load of `file` at a context of `ctx` positions lies, with its draft model or without, beside `others` that other programs hold: `whole` and `keys`,
 *  the bytes of VRAM for the model and for the context; `inCard`, the positions of the context that these are, all of them or as many whole pieces as the card
 *  has the room for; `moved`, the bytes of the model's last blocks that lie in RAM, and `old`, those of the context, which RAM has whole where VRAM has not;
 *  `short`, the GB of VRAM, of 2^30 bytes as a card's size is said, that are missing with every block in RAM; and `more`, the GB of RAM that lie there, with
 *  1 GB beside them, more than Windows lets a GPU read: half of the PC's, which is less on every PC than what the reckoning of the other models leaves the
 *  engine (app/fit/pc.mjs, `reserve`). It loads where both are 0. */
function lies(file, { gpu, ram }, ctx, drafts, others = OTHERS) {
    const { whole, draft, position, blocks } = file.fit, all = whole + (drafts ? draft : 0), least = Math.min(ctx, LEAST) * position;
    // An integrated GPU's bytes are the driver's budget already (app/pc.mjs), the others' part out of it.
    const beside = gpu.bytes - (gpu.integrated ? 0 : KEPT + others) - all;
    let free = beside - left(gpu, false), moved = 0;
    for (let n = blocks.length; free < least && n > 0; n--) [free, moved] = [free + blocks[n - 1] * 1e6, moved + blocks[n - 1] * 1e6];
    if (free < least) return { whole: all - moved, keys: least, inCard: 0, moved, old: 0, short: Math.ceil((least - free) / GIB), more: 0 };
    if (!moved) free = Math.max(least, beside - left(gpu, true));
    const inCard = ctx * position <= free ? ctx : PIECE * Math.floor(free / (PIECE * position)), keys = inCard * position, old = inCard < ctx ? Math.ceil(ctx / PIECE) * PIECE * position : 0;
    // Its memory is the PC's RAM too, but for the part that the BIOS set aside, which the PC's does not have.
    const taken = gpu.integrated ? all - moved + keys - (gpu.aside ?? 0) : 0;
    return { whole: all - moved, keys, inCard, moved, old, short: 0, more: moved + old ? Math.max(0, Math.ceil((moved + old) / GB + 1) - Math.floor((ram / 2 - taken) / GB)) : 0 };
}
/** Whether it loads at that context whatever other programs hold now; so where the card is not read. */
const loads = (file, pc, ctx, drafts = true) => { const at = pc?.gpu?.bytes ? lies(file, pc, ctx, drafts) : null; return !at || !(at.short || at.more); };
/** The GB of VRAM that this PC's card lacks for it with every block in RAM, whatever other programs hold; 0 where it has them, or where the card is not read. */
export const vramShort = (file, pc, ctx) => (pc?.gpu?.bytes ? lies(file, pc, ctx, true).short : 0);

/** The context that a start of `file` takes where the settings hold `ctx`, which may have been chosen for another file: the longest up to it that loads on this
 *  PC; 0, auto, where none does. */
export const heldAt = (file, pc, ctx) => LENGTHS.filter(n => n <= ctx && loads(file, pc, n)).at(-1) ?? 0;

/** `fit` of app/fit.mjs, by the same names where they mean something here: `fits` (it loads at that context), `context` (auto: the longest up to 131,072 that
 *  leaves the whole model in VRAM beside what other programs hold now; else the shortest, with blocks of the model in RAM), `full`, `atOnce`, `short`, `more`
 *  and `loadsAt` (the longest context that loads, 0 where none does). And these more: `wholeAt` (the longest that lies in VRAM with the whole model, 0 where
 *  none does); of this context beside the other programs now, `inCard` (0 where the card has no room for the load, or RAM none for what it leaves over),
 *  `whole`, `keys`, `moved` and `old` (`lies`); `slowsAt` (the length past which a chat slows down faster, since a token then reads keys and values in RAM: a piece less than the card holds, by
 *  the engine's `Sizes::old`; 0 where it holds them all); and in bytes `others` (what other programs hold now, null where that is not known) and `free` (what
 *  the card has left beside all of them). `bare`: the same without its draft model (app/web/figures.js, `asStarted`). */
export function fitDense(file, pc, ctx = 0) {
    return { ...reckoned(file, pc, ctx, true), bare: reckoned(file, pc, ctx, false) };
}
function reckoned(file, pc, ctx, drafts) {
    const { gpu } = pc, card = gpu?.bytes, none = { ram: null, need: null, room: null, more: 0, vram: null, pool: 0, lacks: null, rooms: false, loaded: null, seen: null, atOnce: true };
    if (!card) return { ...none, fits: null, drive: null, context: CONTEXTS[0], full: ctx || CONTEXTS[0], short: 0, loadsAt: null };
    const others = gpu.integrated ? null : gpu.others ?? null, now = n => lies(file, pc, n, drafts, others ?? undefined), longest = is => LENGTHS.filter(is).at(-1) ?? 0;
    const context = longest(n => { const at = now(n); return n <= AUTO && !at.moved && !at.more; }) || CONTEXTS[0], full = ctx || context;
    const { short, more } = lies(file, pc, full, drafts), at = now(full), { whole, keys, moved, old } = at, inCard = at.more && !more ? 0 : at.inCard;
    return { ...none, fits: !short && !more, drive: 0, context, full, short, more, loadsAt: longest(n => loads(file, pc, n, drafts)), wholeAt: longest(n => { const at = lies(file, pc, n, drafts); return at.inCard === n && !at.moved; }),
        inCard, slowsAt: old && inCard ? inCard - PIECE : 0, whole, keys, moved, old, others, free: card - (gpu.integrated ? 0 : KEPT) - whole - keys - (others ?? 0) };
}
