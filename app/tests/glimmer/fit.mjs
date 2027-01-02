// What Muse Glimmer's files take on cards of several sizes, of RAM and beside other programs (app/fit/dense.mjs), by the counts of their loads and the engine's own
// order; and which of them is picked for a PC (app/fit/picks.mjs). app/tests/glimmer.mjs runs it, on a PC of 32 GB of RAM.
import assert from "node:assert";
import { advice } from "../../engine/advice.mjs";
import { beginOf, fit, fits, fitHere, heldAt, ramVars, sparing, vramShort } from "../../fit.mjs";
import { asStarted } from "../../web/figures.js";

const GIB = 2 ** 30, PIECE = 8192;
/** The reference card's bytes, as the engine says them. */
const OWN = 17163091968 / GIB;

/** `large`, `small`: the catalog's files of 3 and of 2 bits a weight; `word`: a start of the first. */
export function fitted(large, small, word) {
    const pc = (card, more, ram = 32) => ({ ram: ram * GIB, gpu: card ? { bytes: card * GIB, ...more } : null }), gb = bytes => +(bytes / 1e9).toFixed(2);

    // By the counts of their loads on the 16 GB card, with the 0.22 GB that the first picture takes: 13.27 and 11.69 GB at 32,768, 1.3 more of the second at 131,072.
    const took = (file, ctx) => { const f = fit(file, pc(16), ctx); return gb(f.whole + f.keys); };
    assert.deepStrictEqual([took(large, 32768), took(small, 32768), took(small, 131072)], [13.49, 11.92, 13.22]);
    assert.deepStrictEqual([large, small].map(f => [f.fit.blocks.length, f.fit.blocks.reduce((n, mb) => n + mb, 0)]), [[52, 9681], [52, 8242]]);

    // The engine's own search (engine/src/glimmer/open.rs), step by step: no block in RAM, then one more of the last ones each time; with each the whole context in VRAM, then a piece
    // less each time, down to 32,768 positions or the whole of a shorter context; the first that fits, with 0.3 GB more to spare for more positions than those beside the whole model.
    // The figures are its find on every card, however crowded, at every context.
    const search = (file, free, ctx) => {
        const { whole, draft, position, blocks } = file.fit, helds = [ctx];
        for (let n = Math.ceil(ctx / PIECE) - 1; n >= 2; n--) helds.push(n * PIECE);
        for (let aside = 0; aside <= blocks.length; aside++) {
            const moved = 1e6 * blocks.slice(blocks.length - aside).reduce((n, mb) => n + mb, 0);
            for (const held of helds.filter(h => h >= Math.min(ctx, 32768))) if (whole + draft - moved + held * position + (!aside && held > 32768 ? 0.533e9 : 0.233e9) <= free) return [held, moved];
        }
        return [0, 1e6 * blocks.reduce((n, mb) => n + mb, 0)];
    };
    // And six loads of the real engine on the reference card, by its own lines: the positions it held there, and its blocks in RAM (0, 2, 8 and 6 of them). The room that each had is that of a
    // run beside so much of other programs (`--room`: the card's bytes less those, the 0.5 GB that Windows keeps and the 0.068 that a process takes). They were runs without the vision file, whose
    // 0.22 GB are in `whole`.
    const runs = [[large, 1.163e9, 262144, 155648, 0], [large, 1.163e9, 131072, 131072, 0], [small, 1.163e9, 262144, 262144, 0], [large, 3.383e9, 131072, 40960, 0.39], [large, 4.459e9, 131072, 40960, 1.5], [small, 5.535e9, 32768, 32768, 0.95]];
    for (const [file, others, ctx, held, moved] of runs) { const f = fit({ ...file, fit: { ...file.fit, whole: file.fit.whole - 0.22e9 } }, pc(OWN, { others }), ctx); assert.deepStrictEqual([f.inCard, gb(f.moved)], [held, moved]); }
    // What the person sets to be left free on the card stands in the place of both of the engine's numbers.
    assert.deepStrictEqual([null, 0.5, 1.5, 3].map(spare => { const f = fit(large, sparing(pc(OWN, { others: 1.163e9 }), spare), 262144); return [f.inCard, gb(f.moved)]; }), [[139264, 0], [147456, 0], [73728, 0], [40960, 1.1]]);
    let tried = 0;
    for (const file of [large, small]) for (const card of [4, 6, 8, 10, 12, OWN, 16, 24]) for (const others of [0.3e9, 1.2e9, 2.2e9, 3.1e9, 5.5e9]) for (const ctx of [4096, 32768, 49152, 131072, 262144, 1048576]) {
        const f = fit(file, pc(card, { others }, 64), ctx); // RAM enough for whatever the card has no room for
        assert.deepStrictEqual([f.inCard, f.moved], search(file, card * GIB - 0.5e9 - others, ctx), `${file.id} on ${card} GB beside ${others / 1e9} at ${ctx}`);
        // RAM has the whole context where VRAM has not; a chat slows down faster from a piece less than the card holds on.
        assert.deepStrictEqual([f.old, f.slowsAt], f.inCard && f.inCard < ctx ? [Math.ceil(ctx / PIECE) * PIECE * 13312, f.inCard - PIECE] : [0, 0]);
        tried++;
    }
    assert.strictEqual(tried, 480);

    // By card at auto, where this PC's other programs are not counted: whether it loads, the context, the GB of the model in RAM, and the longest contexts, whole in VRAM and at all.
    const says = (file, at, ctx) => { const f = fit(file, at, ctx); return [f.fits, f.context / 1024, gb(f.moved), f.wholeAt / 1024, f.loadsAt / 1024]; }, by = file => [6, 8, 12, 16, 20, 24, 32].map(card => says(file, pc(card)));
    assert.deepStrictEqual(by(large), [[true, 32, 8.99, 0, 512], [true, 32, 6.87, 0, 512], [true, 32, 2.6, 0, 512], [true, 128, 0, 128, 1024], [true, 128, 0, 256, 1024], [true, 128, 0, 512, 1024], [true, 128, 0, 1024, 1024]]);
    assert.deepStrictEqual(by(small), [[true, 32, 7.51, 0, 512], [true, 32, 5.33, 0, 512], [true, 32, 1.11, 0, 1024], [true, 128, 0, 128, 1024], [true, 128, 0, 512, 1024], [true, 128, 0, 512, 1024], [true, 128, 0, 1024, 1024]]);
    // A card of 4 GB has not the room with every block in RAM. By this PC's RAM, of which Windows lets a GPU read half: what the blocks and the context there lack.
    assert.deepStrictEqual([large, small].map(file => { const f = fit(file, pc(4)); return [f.fits, f.short, f.more, f.loadsAt]; }), [[false, 2, 0, 0], [false, 2, 0, 0]]);
    assert.deepStrictEqual([[large, 16], [small, 16], [small, 8], [small, 12]].map(([file, ram]) => { const f = fit(file, pc(8, {}, ram)); return [f.fits, f.short, f.more, f.loadsAt / 1024]; }), [[true, 0, 0, 32], [true, 0, 0, 96], [false, 0, 3, 0], [false, 0, 1, 0]]);
    assert.deepStrictEqual([8, 12, 16, 24, 32, 64].map(ram => { const f = fit(large, pc(16, {}, ram), 1048576); return [f.loadsAt / 1024, f.fits, f.more]; }), [[128, false, 11], [256, false, 9], [512, false, 7], [512, false, 3], [1024, true, 0], [1024, true, 0]]);
    // Auto is the longest context up to 131,072 that leaves the whole model in VRAM beside what other programs hold now, though the context's older part may lie in RAM; where none does,
    // 32,768, with blocks in RAM. Beside 13 GB of theirs there is no room for a start, which is said.
    assert.deepStrictEqual([0.84e9, 1.7e9, 1.97e9, 2.6e9, 3.2e9, 4e9, 13e9].map(others => { const f = fit(large, pc(16, { others })); return [f.context / 1024, f.fits, f.inCard / 1024, gb(f.moved)]; }),
        [[128, true, 128, 0], [128, true, 96, 0], [128, true, 80, 0], [128, true, 32, 0], [32, true, 32, 0.39], [32, true, 32, 1.1], [32, true, 0, 9.68]]);
    // On a PC with 16 GB of RAM a card of 8 GB holds enough of the smaller file beside a desktop; beside a program that holds 3 GB, RAM has no room for what is left over.
    assert.deepStrictEqual([1.2e9, 3e9].map(others => { const f = fit(small, pc(8, { others }, 16)); return [f.fits, f.inCard, gb(f.moved)]; }), [[true, 32768, 5.33], [true, 0, 7.21]]);
    // The GPU in a processor has the driver's budget of the RAM, whose half has no room for more; a PC not read says nothing; a load that this PC has made changes nothing.
    assert.deepStrictEqual([says(large, pc(16.8e9 / GIB, { integrated: true })), fit(large, pc(0)).fits, fit(large, null).fits], [[true, 128, 0, 128, 128], null, null]);
    assert.deepStrictEqual(fitHere(large, pc(16), 0, { [`${word} 131072`]: { seconds: 8.7, blocks: 52, positions: 131072, when: 1 } }), fit(large, pc(16)));
    // The context of the settings, chosen for another file, is taken as far as this PC holds it, and the Models screen says that start's figures.
    assert.deepStrictEqual([[16, 262144, 32], [16, 1048576, 16], [16, 65536, 32], [12, 262144, 32], [4, 262144, 32], [16, 0, 32]].map(([card, ctx, ram]) => heldAt(large, pc(card, {}, ram), ctx)), [262144, 524288, 65536, 262144, 0, 0]);
    assert.deepStrictEqual([[16, 1048576], [4, 262144]].map(([card, ctx]) => { const f = fits(pc(card, {}, 16), ctx).byFile[large.id]; return [f.full, f.fits, f.short]; }), [[524288, true, 0], [32768, false, 2]]);
    // Without its draft model it leaves 1.8 GB more: 16 GB hold twice the context whole, and 12 GB all but 0.7 GB.
    const both = [[16, 262144], [12, 0]].map(([card, ctx]) => fit(large, pc(card), ctx));
    assert.deepStrictEqual(both.map(f => [asStarted(f, true), asStarted(f, false)].map(x => [x.wholeAt / 1024, x.slowsAt > 0, gb(x.moved)])), [[[128, true, 0], [256, false, 0]], [[0, false, 2.6], [0, false, 0.73]]]);
    // No RAM is locked for it, whatever is set for the others.
    assert.deepStrictEqual([ramVars(large, pc(16), 131072), ramVars(large, pc(16), 131072, { KEYHOLE_RAM_GB: "20" }), vramShort(large, pc(12), 32768), vramShort(large, pc(4), 32768)], [{}, {}, 0, 2]);

    // The picks: a card is led to the largest file that lies whole in its VRAM with room for a context of 65,536 beside it, one of 12 GB and less to the file with the least in RAM; the fastest
    // is the smallest of those with as little there, and beside them stands the larger one with the least in RAM. The uncensored copies have picks of their own. No other model's tag moves.
    const picked = (card, ram, others, kind = "muse-glimmer") => { const { begin, fastest, slower } = fits(pc(card, others && { others }, ram)).picks[kind]; return [begin, fastest, slower].map(id => id?.replace(/^Muse-Glimmer-1\.5-30B-(GSQ-RCO-|UD-|Uncensored-)?/, "") ?? "none").join(", "); };
    assert.deepStrictEqual([[32, 64], [24, 64], [20], [16], [12], [8], [6], [8, 16], [4], [16, 32, 5.5e9]].map(at => picked(...at)), ["Q8_0, IQ2_XS, none", "Q5_K_M, IQ2_XS, Q8_0", "INT4-Q4_K, IQ2_XS, Q5_K_M", "IQ3_XXS, IQ2_XS, INT4-Q4_K", "IQ2_XS, IQ2_XS, IQ3_XXS",
        "IQ2_XS, IQ2_XS, IQ3_XXS", "IQ2_XS, IQ2_XS, IQ3_XXS", "IQ2_XS, IQ2_XS, IQ3_XXS", "none, none, none", "IQ2_XS, IQ2_XS, IQ3_XXS"]);
    assert.deepStrictEqual([[24, 64], [16], [12]].map(([card, ram]) => picked(card, ram, undefined, "muse-glimmer-unc")), ["Q4_K_M, IQ2_M, none", "GSQ-RCO-IQ3_XXS, IQ2_M, Q4_K_M", "IQ2_M, IQ2_M, GSQ-RCO-IQ3_XXS"]);
    assert.deepStrictEqual([beginOf("muse-glimmer", pc(12)), beginOf("muse-glimmer", pc(12), 0, null, [large.id]), beginOf("muse-glimmer", null), fits(pc(16)).fastest], [small.id, large.id, null, "Qwen4-35B-A3B-UD-IQ4_XS"]);

    // After a load that found no room, in VRAM or in RAM: what would find it.
    const said = (words, card, context) => advice(words, { pc: pc(card), file: large, context }).says, ram = "This PC did not give the engine the RAM for what the graphics card has no room for at a context of 1,048,576. Choose a shorter context or a smaller file, or close programs that hold RAM, and start again.";
    for (const words of ["VRAM has no room for 1703936 bytes (src\\glimmer\\card.rs:47:29), after 10.0 s and 41 tries", "Error: the graphics card has 3.2 GB free: too little for this model, even with its matrices in RAM"]) {
        assert.match(said(words, 4, 32768), /takes 2 GB of VRAM more than this PC's card has\. It is too large for this card at any context/);
        assert.match(said(words, 16, 262144), /^The GPU ran out of memory\. Choose a shorter context, or close the programs that use the GPU/);
    }
    for (const words of ["allocating a host storage buffer: ERROR_OUT_OF_DEVICE_MEMORY", "Error: 18.8 GB of this model and its context lie in RAM, and the PC has no room for them"]) assert.strictEqual(said(words, 16, 1048576), ram);
}
