// The Benchmark tab's "Other graphics cards": what other PCs gave for a file in the same test (app/cards.json, which docs/benchmarks.md is written from
// too), and the reference PC's own number of a file that has no list there (app/numbers.json).
import CARDS from "../cards.json" with { type: "json" };
import NUMBERS from "../numbers.json" with { type: "json" };

const GIB = 2 ** 30;
/** A graphics card's name without its maker's words, so that a table's "RX 7900 GRE" is a driver's "AMD Radeon RX 7900 GRE" but no "RX 7900 GRE" is an XTX. */
const bare = name => String(name).toLowerCase().replace(/\((tm|r)\)/g, " ").replace(/\b(amd|ati|nvidia|intel|radeon|geforce|graphics|gpu)\b/g, " ").replace(/\s+/g, " ").trim();
/** Whether a row is of a PC with this one's parts (app/pc.mjs): the card, the processor and the RAM, of which a system counts less than is built in. */
const same = (row, pc) => !!pc?.gpu && !!pc.cpu && bare(row.card) === bare(pc.gpu.name) && `${pc.cpu.name} `.includes(`${row.cpu} `) && Math.abs(pc.ram / GIB - row.ram) <= row.ram / 8;

/** The cards measured with the file of `word`, the fastest writer first, as { card, writes, reads }; `own` marks a PC with this one's parts, which this
 *  PC's own numbers take the place of. With `fast` (this PC reads with Faster reading) `reads` is with it where the card was measured so, and so is `writes` where the model's replies
 *  go faster with it; `plain` marks one that can read so and was measured without. A card whose writing was not measured as this PC writes is left out. None for a file that nobody's numbers
 *  are known of. */
export function cardsOf(word, pc, fast = false) {
    const reference = NUMBERS.files[word], rows = Object.entries(CARDS.cards).flatMap(([list, all]) => all.filter(row => (row.word ?? list) === word));
    if (!rows.length && reference) rows.push(Object.values(CARDS.cards).flat().find(row => row.reference));
    const known = row => (row.reference ? { ...row, writes: reference.writing, reads: reference.long, ...(reference.faster ? { faster: reference.faster.long, quick: reference.faster.writing } : { plain: true }) } : row);
    return rows.map(known).map(row => ({ card: row.card, writes: fast ? row.quick ?? row.writes : row.writes, reads: fast ? row.faster ?? row.reads : row.reads, ...(fast && row.plain && { plain: true }), ...(same(row, pc) && { own: true }) }))
        .filter(row => row.writes != null).sort((a, b) => b.writes - a.writes);
}
