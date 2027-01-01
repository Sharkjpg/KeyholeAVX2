// "Measure this PC" (app/bench.mjs) of a model without experts, Muse Glimmer: its verdict and the report's lines of where the time goes, as verdict.mjs and where.mjs
// have them for the others. The GPU computes all of such a model. The blocks that its memory has no room for lie in RAM, where the GPU reads them for every token,
// and each costs every pass its time: then they are the limit, and what gets them into VRAM is the change.
import { RULES, headline, one, saying } from "./verdict.mjs";

const GB = 1e9, GIB = 2 ** 30;
const two = n => n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

/** How many of its blocks a load has in VRAM (`load`: app/engine/load.mjs), or null for a model with experts. */
export const blocksIn = load => (load?.blocks ? load.blocks - (load.moved ?? 0) : null);

/** The verdict: `got` its numbers, `ref` the reference PC's or null, `load` the reply's load, `others` the bytes of VRAM that other programs held before it (null where
 *  not read), `headless` where it was written without its draft model ({ change }, as verdict.mjs has it), and `instead`: the file of the model picked for this PC where
 *  that is another and has less in RAM. The change is the first that the numbers back: other programs' VRAM where it has room for every block that lies in RAM, that
 *  file, or other programs' VRAM for some of them. `limit`: "head", "ram" or "gpu". */
export function verdictWhole({ got = {}, ref = null, load = null, others = null, headless = null, instead = null }) {
    const say = saying(headline(got, ref)), moved = load?.moved ?? 0;
    if (headless) return say("head", "The main limit: no draft model, so each pass of the GPU writes one token.", headless.change);
    if (!load?.blocks) return say(null, "");
    if (!moved) return say("gpu", "The main limit: the GPU itself, with the whole model in its memory.");
    const words = `The main limit: ${moved} of the model's ${load.blocks} blocks lie in RAM, where the GPU reads them for every token.`;
    const more = others != null && others / GB >= RULES.others ? Math.min(moved, Math.floor(others / (load.movedGb * GB / moved))) : 0;
    if (instead && more < moved) return say("ram", words, `${instead}, the file that the Models page picks for this PC, has less there.`);
    return say("ram", words, more ? `Other programs hold ${one(others / GB)} GB of the GPU's memory: closing them lets ${more < moved ? `about ${more} of these` : "these"} into VRAM.` : null);
}

/** The report's lines: a written pass in its parts, where the model lay beside other programs, and the verdict (`verdict`). `write`: what the first run printed
 *  (lines.mjs, `detail`), `drafts` its passes, `card` the GPU's bytes, `others` as above. */
export function whereWhole({ write = null, drafts = null, others = null, card = null, verdict = "" }) {
    const p = write?.written?.pass, load = write?.load, moved = load?.moved ?? 0;
    return [p && `Writing, ms a pass: ${two(p.all)}, of it the drafts ${two(p.drafts)}, the model ${two(p.model)}, the choice of tokens ${two(p.sampling)}${drafts ? `; ${drafts.passes.toLocaleString("en-US")} passes` : ""}.`,
        load?.blocks && `The GPU's memory${card ? ` (${Math.round(card / GIB)} GB)` : ""}: ${moved ? `${load.blocks - moved} of the model's ${load.blocks} blocks, the other ${moved} in RAM (${one(load.movedGb)} GB)` : `all ${load.blocks} blocks of the model`}; `
            + `${others != null ? `other programs held ${one(others / GB)} GB before the runs` : "other programs' use not read"}.`,
        verdict && `As the app reads these: ${verdict}`].filter(Boolean);
}
