// What "Measure this PC" (app/bench.mjs) gives each model to read and write, and which of the catalog's files it measures. One test for every model, of as many
// tokens for each (`TOKENS`), so that every PC's numbers of a file are of the same work: a prompt with a file of code and the code written behind it, a tool's
// result read in pieces, and a long read. Qwen4-35B-A3B's texts are the README's. NemoChonk-Nano's are the same article and the same documents in its own tokens
// (`engine tokens MODEL @TEXT OUT.bin`), each behind the mark its texts begin with (`<s>`). Its prompt is the same file of code in a question, in the model's chat
// format and with a short thought begun: write a Python program that plays such a cache through, so large a one that no file of the model is done with it in
// as many tokens. The reply is drawn as the app has it draw (the makers' temperature and `min_p`, with one seed). Behind the bare file, with the likeliest
// token every time, two of the model's files wrote most of it again, by drafts copied from the context: three tokens a pass, where this reply has 2.2 to 2.4.
// Muse Glimmer's texts are the same article, documents and file of code in its own tokens, the code in a question of its chat format, and its reply is drawn as the app has it draw.
import { STARTS } from "../models/catalog.mjs";

/** The tokens of each part: the prompt with the code, the reply written behind it, the tool's result and the long read. */
export const TOKENS = { code: 1354, written: 3000, tool: 1200, long: 16384 };
const at = name => `engine/fixtures/${name}`;
/** `code`: the prompt whose reply is written, `tool`: the article read 300 tokens at a time, `long`: the long read; `draw`: how the reply is drawn (none: the
 *  likeliest token every time); `layers` and `experts`: all of the model's, or `blocks` of one without experts; `edition`: which form of this model's test it is, where it was another before: a result that was
 *  kept of another does not compare (history.mjs). NemoChonk-Nano's wrote 1,500 tokens of another answer until release 0.1.29. `fastEdition`: the same of a result
 *  with Faster reading, whose reply was written behind a prompt read in 16 bits until release 0.1.32. */
const QWEN4 = { code: at("qwen-code-prompt.bin"), tool: at("qwen4-35b-wiki-1200.bin"), long: at("qwen-long-16k.bin"), draw: [], layers: 40, experts: 40 * 256, fastEdition: 2 };
const NEMO = { code: at("nemo-code-prompt.bin"), tool: at("nemo-wiki-1200.bin"), long: at("nemo-long-16k.bin"), draw: ["--temperature", "1", "--min-p", "0.005", "--seed", "1"], layers: 28, experts: 28 * 512, nemo: true, edition: 2 };
const MUSE = { code: at("glimmer-code-prompt.bin"), tool: at("glimmer-wiki-1200.bin"), long: at("glimmer-long-16k.bin"), draw: ["--temperature", "1", "--seed", "1"], blocks: 52 };
/** The texts for a start's word; for a file of one's own the word that its family goes by (app/settings.mjs, `goesBy`). */
export const testOf = word => ({ nemo: NEMO, muse: MUSE })[STARTS.find(s => s.word === word)?.file.kind] ?? QWEN4;

/** The starts that can be measured: the files of Qwen4-35B-A3B's own weights in exact mode (unsloth's, the one made here, ISTA-DASLab's GSQ-RCO builds),
 *  NemoChonk-Nano's and Muse Glimmer's, those of the words `first`, which have a reference, before the others. */
export const measured = first => [...first, ...STARTS.filter(s => ["qwen4-35b", "qwen4-35b-gsq", "nemochonk", "muse-glimmer"].includes(s.file.model) && s.mode.name === "Exact").map(s => s.word)]
    .filter((w, i, all) => all.indexOf(w) === i).map(w => STARTS.find(s => s.word === w)).filter(Boolean);
