// Where Faster reading is left out again (settings.mjs, `faster`): it is on unless switched off, and it multiplies on the card's matrix units by kernels that a start without it never
// runs, Muse Glimmer's replies too. A card whose driver does not bear them ends the engine at its load, in its first long prompt or in its first reply. Such an engine is started again
// without it (app.mjs, cli/serve.mjs), so that a card nobody has tried yet runs its model all the same, only not as fast.
import { advice } from "./advice.mjs";

/** The engine's words where the scores behind a prompt are no numbers (engine/src/sampling.rs, `draw`): what the card computed is broken. */
const BROKEN = /no score of the next token is a number/;
/** The causes of an end (advice.mjs) that a start without it would meet as well. */
const OTHERS = ["file", "missing", "vulkan", "ram"];
/** A request's line of record in the engine's log, said behind its reply, with the tokens it read: so many at once go by those kernels, whatever the model. */
const READ = /^(?:msg_|chatcmpl-)\d+: \d+ prompt tokens, \d+ kept, (\d+) run in /, LONG = 1024;

/** Whether the start's variables `env` ask for it. */
export const asked = env => env?.KEYHOLE_READ16 === "1";
/** Whether one of the log's `lines` says that a long prompt was read and its reply written: with it asked for, it works on this card with this driver. */
export const proven = lines => lines.some(line => +(READ.exec(line)?.[1] ?? 0) >= LONG);
/** Whether an engine that ended by itself is started again without it: it was asked for, and its last `words` say that the card computed no numbers, or it had not `worked` here yet and
 *  they name no cause that a start without it would meet too. */
export const leftOut = ({ env, words, worked }) => asked(env) && (BROKEN.test(words) || (!worked && !OTHERS.includes(advice(words)?.cause)));
