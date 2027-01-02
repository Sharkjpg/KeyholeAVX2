// What the Keyhole app's screens say of each choice, from the records: every figure here is one that a
// record holds (named beside it), or a rule of the engine's own code.

/** The model a mode's word runs. */
export const MODEL = word => (/^qwen4-35b/.test(word) ? "Qwen4-35B-A3B" : /^qwen/.test(word) ? "Qwen3.8-Flash-Next" : /^nemochonk/.test(word) ? "NemoChonk-Nano-95B-A7B-Preview"
    : dense(word) ? "Muse-Glimmer-1.5-30B" : word);
/** Whether a start's model, by its word or its file's name, has no experts (Muse Glimmer): all of it lies in VRAM, and the page says nothing of
 *  experts, nor of what RAM and the drive hold of them. */
export const dense = word => /^muse-glimmer/i.test(word ?? "");
/** Whether a start's model, by its word or its file's name, has exact mode alone (NemoChonk-Nano, Muse Glimmer): the page then says nothing
 *  of picks stood in for, and lists no setting that such a start does not take. */
export const exactAlone = word => /^nemochonk/i.test(word ?? "") || dense(word);

/** The file of one's own that a start of `word` is of ("own:ID": app/models/own.mjs), or null. */
export const ownOf = (app, word) => (/^own:/.test(word ?? "") ? (app?.catalog ?? []).find(m => m.id === "own")?.files.find(f => f.id === word) ?? null : null);
/** The catalog's word that a start of `word` goes by in its settings, its efforts and whatever the screens say of its model: its own, or for a file of one's own its family's. */
export const goesBy = (app, word) => ownOf(app, word)?.like ?? word;
/** A file's name as the screens say it: a file of one's own has the one that it was given. */
export const nameOf = file => file?.name || file?.id || "";

/** A start's word as the catalog names it: its file, its mode, its model (the app's `modes`). */
export const startOf = (app, word) => app?.modes?.find(m => m.word === word) ?? null;
/** A start's file type, as the side bar names it: the catalog's name of the file after its model's
 *  (Qwen4-35B-A3B-UD-IQ4_XS: UD-IQ4_XS; Qwen3.8-Flash-Next-IQ4_NL: IQ4_NL). Empty without a start. */
export const typeOf = start => (start?.file && shortOf(start.model, start.file) !== start.file ? shortOf(start.model, start.file) : "");
/** A file's name without the words that its model's name begins with too: "UD-IQ4_XS" of Qwen4-35B-A3B-UD-IQ4_XS, and of a file of the uncensored models whose
 *  maker named it otherwise what sets it apart from the original. */
export function shortOf(model, id) {
    const [a, b] = [model, id].map(name => String(name ?? "").split("-"));
    let same = 0;
    while (same < a.length && same < b.length - 1 && a[same] === b[same]) same++;
    return b.slice(same).join("-");
}

/** The figures (app/fit/dense.mjs) of a start of a model without experts that has its draft model (`drafts`), or goes without it: its file is not here, or it is switched
 *  off. Those of another model as they are. */
export const asStarted = (f, drafts) => (f.bare && !drafts ? { ...f, ...f.bare } : f);
/** The GB of its blocks that lie in RAM: the engine counts them in GB of 1e9 bytes, the page in those of 2^30, as Task Manager does. */
export const blocksGb = load => ((load.movedGb * 1e9) / 2 ** 30).toFixed(1);
/** Where the blocks of a model without experts lie, by its load (app/engine/load.mjs): those in VRAM, and the rest in RAM or "". */
export const blocksOf = load => (load.moved ? [`${load.blocks - load.moved} of ${load.blocks} blocks in VRAM`, `, the other ${load.moved} in RAM (${blocksGb(load)} GB)`] : [`all ${load.blocks} blocks in VRAM`, ""]);
/** Whether a drafting head or a draft model is among what a start uses (`used`, ids of the catalog's extras). */
export const drafting = used => !!used?.some(id => /^(mtp|dflash)-/.test(id));

/** How many of a file's experts RAM of `bytes` holds whichever they are, by the catalog's `fit` of it: slots of one
 *  size (`slot`); or, where RAM keeps each expert at its own size (`own`, of a file with `sizes`: [bytes, layers] from
 *  the largest; a file with a packing under 4 bits started with KEYHOLE_RAM_ROOMS=1, engine/src/store.rs), the largest
 *  counted first and, past every expert, slots of the largest's size. */
export function ramHolds(fit, bytes, own) {
    if (!own || !fit.sizes) return Math.max(0, Math.floor(bytes / fit.slot));
    const per = fit.experts / fit.sizes.reduce((sum, [, layers]) => sum + layers, 0);
    let left = Math.max(0, bytes), count = 0;
    for (const [size, layers] of fit.sizes) {
        const n = Math.min(Math.floor(left / size), layers * per);
        [left, count] = [left - n * size, count + n];
        if (n < layers * per) return count;
    }
    return count + Math.floor(left / fit.slot);
}
/** The bytes of RAM that hold `n` of a file's experts whichever they are: what `ramHolds` counts, the other way. */
export function ramTakes(fit, n, own) {
    if (!own || !fit.sizes) return n * fit.slot;
    const per = fit.experts / fit.sizes.reduce((sum, [, layers]) => sum + layers, 0);
    let left = n, bytes = 0;
    for (const [size, layers] of fit.sizes) {
        const k = Math.min(left, layers * per);
        [left, bytes] = [left - k, bytes + k * size];
    }
    return bytes + left * fit.slot;
}

/** The bytes of RAM an expert of NemoChonk-Nano's file takes on average: of the model's own (`own`), and with its drafting head's
 *  among them (`all`). VRAM holds about as many experts of each layer, so RAM has as many of each too, and the engine's line
 *  at a load counts its room so ("room for 9018 in RAM", of IQ3_XXS in 21 GB). */
export function evenly(fit) {
    const own = fit.sizes ? fit.sizes.reduce((sum, [size, layers]) => sum + size * layers, 0) / fit.sizes.reduce((sum, [, layers]) => sum + layers, 0) : fit.slot;
    return { own, all: (own * fit.experts + fit.head.slot * fit.head.experts) / (fit.experts + fit.head.experts) };
}
/** How many experts RAM of `bytes` holds of such a file, as the engine's line says it. */
export const holdsEvenly = (fit, bytes) => Math.max(0, Math.floor(bytes / evenly(fit).all));
/** What `gb` GB of RAM hold of a file's experts at a start, by the catalog's `fit` of it and this PC's reckoning `f` (app/fit.mjs): `holds`, how many, beside the old positions' keys
 *  and values, which past 131,072 take `pool` GB of it first; and `own`, whether each is kept at its own size, as a file whose layers' experts differ is started where whole slots
 *  do not hold those that VRAM lacks. */
export function inRam(fit, f, gb) {
    const bytes = (gb - (f.pool ?? 0)) * 1e9, own = !!fit.sizes && f.lacks != null && (!!f.atOnce || ramHolds(fit, bytes, false) < f.lacks);
    return { own, holds: f.atOnce ? holdsEvenly(fit, bytes) : ramHolds(fit, bytes, own) };
}

/** All the experts there are: Flash-Next's 48 layers of 512 (docs/architecture.md). The SSD holds every one. */
export const EXPERTS = 48 * 512;
/** The experts in all of the model whose file the log names, where the catalog has no start's word for it. */
export const expertsOf = model => (/^Qwen4-35B/.test(model ?? "") ? 40 * 256 : /^NemoChonk/.test(model ?? "") ? 28 * 512 : EXPERTS);

/** The modes that the records have a speed of (docs/modes.md): a name; the speed in a session, which the Engine screen and the side bar say until this session has its own; and, of another
 *  model on Flash-Next's architecture, the experts it has (40 layers of 256). */
export const MODES = {
    qwen: { name: "Never waiting", tps: "about 54 tok/s" }, // a Claude Code session with the head, 2026-12-04 (docs/benchmarks.md)
    "qwen-exact": { name: "Exact", tps: "about 23 tok/s" },
    "qwen-q8": { name: "8-bit file", tps: "about 8 tok/s" }, // results/files.md
    "qwen4-35b-q4": { name: "Exact, 4-bit experts", tps: "about 116 tok/s", experts: 40 * 256 }, // a session in the app, 2026-12-04: 20 requests, 31,096 tokens (results/writing.md)
    "qwen4-35b-unc": { name: "Exact, 4-bit experts, uncensored", tps: "138 to 140 tok/s on a code reply", experts: 40 * 256 },
    "qwen4-35b-exact": { name: "Exact", tps: "67 to 76 tok/s", experts: 40 * 256 }, // two sessions in the app with the head, 2026-12-04 (results/writing.md)
    "qwen4-35b": { name: "Never waiting", tps: "73 to 77 tok/s on a code reply", experts: 40 * 256 },
};

/** Every word for an effort that the app and the clients' APIs know. A model has three or four of its own (`efforts`). */
export const EFFORTS = ["low", "medium", "high", "xhigh", "max"];
/** The efforts that a model's makers gave it, in the order the start screen offers them, by a start's word or the model's name:
 *  its template tells it how hard to think, in these words alone (docs/modes.md, "Effort"). None of them caps the
 *  thinking, which the engine lets run up to half of the reply's room. */
export const efforts = model => (dense(model) ? ["low", "medium", "high", "xhigh"] : exactAlone(model) ? ["low", "high", "max"] : /^qwen(?!4)/i.test(model ?? "") ? ["low", "medium", "xhigh"] : ["low", "high", "xhigh"]);
/** The model's own effort that any effort's word means to it, as the engine takes the word (engine/src/qwen/template.rs,
 *  engine/src/mistral/template.rs, engine/src/muse/template.rs). The settings keep the word that was chosen, whichever model it was chosen for.
 *  `chosen`: the start or model it was chosen for ("": none was chosen, and the word is the settings' default). Muse Glimmer has a medium of its own beside high, its makers' default: the word
 *  medium means that one only where it was chosen for this model, and high otherwise, as it means the middle one of the other models' three. */
export const effortOf = (model, word, chosen = model) => {
    if (dense(model)) return word === "medium" && !dense(chosen) ? "high" : efforts(model).includes(word) ? word : "xhigh";
    const [low, middle, top] = efforts(model);
    return { [low]: low, [middle]: middle, [top]: top }[word] ?? { low, medium: middle }[word] ?? top;
};

/** The room the app gives a reply, in tokens (app/host): a quarter of the context; at a model's highest effort at least 65,536
 *  tokens, so that it may think longer; and never more than half of the context, so that a reply that long
 *  still fits beside a summary after a compaction. */
export const reply = (context, effort) => Math.min(Math.max(context >> 2, effort === "xhigh" || effort === "max" ? 65536 : 0), context >> 1);

/** An effort as one short line: how long a reply may think, half of its room, where the engine closes the thinking; or what the setting "Thinking cap" has in its place (`cap`; 0: none, so
 *  as long as the reply may be). */
export const effort = (e, context, cap = null) => `Thinking up to ${(cap == null ? reply(context, e) / 2 : Math.min(cap || Infinity, reply(context, e))).toLocaleString("en-US")} tokens`
    + ({ low: ": fastest", xhigh: ": slowest", max: ": slowest" }[e] ?? "");

/** What another effort costs a chat of `used` tokens, in a sentence: every model's prompt begins with its effort, so the engine reads all of the chat again, once, here at `rate` tokens a second. "" for a short one. */
export const readsAgain = (used, rate) => (used < 4000 ? "" : `The model reads this chat of ${Math.round(used).toLocaleString("en-US")} tokens again first${rate > 0 ? `, in about ${Math.max(1, Math.round(used / rate))} s` : ""}.`);

/** A context's longest reply at an effort (`reply`); a larger context costs speed only as it fills (docs/modes.md): by
 *  Qwen3.8-Flash-Next's default mode's measure, or a mode of another model's own. */
export const context = (n, e, mode) => {
    return `Replies up to ${reply(n, e).toLocaleString("en-US")} tokens` // no speed here: the Start page gives none (the Engine screen shows this PC's)
        + (n > 131072 && !exactAlone(mode) ? "; the attention's keys and values in 16 bits, to fit VRAM: a little further from exact" : "")
        + (n > 262144 && !exactAlone(mode) ? "; the old ones in RAM, 9 GB of the RAM for experts" : "");
};

/** The release that a file of the catalog says beside its name (unsloth's v3.5), or "": not where the one on this PC is an earlier one. */
export const release = (file, item) => (item?.older ? "" : file?.version ?? "");

/** Whether a model file or extra (the host's list, app/models/download.mjs) has a download or a check under way, and
 *  how far it is: the share done, 0 to 1. The Models screen's line and its tab's mark, and the top bar's mark. */
export const busy = item => ["starting", "downloading", "checking"].includes(item?.job?.state);
export const jobShare = item => (item?.job?.state === "checking" ? item.job.got / Math.max(item.job.of, 1) : item?.job?.state === "downloading" ? (item.got - item.part + item.job.got) / Math.max(item.size, 1) : 0);
