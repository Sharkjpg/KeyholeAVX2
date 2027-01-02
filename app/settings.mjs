// The Keyhole app's settings: one file in the per-user data folder, written whole under another name, flushed and
// then renamed, as conversations are, so that none is left half. A value is data: each setting has a check that
// takes it or refuses it (it is never mended into something else), and what reaches the engine reaches it as one
// argument or one variable of a process the app starts, never as text in a command line.
import fs from "node:fs";
import path from "node:path";
import { newKey } from "./engine/lan.mjs";
import { FAMILIES, likeOf, longestOf } from "./engine/modes.mjs";
import { KNOWN, STARTS, longest } from "./models/catalog.mjs";
import { dense, ramMost } from "./fit.mjs";
import os from "node:os";

/** The contexts a start may ask for (`--ctx`); past 131,072 not Flash-Next's (`contexts`), and past 524,288 Muse Glimmer's alone. */
export const CONTEXTS = [32768, 49152, 65536, 98304, 131072, 262144, 524288, 1048576];
/** The longest context of a mode, by its word; for a file of one's own, by its family. */
const most = (mode, family) => {
    if (isOwn(mode)) return longestOf(family);
    const start = STARTS.find(s => s.word === mode);
    return start ? longest(start.file, start.mode) : 131072;
};
/** The contexts of a mode, up to its longest; for a file of one's own, by its family. */
export const contexts = (mode, family = "") => CONTEXTS.filter(n => n <= most(mode, family));
/** A context of 0 is "auto": the longest this PC and the chosen file allow (app/fit.mjs), reckoned at the start. */
export const AUTO = 0;
const refuse = words => Object.assign(new Error(words), { status: 400 });
const one = (values, what) => v => { if (!values.includes(v)) throw refuse(`${what} is one of ${values.join(", ")}`); return v; };
const yes = what => v => { if (typeof v !== "boolean") throw refuse(`${what} is true or false`); return v; };
/** A folder that is there, by its whole path as the system writes it. */
export function folder(v) {
    if (typeof v !== "string" || !v || v.length > 1000 || !path.isAbsolute(v) || /[\0\r\n]/.test(v)) throw refuse("a folder is given by its whole path");
    let real;
    try { real = fs.realpathSync.native(v); } catch { throw refuse("there is no such folder"); }
    if (!fs.statSync(real).isDirectory()) throw refuse("that is a file, not a folder");
    return real;
}
/** A file that is there, by its whole path as the system writes it. */
export function file(v) {
    if (typeof v !== "string" || !v || v.length > 1000 || !path.isAbsolute(v) || /[\0\r\n]/.test(v)) throw refuse("a file is given by its whole path");
    let real;
    try { real = fs.realpathSync.native(v); } catch { throw refuse("there is no such file"); }
    if (!fs.statSync(real).isFile()) throw refuse("that is a folder, not a file");
    // A link keeps its own name: Hugging Face's cache names the file behind one by its SHA-256, and the engine finds the
    // other parts of a split model by the first one's name.
    return fs.lstatSync(v).isSymbolicLink() ? path.join(fs.realpathSync.native(path.dirname(v)), path.basename(v)) : real;
}

/** The mode of a start of a file of one's own, as the settings keep it: `ownId` says which (`own`). Everywhere else such a start has a word of its own,
 *  "own:" and the file's id (`ownWord`), as each start of the catalog has one. */
export const OWN = "own", OWN_PREFIX = `${OWN}:`;
export const ownWord = p => `${OWN_PREFIX}${p.id}`;
export const isOwn = word => word === OWN || String(word ?? "").startsWith(OWN_PREFIX);
/** The word of the start that the settings `s` hold. */
export const startWord = s => (s.mode === OWN ? `${OWN_PREFIX}${s.ownId}` : s.mode);
/** The catalog's word whose settings, switches and efforts a start of `word` takes: its own, or for a file of one's own the one that its family goes by. */
export const goesBy = (word, family) => (isOwn(word) ? likeOf(family) : word);
/** At most this many files of one's own are kept. */
export const OWN_MOST = 16;
/** A file a profile of one's own names, by `what` it is: there, by its whole path (`there`), or by its form alone
 *  (`there` false: as the settings' file is read, so that a profile whose drive is not plugged in stays kept). */
function named(v, what, there) {
    if (!there) {
        if (typeof v !== "string" || !v || v.length > 1000 || !path.isAbsolute(v) || /[\0\r\n]/.test(v)) throw refuse(`${what}: a file is given by its whole path`);
        return v;
    }
    try { return file(v); } catch (e) { throw refuse(`${what}: ${e.message}`); }
}
/** The files of a model of one's own (the model's GGUF file, its first part where it is split; the n-gram table's
 *  file, or ""; the drafting head: "default", "off" or "custom" with its file; the vision file, "" for the one that the engine finds, or "off"), each
 *  checked as `named` checks it. What `keyhole-engine inspect` is asked about, and what a start gives the engine. */
export function ownFiles(v, there = true) {
    if (typeof v !== "object" || v === null || Array.isArray(v)) throw refuse("a model of one's own is given as its names and files");
    const maybe = (x, what) => (x == null || x === "" ? "" : named(x, what, there));
    const mtp = one(["default", "off", "custom"], "the drafting head")(v.mtp ?? "default");
    return { model: named(v.model, "the model's file", there), ple: maybe(v.ple, "the n-gram table's file"), mtp, mtpFile: mtp === "custom" ? named(v.mtpFile, "the drafting head's file", there) : "", vision: v.vision === "off" ? "off" : maybe(v.vision, "the vision file") };
}
/** A model of one's own as the settings keep it: an id (small letters, digits and -), a name (the model's id the server
 *  gives, `--name`: letters, digits and . _ -), its files (`ownFiles`) and the family its last check found, or "". */
function profile(v, there = true) {
    const files = ownFiles(v, there), id = v.id, name = v.name;
    if (typeof id !== "string" || !/^[a-z0-9][a-z0-9-]{0,31}$/.test(id)) throw refuse("a model of one's own has an id of small letters, digits and - only, up to 32");
    if (typeof name !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(name)) throw refuse("a model of one's own is named with letters, digits and . _ - only, up to 64");
    const family = v.family == null || v.family === "" ? "" : one(Object.keys(FAMILIES), "a model's family")(v.family);
    return { id, name, ...files, family };
}
/** The models of one's own: a list of OWN_MOST at most, each id and each name once. A profile the same as one `kept`
 *  (the settings held now) is checked by its form alone, so that a change to another is not refused for a drive that is
 *  not plugged in. */
function profiles(v, kept = []) {
    if (!Array.isArray(v) || v.length > OWN_MOST) throw refuse(`models of one's own are a list of ${OWN_MOST} at most`);
    const list = v.map(p => { const form = profile(p, false); return kept.some(k => JSON.stringify(k) === JSON.stringify(form)) ? form : profile(p); });
    for (const key of ["id", "name"]) if (new Set(list.map(p => p[key].toLowerCase())).size !== list.length) throw refuse(`two models of one's own have the same ${key}`);
    return list;
}

/** The names of the changes made once to an earlier version's settings (the setting `fixed`). */
export const FIXES = ["figures"];
/** The plain settings: what the start screen asks for, and the look. `mode` is also checked against the words
 *  chat.sh knows, where it is used. */
export const PLAIN = {
    // Qwen4-35B-A3B in unsloth's UD-IQ4_XS, exact: the fastest file, whose experts fit 32 GB of RAM and a 16 GB card.
    // A mode kept in the settings stays theirs; a mode whose file is not on this PC gives way on the Start page.
    mode: { default: "qwen4-35b-iq4xs", check: v => { if (typeof v !== "string" || !/^[a-z0-9-]{1,32}$/.test(v)) throw refuse("a mode is one of the launch script's words"); return v; } },
    effort: { default: "medium", check: one(["low", "medium", "high", "xhigh", "max"], "the effort") },
    // The start that the effort was chosen for, by its word: a model that has a medium of its own is started with it only where it was chosen for
    // that model, since medium is also the effort of a person who chose none (web/figures.js, `effortOf`).
    effortFor: { default: "", check: v => { if (typeof v !== "string" || !/^[a-z0-9-]{0,32}$/.test(v)) throw refuse("the start an effort was chosen for is one of the launch script's words"); return v; } },
    context: { default: AUTO, check: one([AUTO, ...CONTEXTS], "the context") },
    folder: { default: "", check: v => (v === "" ? v : folder(v)) },
    look: { default: "dark", check: one(["dark", "light", "system"], "the look") }, // Graphite, the app's own look, is dark
    asks: { default: true, check: yes("whether the model asks first") },
    // Whether the app asks GitHub for Keyhole's latest release, once at each launch (host/updates.mjs).
    updates: { default: true, check: yes("whether the app looks for a newer release") },
    // The key that other devices' programs send (the setting `lan`): made the first time it is needed, and anew at a patch of
    // null (`store`). Kept while `lan` is off, so that the devices set up with it work again once it is on.
    lanKey: { default: "", check: v => { if (typeof v !== "string" || !(v === "" || /^[A-Za-z0-9_-]{16,200}$/.test(v))) throw refuse("the key for other devices is 16 to 200 letters, digits, - and _"); return v; } },
    // The MCP servers switched on, whose tools the model may call (app/mcp/config.mjs), by their names in the app's own
    // list or Claude Code's configuration. Only the names' form is checked here: whether each is there and can start is
    // said where it is switched on.
    mcp: { default: [], check: v => {
        if (!Array.isArray(v) || v.length > 64 || v.some(n => typeof n !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(n)) || new Set(v).size !== v.length)
            throw refuse("the MCP servers switched on are a list of 64 names at most, each once, of letters, digits, _ and - only");
        return v;
    } },
    // The MCP servers' tools that are never asked about, by "SERVER/TOOL": the person's answer "always" to a call of one.
    mcpAlways: { default: [], check: v => {
        if (!Array.isArray(v) || v.length > 1024 || v.some(k => typeof k !== "string" || !/^[A-Za-z0-9_-]{1,64}\/[^\n]{1,256}$/.test(k)) || new Set(v).size !== v.length)
            throw refuse("the MCP tools always allowed are a list of SERVER/TOOL, each once");
        return v;
    } },
    // The models of one's own (`profile`), and the one a start of the mode `own` runs, by its id ("": none chosen).
    own: { default: [], check: profiles },
    ownId: { default: "", check: v => { if (typeof v !== "string" || !(v === "" || /^[a-z0-9][a-z0-9-]{0,31}$/.test(v))) throw refuse("a model of one's own is chosen by its id"); return v; } },
    // The changes made once to the settings an earlier version left, by name (`FIXES`), so that each is made once only:
    // "figures", the context and the RAM that the first open settled from Flash-Next's file (app/fit.mjs, `earlierFigures`).
    fixed: { default: [], check: v => {
        if (!Array.isArray(v) || v.some(n => !FIXES.includes(n)) || new Set(v).size !== v.length) throw refuse(`the changes made once are a list of ${FIXES.join(", ")}, each once`);
        return v;
    } },
};
/** The launch scripts' words that a setting reaches, where not every word's engine takes it (chat.sh's words, `bash chat.sh
 *  models`): the note the screens show beside the setting, and the rule `launch` follows. A setting or a further switch
 *  with `only` is given to a start of one of these words and to no other, and stays as it was set for them. Given to
 *  another, the engine would stop at its load (a LoRA adapter is made for one model's tensors: `lora` for Flash-Next's,
 *  `lora35` for Qwen4-35B-A3B's), or nothing would read it (the words with a head have it on unless it is switched off,
 *  the exact ones by one switch and the never-waiting ones by another). `never`: a group of never-waiting words alone. `says` empty: a group
 *  of every model but one, which has nothing that such a setting could set; the screens do not name it. */
// The words by the catalog (app/models/catalog.mjs), each group named by the families it is of, so that a family that no
// group names is given none of these: Flash-Next's, Qwen4-35B-A3B's (its uncensored copy's too), their exact modes, those
// with a head (the 8-bit Flash-Next file has none), the never-waiting ones and those of them with the head's switch.
// NemoChonk-Nano, in exact mode alone, has its own drafting head, whose drafts a pass are not chosen, and its own vision file; it
// sheds nothing: beside the settings that are every start's, which have no `only`, it takes the switches of these two and those of
// every exact mode (`exact`: conversations parked in RAM and kept on the drive).
// Muse Glimmer has no experts, so no RAM or VRAM to give them (`experts`). It takes what every exact mode does, and has the drafting head's
// switch, for its draft model.
const wordsOf = test => KNOWN.filter(test).map(s => s.word);
// A file of one's own takes what the start that its family goes by takes (`goesBy`), but for a LoRA adapter.
const FLASH = wordsOf(s => s.file.kind.startsWith("flash")), Q35 = wordsOf(s => s.file.kind.startsWith("q35")), QWEN = [...FLASH, ...Q35];
const EXACT = wordsOf(s => s.mode.name === "Exact" && QWEN.includes(s.word));
export const ONLY = {
    flash: { says: "Qwen3.8-Flash-Next only.", words: FLASH },
    q35: { says: "Qwen4-35B-A3B only.", words: Q35 },
    served: { says: "Qwen3.8-Flash-Next and Qwen4-35B-A3B only.", words: QWEN },
    experts: { says: "", words: wordsOf(s => !dense(s.file)) },
    exact: { says: "The exact modes only.", words: wordsOf(s => s.mode.name === "Exact") },
    head: { says: "The exact modes of Qwen3.8-Flash-Next and Qwen4-35B-A3B only.", words: EXACT.filter(word => word !== "qwen-q8") },
    drafts: { says: "The exact modes only.", words: [...EXACT.filter(word => word !== "qwen-q8"), ...wordsOf(s => s.file.kind === "nemo" || dense(s.file))] },
    quick: { says: "Qwen4-35B-A3B's exact modes, NemoChonk-Nano and Muse Glimmer only.", words: wordsOf(s => (s.file.kind.startsWith("q35") || s.file.kind === "nemo" || dense(s.file)) && s.mode.name === "Exact") },
    whole: { says: "Muse Glimmer only.", words: wordsOf(s => dense(s.file)) },
    qwen: { says: "qwen and qwen4-35b only.", never: true, words: wordsOf(s => s.mode.name === "Never waiting") },
    never: { says: "The never-waiting modes of Qwen3.8-Flash-Next and Qwen4-35B-A3B only.", never: true, words: wordsOf(s => s.mode.name === "Never waiting") },
};
/** Whether a start of `word` takes what `only` limits (no `only`, or no word: every start does). */
export const takes = (only, word) => !only || !word || only.words.includes(word);

const whole = (low, high, what) => v => { if (!Number.isInteger(v) || v < low || v > high) throw refuse(`${what} is a whole number from ${low} to ${high}`); return v; };
const between = (low, high, step, what) => v => { if (typeof v !== "number" || !Number.isFinite(v) || v < low || v > high || Math.abs(v / step - Math.round(v / step)) > 1e-9) throw refuse(`${what} is a number from ${low} to ${high}, in steps of ${step}`); return v; };

/** The further switches: variables of the engine's process that the scripts and the engine read and that have no
 *  control of their own here. Only these names are taken, and a value of plain characters only: nothing of the
 *  system's (PATH, NODE_OPTIONS, a loader's variables) and nothing the controls above set. */
export const SWITCHES = [
    { name: "KEYHOLE_KV16", only: ONLY.flash, says: "1: the attention's keys and values in 16 bits: half the bytes a position, a little further from exact" },
    { name: "KEYHOLE_KVRAM", only: ONLY.q35, says: "0: every position's keys and values in VRAM; 1: past a cache of 81,920 positions the old ones in RAM, exact (Qwen4-35B-A3B's exact modes have it past a context of 131,072)" },
    { name: "KEYHOLE_HEAD_ROOM", only: ONLY.q35, says: "1: the drafting head's keys and values share their buffers with a few layers' experts, which leave as the context fills them: some 180 more experts in VRAM early in a context, none at a full one; exact" },
    { name: "KEYHOLE_HEAD_SEEN", only: ONLY.q35, says: "0: the drafting head's list as before, the vocabulary's first 65,536 tokens alone; N: its first 32,768 and up to N tokens the context holds (the exact starts of the files in 4 to 6 bits have 4096 unless set); the same text" },
    { name: "KEYHOLE_KQ_SHAPE", only: ONLY.q35, says: "the VRAM experts' kernels of unsloth's files, to compare them: 0: as built; 1: with fewer threads a row; two shapes, as 32x4/gather+16x2: with each input read once for several rows; unless this is set the engine chooses by card and file; the same text" },
    { name: "KEYHOLE_MMA_FLOATS", only: ONLY.q35, says: "1: most of a long prompt's work leaves the matrix units of an AMD card for its shader cores; the RX 7000 and RX 9000 cards do so by themselves, and no other card has been measured: compare Measure this PC with it and without; 0: that work stays on the units; as exact, with other last bits" },
    { name: "KEYHOLE_TURN", only: ONLY.q35, says: "0: the linear attention's input matrices in Q5_K (UD-IQ4_XS has them) lie in the GPU's memory in the file's order; 1: in the order its shader cores read them, as the RX 7000 and RX 9000 cards have them, on a card without matrix units or beside KEYHOLE_MMA_FLOATS=1; the same text" },
    { name: "KEYHOLE_SHARED", only: ONLY.q35, says: "1: a long prompt's products decode each weight once for 64 tokens of the prompt, where they did for 16, as the RX 7700 XT to 7900 XTX have them, on another AMD card (an RX 9000, not measured: compare Measure this PC with it and without); 0: as before; the same text" },
    { name: "KEYHOLE_ATTEND16", only: ONLY.q35, says: "1: past a context of 131,072 a long prompt's attention takes the kernel the RX 7700 XT to 7900 XTX have by themselves on Windows, on another card or on Linux (not measured: compare a long read with it and without); 0: the one before; as exact" },
    { name: "KEYHOLE_RAW_RUNS", only: ONLY.served, says: "0: the commands of a written token, and of NemoChonk-Nano's prompts, reach the graphics driver through wgpu, which checks each of them again, as the engine did before: for a driver that freezes or resets while a reply is written or a prompt read; a little slower, the same text" },
    { name: "KEYHOLE_WRITTEN", only: ONLY.served, says: "0: a prompt's batch trades experts between RAM and VRAM by its own counts alone, as the engine did before" },
    { name: "KEYHOLE_SHED_PIN", only: ONLY.served, says: "0: a shed keeps no checkpoint at its edge (for measuring what the checkpoint saves)" },
    { name: "KEYHOLE_PARK", only: ONLY.exact, says: "0: no conversation parked; N: up to N other conversations kept in RAM while one is served (the exact modes have 2), each put back when it comes again, so that a program that sends requests of its own between a conversation's turns (VS Code's, Claude Code's) does not make the engine read the conversation again; the same bits. Not with a shed (results/long-context.md)" },
    { name: "KEYHOLE_SAMPLING", says: "model (set by the app): every request is drawn at the model's own temperature, top_p and top_k, whatever the program that sends it asks; request: as it asks. VS Code's Copilot asks for nearly the most likely token at every step, which makes the model repeat itself without end (docs/other-tools.md)" },
    { name: "KEYHOLE_SSD_LOG", only: ONLY.experts, says: "a file: every expert read from the SSD is written to it, for ssdprobe/ssdlog.py" },
];
const PLAINLY = /^[A-Za-z0-9._:+\\/-]{1,200}$/;
function switches(v) {
    if (!Array.isArray(v) || v.length > SWITCHES.length) throw refuse("further switches are a list of names and values");
    return v.map(sw => {
        const name = String(sw?.name ?? ""), value = String(sw?.value ?? "");
        if (!SWITCHES.some(known => known.name === name)) throw refuse(`${name.slice(0, 40) || "a switch"} is not one the scripts or the engine know: ${SWITCHES.map(known => known.name).join(", ")}`);
        if (!PLAINLY.test(value)) throw refuse(`the value of ${name} is letters, digits and . _ : + / \\ - only, up to 200`);
        return { name, value };
    }).filter((sw, i, all) => all.findIndex(other => other.name === sw.name) === i);
}

/** The advanced settings, each with what it does, its default, its range and whether the engine must start again for
 *  it. Each one reaches the engine today, through the launch scripts (`launch`), at a start of the words its `only`
 *  names (ONLY). A default of null is the scripts' own choice, which `by` says. `saysAlone` is said in place of `says` for a
 *  file of exact mode alone (NemoChonk-Nano's), whose experts and speeds are others, and `saysWhole` for one of a model without experts. */
/** The most RAM a start may lock on this PC, in GB (fit.mjs, `ramMost`): 28 on a 32 GB PC. */
const RAM_MOST = ramMost(os.totalmem());
/** What `saved` says, with how long a chat took to come back where that was measured (`took`), and of the models that can shed (`sheds`) that it is not for both. */
const readySays = (took, sheds) => `What the model has read of a chat is kept on the drive, so that a long chat you open again goes on at once instead of being read again. ${took}, with the same replies. It is written when you go to another chat, after two minutes without a message and as Keyhole closes; short chats, which are read in a few seconds, are not. It is as private as the chats themselves, and beside them. Off: what was kept is deleted, and your chats stay. ${sheds ? "Not while stale steps leave (Making room). " : ""}Taken at once.`;

export const ADVANCED = {
    // What the model has read of a chat, kept on the drive (engine/saved.mjs). The engine that runs takes both at once.
    saved: { group: "Chat", label: "Keep long chats ready", kind: "bool", default: false, only: ONLY.exact, check: yes("whether long chats are kept ready"),
        says: readySays("A chat of 125,000 tokens came back in 1 second where reading it took 62", true), saysAlone: readySays("A chat of 13,000 tokens came back in an eighth of a second where reading it took 32 seconds"),
        saysWhole: readySays("A chat of 13,000 tokens came back in a tenth of a second where reading it took 36 seconds") },
    // Long prompts rounded on the way: to 16 bits on the card's matrix units (engine/src/mma/rounded.rs), or Muse Glimmer's to 8 on a card without them (slabs/coarse.rs); and with them
    // Muse Glimmer's replies to 16, where the card's units do it (slabs/own.rs). On unless it is switched off. Up to release 0.1.33 it was the setting `fast`, off by default, and every settings file of then holds that as a value that nobody may have chosen: hence a name of
    // its own, and that one is no longer read. `card`: shown where this PC's card can (pc.mjs, `gpu.fast`), and elsewhere for the starts that need no such card (`any`).
    // Where an engine ends before it has done this on a card, the app starts it again without (engine/faster.mjs).
    faster: { group: "Chat", label: "Faster reading", card: "fast", any: ONLY.whole, kind: "bool", default: true, only: ONLY.quick, restart: true, check: yes("faster reading"),
        saysWhole: "Long prompts are read up to 2.9 times as fast. On AMD's RX 7000 and RX 9000 cards replies with the draft model are written faster too, 20 to 59% on an RX 7900 GRE. Prompts go in 16-bit numbers on AMD's RX 7000 and RX 9000 cards and the Radeon 780M, 880M and 890M, and in 8-bit numbers on every other card that runs this model: the reference PC, an RX 7900 GRE, read 16,384 tokens at 1,088 tokens a second in 16 bits, at 548 in 8 and at 379 with this off, and wrote the Benchmark tab's reply at 190 for 134. No loss of quality in our tests: behind a prompt of 14,579 tokens the likeliest token was the same at all of 200 places in 16 bits, and at 197 in 8; the way replies are written, at all of 320 places of a text. Should the engine end by itself before it has read a long prompt so on this PC, Keyhole starts it again with this off (KEYHOLE_READ16).",
        says: "Long prompts are read up to 97% faster. With 16-bit numbers on the matrix units of AMD's RX 7000 and RX 9000 cards and the Radeon 780M, 880M and 890M. On the reference PC, an RX 7900 GRE, prompts of 2,300 tokens and more go into Qwen4-35B-A3B's UD-IQ4_XS 40 to 49% faster than with this off, and those of 5,400 to 60,000 tokens into NemoChonk-Nano's IQ3_XXS 91 to 97%. No loss of quality in our tests: on long texts Qwen4-35B-A3B's reads came as close to a read in 32 bits as two of those come to each other. Should the engine end by itself before it has read a long prompt so on this PC, Keyhole starts it again with this off (KEYHOLE_READ16)." },
    savedGb: { group: "Chat", label: "Room for them, at most", unit: "GB", min: 2, max: 1000, default: 20, only: ONLY.exact, with: "saved", check: whole(2, 1000, "the room for chats"),
        says: "The most the chats kept ready take on the drive: the ones used longest ago leave first, and 10 GB of the drive always stay free. Taken at once." },
    shed: { group: "Making room", label: "Stale steps leave from", unit: "tokens", min: 0, max: 262144, step: 1024, default: 0, only: ONLY.served, restart: true, check: whole(0, 262144, "the mark"),
        says: "From this many tokens in the prompt on, the engine holds a session's older steps in a short form and reads again what follows them (engine serve --shed). 0, the default: never; a step held short is a step the model no longer sees whole." },
    shedWhole: { group: "Making room", label: "Steps left whole", min: 1, max: 16, by: "2 (4 from 131,072 on)", only: ONLY.served, restart: true, check: whole(1, 16, "the steps left whole"),
        says: "How many of a session's last steps a shed leaves as they are, at most (--shed-whole): of those, only as many as leave 4,096 tokens or fewer out of their short form, the newest one always." },
    ramGb: { group: "Memory", label: "RAM for experts", unit: "GB", min: 8, max: RAM_MOST, by: "24", only: ONLY.experts, restart: true, check: whole(8, RAM_MOST, "the RAM"),
        says: "The RAM the engine locks for experts: 24 GB hold 8,642 of them and leave a 32 GB PC about 7 GB for Windows and everything else; up to all of this PC's RAM but 4 GB. Windows may grant less at a start, down to 18 GB, and then RAM holds fewer. Qwen4-35B-A3B's 8-bit experts are larger, and so are NemoChonk-Nano's: 24 GB hold 7,154 and 7,163 of them.",
        saysAlone: "The RAM the engine locks for experts: 24 GB hold 7,163 of the 53 GB file's and more of a smaller one's, and leave a 32 GB PC about 7 GB for Windows and everything else; up to all of this PC's RAM but 4 GB. Windows may grant less at a start, down to 18 GB, and then RAM holds fewer." },
    vramGb: { group: "Memory", label: "VRAM for experts, at most", unit: "GB", min: 1, max: 16, step: 0.5, by: "none (all the driver gives)", only: ONLY.experts, restart: true, check: between(1, 16, 0.5, "the VRAM"),
        says: "A cap on the VRAM the experts may take (--vram-gb): 9 GB hold 3,255. Fewer experts in VRAM is slower; it leaves VRAM to another program.",
        saysAlone: "A cap on the VRAM the experts may take (--vram-gb): 9 GB hold 2,688 of the 53 GB file's and more of a smaller one's. Fewer experts in VRAM is slower; it leaves VRAM to another program." },
    spareGb: { group: "Memory", label: "Room left on the GPU for other programs", unit: "GB", min: 0.5, max: 4, step: 0.1, default: 0.6, byWhole: "0.6 or 0.3", restart: true, check: between(0.5, 4, 0.1, "the room left on the GPU"),
        saysWhole: "The GPU memory the engine leaves free when it starts (KEYHOLE_SPARE_GB); it stays free while the engine runs. Not set, it is 0.6 GB, or 0.3 where the context is no longer than 32,768 tokens or blocks of the model lie in RAM. Each GB more puts a GB of a long context into RAM, then of the model.",
        says: "The GPU memory the engine leaves free when it starts (KEYHOLE_SPARE_GB); it stays free while the engine runs. 0.6 GB is what 1.2 left once a session's first reply was written, before the engine made at its load the memory a session takes later. A browser's first seconds with a video page take 1.2 GB; beside an engine that left 0.5 GB, another program could take 1.07 GB before the engine's memory was moved out and its writing stalled. Each GB more is a GB fewer of experts in VRAM: 1.2 against 0.6 holds 340 experts fewer of the 4-bit-experts file." },
    think: { group: "Replies", label: "Thinking cap", unit: "tokens", min: 0, max: 32768, step: 256, by: "half of a reply's room", restart: true, check: whole(0, 32768, "the cap"),
        says: "A cap on a reply's thinking at every effort (KEYHOLE_THINK); the engine closes the thinking there. 0: none. Unset, a reply thinks up to half of its room, the rest left to act: the model's makers set no cap of their own, and the effort only tells the model how hard to think." },
    // The two penalties act on a reply's thinking alone (the engine's `Sampler::wrote`), whatever a program asks, as the model's other sampling does.
    presence: { group: "Replies", label: "Presence penalty", min: 0, max: 2, step: 0.05, default: 0, restart: true, check: between(0, 2, 0.05, "the presence penalty"),
        says: "For thinking that goes round in circles: 0 is off, 1.5 is the value to try. A word the model has already used in this reply's thinking then becomes a little less likely there. In another project's test of Qwen4-35B-A3B, 1.5 together with a thinking cap ended endless thinking, where less did not. It may put a stray Chinese word into the thinking, and thinking is written about 7% slower. Answers, files and tool calls are written as without it (KEYHOLE_PRESENCE_PENALTY)." },
    repetition: { group: "Replies", label: "Repetition penalty", min: 1, max: 1.5, step: 0.01, default: 1, restart: true, check: between(1, 1.5, 0.01, "the repetition penalty"),
        says: "Another way to the same end: 1 is off, 1.05 is the value to try. Use this one or the presence penalty, not both. Here it depends on how sure the model is of a word how much less likely it becomes. In our test with a word that got stuck, 1.05 helped as much as a presence penalty of 1.5; for thinking that goes round in circles only that one has been counted. Answers, files and tool calls are written as without it (KEYHOLE_REPETITION_PENALTY)." },
    preserve: { group: "Replies", label: "Keep old thinking", kind: "bool", default: true, only: ONLY.served, restart: true, check: yes("keeping old thinking"),
        says: "Off, each new message of yours takes the thinking before it out of the chat: more room in a long chat, but the model then skips thinking more often on follow-up questions. Each new message also reads the last task again first, some 7 seconds for 14,000 tokens on the reference PC, a minute after a long one. Answers, tool calls and their results stay, and so does all thinking inside the task it works on. On is the default and the makers' own (KEYHOLE_PRESERVE_THINKING)." },
    head: { group: "Exact mode", label: "Drafting head", only: ONLY.drafts, kind: "bool", default: true, restart: true, check: yes("the drafting head"),
        says: "The model's own head drafts tokens for the model to check, so an exact mode writes the same text faster: Flash-Next 22% in a scripted session at temperature 0, Qwen4-35B-A3B 78 to 80 tok/s for 72 on a code reply. Off: its VRAM goes to experts (Flash-Next's head takes 2.3 GB, 847 experts' room). The never-waiting modes have a switch of their own.",
        saysAlone: "The model's own head drafts up to three tokens, which the model checks in one pass: the same text, written faster, the most in code and in calls of tools. Used where its file is. Off: its VRAM goes to experts.",
        saysWhole: "The model's draft model, a small one of its own, guesses the next tokens, which the model checks in one pass: the same text, written faster. Used where its file is. Off: the GB of VRAM that it takes stay free." },
    headNever: { group: "Replies", label: "Drafting head", only: ONLY.qwen, kind: "bool", default: true, restart: true, check: yes("the drafting head"),
        says: "The model's own head drafts tokens for the model to check: faster (Flash-Next 61 to 64 tok/s for 51 on a code reply and 53.8 in a Claude Code session; Qwen4-35B-A3B 73 to 77 on a code reply). Its VRAM is taken from experts, so a few more picks are stood in for and the text is a little further from exact. Used where its file is; off: KEYHOLE_HEAD=0." },
    draft: { group: "Exact mode", label: "Drafts a pass", only: ONLY.head, min: 1, max: 8, default: 3, restart: true, check: whole(1, 8, "the drafts a pass"),
        says: "How many tokens the drafting head proposes a pass (--draft)." },
    showPreview: { group: "Replies", label: "Let the model open the preview", kind: "bool", default: true, check: yes("letting the model open the preview"), says: "The model may put a file of the folder before you beside the chat (its tool Show): never asked, once a reply at most, never taking the focus. Off: it is not offered the tool. Taken at the next message." },
    pickSkills: { group: "Replies", label: "Let the model pick skills", kind: "bool", default: false, check: yes("letting the model pick skills"), says: "The model is told every installed skill's name and what it is for (some 30 tokens a skill, in every request) and loads one itself when a request fits it (its tool Skill). Off: a skill is used when you ask for it, with /NAME at the start of a message or by its name. Skills are read from ~/.claude/skills and the working folder's .claude/skills. Taken at the next message." },
    vision: { group: "Replies", label: "Vision", kind: "bool", default: true, restart: true, check: yes("vision"),
        says: "The model sees pictures through its vision file, which is read when the first picture comes (834 MB of RAM for a second or two). Off: the model does not see pictures.",
        saysAlone: "The model sees pictures through its vision file, which is read from the drive for each new picture. Off: the model does not see pictures.",
        saysWhole: "The model sees pictures through its vision file, which is read anew for each new picture, in about a second; from the first one on that takes 0.2 GB of VRAM. Used where its file is. Off: the model does not see pictures." },
    waitHeaviest: { group: "Never waiting", label: "Missing experts waited for", only: ONLY.never, min: 0, max: 10, default: 1, restart: true, check: whole(0, 10, "the experts waited for"),
        says: "While a never-waiting mode writes, it still waits for this many of a layer's heaviest wanted experts that memory lacks (--wait-heaviest). Waiting for fewer was a quarter faster in one test, and the model acted worse." },
    waitShare: { group: "Never waiting", label: "Least weight waited for", only: ONLY.never, min: 0, max: 1, step: 0.01, default: 0, restart: true, check: between(0, 1, 0.01, "the least weight"),
        says: "Such an expert is waited for only if its weight among the ten picked is at least this (--wait-share)." },
    port: { group: "Files and port", label: "The engine's port", min: 1024, max: 65535, default: 8080, plain: true, restart: true, check: whole(1024, 65535, "the port"),
        says: "Where the engine answers, on 127.0.0.1. Another program on the port stops a start." },
    lan: { group: "Files and port", label: "Other devices on the network", kind: "bool", default: false, check: yes("other devices on the network"),
        says: "Programs on your network's other devices may use the model too, with a key: the Engine screen shows this PC's address there, the key and each program's settings, under \"Use it from other programs\", which has this switch too (KEYHOLE_LAN_KEY). The engine that runs takes it at once, its model and context kept. Windows may ask once whether keyhole-engine may be reached: allow it on private networks. Nothing is encrypted on the way, so use it in a network you trust. Off: this PC's programs only." },
    models: { group: "Files and port", label: "Model files", kind: "folder", by: "models beside the scripts", restart: true, check: v => (v === "" ? v : folder(v)),
        says: "The folder that holds the model folders (Qwen3.8-Flash-Next-GGUF and the others)." },
    lora: { group: "Files and port", label: "LoRA adapter", kind: "file", by: "none", only: ONLY.flash, restart: true, check: v => (v === "" ? v : file(v)),
        says: "One LoRA adapter in llama.cpp's GGUF format, merged into the model's weights as the engine loads (KEYHOLE_LORA): each tensor it names stays in its own packing, so the engine runs as fast as without it, and the output is the adapted model's. The engine refuses to start on an adapter it cannot merge, and says why." },
    lora35: { group: "Files and port", label: "LoRA adapter, Qwen4-35B-A3B", kind: "file", by: "none", only: ONLY.q35, restart: true, check: v => (v === "" ? v : file(v)),
        says: "The same for Qwen4-35B-A3B's modes, with an adapter made for its tensors (KEYHOLE_LORA). Each model has its own: an adapter for the one stops the other's load." },
    switches: { group: "Further switches", label: "Further switches", kind: "switches", default: [], restart: true, check: switches,
        says: "A variable of the engine's process by its name, for what has no control here, from the list the scripts and the engine know." },
};
for (const item of Object.values(ADVANCED)) item.default ??= item.kind === "folder" || item.kind === "file" ? "" : null;
const ALL = { ...PLAIN, ...ADVANCED };
/** The GB of the GPU's memory that the person has set to be left free, or null where the setting stands at its default. */
export const spareSet = set => (set.spareGb == null || set.spareGb === ADVANCED.spareGb.default ? null : set.spareGb);

/** What the launch scripts are given for the settings `set` at a start of the word `start`, of a file of one's own with its `family`: variables of their
 *  process (the scripts' switches, docs/setup.md) and flags for the engine after the mode's own, without what that word's engine
 *  does not take (ONLY); with no word, all of them. `gpu`: this PC's card (pc.mjs), where it is known: one that cannot read
 *  faster is not asked to. Each value has passed its setting's check. */
export function launch(set, start, gpu = null, family = "") {
    const word = goesBy(start, family), loras = ["lora", "lora35"]; // an adapter is made for the released model's weights
    const s = Object.fromEntries(Object.entries(set).filter(([key]) => takes(ADVANCED[key]?.only, word) && !(isOwn(start) && loras.includes(key))));
    s.switches = (set.switches ?? []).filter(sw => takes(SWITCHES.find(known => known.name === sw.name)?.only, word));
    const env = {}, flags = [];
    if (s.shed != null) env.KEYHOLE_SHED = String(s.shed);
    if (s.shedWhole != null) env.KEYHOLE_SHED_WHOLE = String(s.shedWhole);
    if (s.ramGb != null) env.KEYHOLE_RAM_GB = String(s.ramGb);
    if (s.spareGb != null && (spareSet(s) != null || !ONLY.whole.words.includes(word))) env.KEYHOLE_SPARE_GB = String(s.spareGb); // a model without experts has numbers of its engine's own where it is not set
    if (s.think != null) env.KEYHOLE_THINK = String(s.think);
    if (s.presence) env.KEYHOLE_PRESENCE_PENALTY = String(s.presence);
    if (s.repetition != null && s.repetition !== 1) env.KEYHOLE_REPETITION_PENALTY = String(s.repetition);
    if (s.preserve === false) env.KEYHOLE_PRESERVE_THINKING = "0";
    if (s.faster && (!gpu || gpu.fast || ONLY.whole.words.includes(word))) env.KEYHOLE_READ16 = "1";
    if (s.head === false || s.headNever === false) env.KEYHOLE_HEAD = "0";
    if (s.vision === false) env.KEYHOLE_VISION = "0";
    if (s.port != null) env.KEYHOLE_PORT = String(s.port);
    if (s.lan && s.lanKey) env.KEYHOLE_LAN_KEY = s.lanKey;
    if (s.saved != null) env.KEYHOLE_SAVED_GB = s.saved ? String(s.savedGb) : "0"; // in the folder app.mjs names (KEYHOLE_SAVED); 0: none until the setting is on
    if (s.models) env.KEYHOLE_MODELS = s.models;
    if (s.lora) env.KEYHOLE_LORA = s.lora;
    if (s.lora35) env.KEYHOLE_LORA = s.lora35; // the two never reach one start (ONLY)
    for (const sw of s.switches ?? []) env[sw.name] = sw.value;
    if (s.vramGb != null) flags.push("--vram-gb", String(s.vramGb));
    if (s.draft != null && s.draft !== 3) flags.push("--draft", String(s.draft));
    if (s.waitHeaviest != null && s.waitHeaviest !== 1) flags.push("--wait-heaviest", String(s.waitHeaviest));
    if (s.waitShare) flags.push("--wait-share", String(s.waitShare));
    return { env, flags };
}
/** The advanced settings as the page shows them: everything but the checks; one that only some cards can take (`card`), where this PC's, `gpu`, can, and on another
 *  for the starts that take it on every card (`any`). */
export const described = gpu => Object.entries(ADVANCED).filter(([, item]) => !item.card || gpu?.[item.card] || item.any)
    .map(([key, { check, any, ...item }]) => ({ key, ...item, ...(item.card && !gpu?.[item.card] && { only: any }) }));

/** The settings that name a folder or a file of this PC, by `folder`'s and `file`'s checks. */
const PATHS = ["folder", "models", "lora", "lora35"];
/** A whole path by its form alone, as those checks take one. */
const formed = v => typeof v === "string" && !!v && v.length <= 1000 && path.isAbsolute(v) && !/[\0\r\n]/.test(v);
/** The form of the settings' file this version writes (`v`); a file of a later form is a later version's. */
const FORM = 2;
const PAUSE = new Int32Array(new SharedArrayBuffer(4));
/** `text` written to `to`: flushed to the drive under another name first, then given the name, so that a power cut
 *  leaves the file as it was or as it is now, never half written or read as zeros. A rename refused for a moment (on
 *  Windows, an antivirus or a backup program that has the file open) is tried again for half a second. On Linux it is its
 *  user's alone to read: it holds the network switch's key, and what other users of the PC may read follows the system's default. */
function written(to, text) {
    const part = to + ".part";
    fs.rmSync(part, { force: true }); // one left by a cut-off write keeps the rights that it was made with
    const out = fs.openSync(part, "w", 0o600);
    try {
        fs.writeSync(out, text);
        fs.fsyncSync(out);
    } finally {
        fs.closeSync(out);
    }
    for (let tries = 0; ; tries++) {
        try { return fs.renameSync(part, to); } catch (e) {
            if (tries === 10 || !["EPERM", "EACCES", "EBUSY"].includes(e.code)) throw e;
            Atomics.wait(PAUSE, 0, 0, 50);
        }
    }
}

/** The settings kept in `file`. A value its check refuses gives that setting's default; a folder or a file that is not
 *  there as the file is read (a drive not plugged in, a share not reached) is kept as it was written, by its form alone,
 *  and is said to be absent (`absent`): put back to its default, the next downloads of tens of GB would go to Keyhole's
 *  own drive. A file that cannot be read or is damaged gives every default; one of a later version gives the settings
 *  this version knows. Such a file, and one that held a value refused, is kept as it was under another name beside it
 *  (settings.json.bad, or settings.json.v3 for a later version's) before anything is written over it, and `trouble` says
 *  so. Every write is flushed before it takes the file's name. */
export function store(file) {
    const defaults = () => Object.fromEntries(Object.entries(ALL).map(([key, s]) => [key, s.default]));
    let held = { ...defaults(), recent: [] }, trouble = null, text = null;
    try { text = fs.readFileSync(file, "utf8"); } catch (e) { if (e.code !== "ENOENT") trouble = { why: `it could not be read (${e.code ?? e.message})`, as: "bad", all: true }; }
    if (text !== null) {
        let was = null;
        try { was = JSON.parse(text); } catch {}
        const form = was !== null && typeof was === "object" && !Array.isArray(was) && Number.isInteger(was.v) && was.v >= 1 ? was.v : 0;
        if (!form) trouble = { why: "it was damaged", as: "bad", all: true };
        else {
            // A file of the first form kept every default as a value, RAM's 24 GB too: that is the scripts' own choice
            // now, the same 24 for every word of then.
            if (was.v === 1 && was.ramGb === 24) delete was.ramGb;
            // The MCP server was one name ("" for none) until several could be switched on.
            if (typeof was.mcp === "string") was.mcp = was.mcp ? [was.mcp] : [];
            const refused = [];
            for (const [key, s] of Object.entries(ALL)) {
                if (!(key in was) || key === "own") continue;
                if (was[key] === s.default) { held[key] = s.default; continue; } // a setting not set is written as its default (null: the scripts' own choice)
                try { held[key] = s.check(was[key]); } catch {
                    if (PATHS.includes(key) && formed(was[key]) && !fs.existsSync(was[key])) held[key] = was[key]; // not there now: kept
                    else refused.push((ADVANCED[key]?.label ?? key).replace(/^The /, "the "));
                }
            }
            // Each model of one's own by itself, its files by their form: one whose drive is not there now stays kept.
            if ("own" in was) {
                const own = (Array.isArray(was.own) ? was.own : [null]).flatMap(p => { try { return [profile(p, false)]; } catch { return []; } });
                held.own = own.slice(0, OWN_MOST);
                if (held.own.length < (Array.isArray(was.own) ? was.own.length : 1)) refused.push("models of one's own");
            }
            held.recent = (Array.isArray(was.recent) ? was.recent : []).flatMap(dir => { try { return [folder(dir)]; } catch { return []; } }).slice(0, 6);
            if (form > FORM) trouble = { why: `it was written by a later version of Keyhole (its form ${form}), and only the settings this version knows were read`, as: `v${form}` };
            else if (refused.length) trouble = { why: `it held values this version of Keyhole does not take (${refused.join(", ")}), which have their defaults now`, as: "bad" };
        }
    }
    // The file as it was, under a name of its own beside it: the first free one, or one that holds these bytes already
    // (each start that reads the same file finds its copy). A file that could not be read is copied once it can be.
    let aside = null;
    if (trouble) {
        for (let n = 1; !aside; n++) {
            const name = `${file}.${trouble.as}${n > 1 ? `-${n}` : ""}`;
            let had = null;
            try { had = fs.readFileSync(name, "utf8"); } catch {}
            if (had === null || (text !== null && had === text) || n === 20) aside = name;
        }
        trouble.kept = aside;
    }
    let owed = !!trouble; // the copy is still to be made
    const keepAside = () => {
        if (!owed) return;
        let bytes = text;
        if (bytes === null) {
            try { bytes = fs.readFileSync(file, "utf8"); } catch (e) {
                if (e.code === "ENOENT") return void (owed = false);
                throw Object.assign(new Error(`the settings could not be written: ${path.basename(file)} could not be read (${e.code ?? e.message}), and it is not written over before it is kept`), { status: 500 });
            }
        }
        let had = null;
        try { had = fs.readFileSync(aside, "utf8"); } catch {}
        if (had !== bytes) written(aside, bytes);
        owed = false;
    };
    try { keepAside(); } catch {} // else before the first write
    const save = () => {
        fs.mkdirSync(path.dirname(file), { recursive: true });
        keepAside();
        written(file, JSON.stringify({ v: FORM, ...held }, null, 1));
    };
    /** Whether a setting's folder or file is there now. The page is told of it with everything else, many times a minute, and a look at one on a share that does not answer holds the
     *  whole host for 21 s: one that took long stands for a hundred times as long, or until a person asks anew (`absent`). */
    const slow = new Map(); // by the path: what such a look found, and until when it stands
    const there = key => {
        const at = performance.now(), had = slow.get(held[key]);
        if (had && at < had.until) return had.is;
        let is = true;
        try { ALL[key].check(held[key]); } catch { is = false; }
        const took = performance.now() - at;
        if (took > 200) slow.set(held[key], { is, until: at + 101 * took }); else slow.delete(held[key]);
        return is;
    };
    return {
        file,
        get: () => structuredClone(held),
        /** The settings that name a folder or a file which is not there now, each by its key and its path as kept; `anew`: what an earlier look found does not stand. */
        absent: (anew = false) => (anew && slow.clear(), PATHS).filter(key => held[key] && !there(key)).map(key => ({ key, path: held[key] })),
        /** What was wrong with the file as it was read, and where it is kept as it was; null where nothing was. */
        trouble: () => trouble && { why: trouble.why, kept: trouble.kept,
            says: `The settings file could not be taken whole: ${trouble.why}${trouble.all ? ", so Keyhole started with its default settings" : ""}. `
                + (owed ? `It is kept as ${trouble.kept} before anything is written over it.` : `The file as it was is kept as ${trouble.kept}.`) },
        /** Changes the settings `patch` names, each by its check; refuses the whole patch if one fails. `null` is the default. */
        set(patch) {
            if (typeof patch !== "object" || patch === null || Array.isArray(patch)) throw refuse("settings are given as names and values");
            const next = { ...held };
            for (const [key, value] of Object.entries(patch)) {
                if (!ALL[key]) throw refuse(`there is no setting ${String(key).slice(0, 40)}`);
                next[key] = value === null ? ALL[key].default : ALL[key].check(value, held[key]);
            }
            if (!next.lanKey && (next.lan || "lanKey" in patch)) next.lanKey = newKey();
            if (next.folder) next.recent = [next.folder, ...held.recent.filter(dir => dir.toLowerCase() !== next.folder.toLowerCase())].slice(0, 6);
            held = next;
            save();
            return structuredClone(held);
        },
    };
}
