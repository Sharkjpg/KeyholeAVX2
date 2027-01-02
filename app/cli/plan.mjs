// What a command of keyhole-cli is about (app/cli.mjs): the start a name asks for, what that start is planned from, a
// flag's value over the caller's own variable over the app's setting over this PC's default (app/fit.mjs), and its plan.
import fs from "node:fs";
import path from "node:path";
import { KEYHOLE, fold } from "../common.mjs";
import { inspect } from "../engine/inspect.mjs";
import { FAMILIES, nameOf, plan, ramAsked } from "../engine/modes.mjs";
import { beginOf, dense, earlierFigures, fit, heldAt, keysAtOnce, ramVars } from "../fit.mjs";
import { releaseHome } from "../host/update-install.mjs";
import { STARTS, bytes, where } from "../models/catalog.mjs";
import { present } from "../models/download.mjs";
import { elsewhere, places } from "../models/elsewhere.mjs";
import { entry } from "../models/own.mjs";
import { ADVANCED, OWN, contexts, launch, ownFiles } from "../settings.mjs";
import { gb, say } from "../terminal.mjs";
import { VALUES } from "./commands.mjs";
import { meant, near } from "./near.mjs";

const LEAST = 4096; // the shortest context, as the app's own --ctx has it (main.mjs)

/** A name by its letters and digits alone, in small letters: "UD-IQ4_XS" and "ud-iq4-xs" are one. */
const bare = name => String(name).toLowerCase().replace(/[^a-z0-9]/g, "");
/** The names each start goes by, its word first: the word, and without its "qwen4-35b-"; and of a file's first mode the
 *  file's name, and without its "Qwen4-35B-A3B-". Each is one start's alone, by its letters and digits (app/tests/cli/names.mjs). */
export const NAMES = STARTS.map(s => [s.word, s.word.replace(/^qwen4-35b-/, ""), ...(s === STARTS.find(o => o.file === s.file) ? [s.file.id, s.file.id.replace(/^Qwen4-35B-A3B-/, "")] : [])]);
const named = name => STARTS[NAMES.findIndex(names => names.some(n => bare(n) === bare(name)))];
/** The start of a model file of one's own, `p` of the settings' `own`, by its name there: its file as one of the catalog (models/own.mjs, `entry`), with what the
 *  engine `said` of it, null where it has not been asked. */
export const ownStart = (p, said = null) => ({ word: OWN, own: p, file: { ...entry(p, said), id: p.name, quant: "a file of one's own" } });

/** The start a name asks for: a start's word, else a file's first mode, in any case of letters and whatever stands between
 *  its parts; the word may go without its "qwen4-35b-" (iq4xs), the file's name without its "Qwen4-35B-A3B-" (UD-IQ4_XS),
 *  and a part of the file as it is on the drive (NAME-00001-of-00002.gguf) names it too. Else one of `own`, the files of
 *  one's own, by the name the app shows. */
export function startOf(name, own = []) {
    if (!name) throw new Error("which model? keyhole-cli list names them");
    const typed = String(name), last = typed.split(/[\\/]/).at(-1), forms = [typed, nameOf(last)].map(bare), found = named(typed) ?? named(nameOf(last));
    const file = /\.gguf(_file)?$/i.test(typed), at = /^([A-Za-z]:|[.~]*)[\\/]/.test(typed);
    const mine = own.find(p => p.name.toLowerCase() === typed.toLowerCase()) ?? own.find(p => forms.includes(bare(p.name)) || fold(p.model) === fold(path.resolve(typed)));
    if ((found || mine) && !at) return found ?? ownStart(mine);
    if (found || mine) throw new Error(`a model is given by its name, not by its path: ${found ? `${found.word}, and --models for the folder of the models' files where it is another than the app's` : mine.name}`);
    if (file || at) throw new Error(`${last} is not a file of Keyhole's list: a model file of your own is added in Keyhole's window, with "Add a file of your own", and served here by the name it has there`);
    throw new Error(`there is no model ${typed}${meant(near(bare(typed), [...NAMES, ...own.map(p => [p.name])].map(names => [names[0], ...names.map(bare)]))) || ":"} keyhole-cli list names them`);
}
/** The names of a model itself, no file's, by its id: those with picks of their own (app/fit/picks.mjs). */
const ITSELF = { nemochonk: ["nemochonk", "nemochonknano", "nemochonknano95ba7bpreview"], "muse-glimmer": ["museglimmer", "museglimmer15", "museglimmer1530b"] };
/** The model, by its id, whose own name `name` is, or "": a pull, a serve or a tune then takes the file of it that suits this PC. */
export const modelOf = name => Object.keys(ITSELF).find(id => ITSELF[id].includes(bare(name ?? ""))) ?? "";
/** The start of the file of such a model, `id`, picked for this PC (app/fit/picks.mjs); with `folder` the one picked of its files there, where there are
 *  any: the first of them where none of those loads here or this PC is not read, whose start then says why it does not. */
export function pickedStart(id, given, folder = null) {
    const all = STARTS.filter(s => s.file.model === id), there = folder ? all.filter(s => here(folder, s.file)) : [], name = all[0].file.familyShort;
    const file = beginOf(id, given.pc, 0, given.loads, there.length ? there.map(s => s.file.id) : null), pick = all.find(s => s.file.id === file) ?? there[0];
    if (pick) return pick;
    throw new Error(given.pc?.gpu ? `no file of ${name} loads on this PC: keyhole-cli list says which files fit it` : `which file of ${name}? This PC's GPU could not be read, so none is picked for it: keyhole-cli list names them`);
}
/** Why a file whose load makes all its room at once (NemoChonk-Nano's, Muse Glimmer's) does not load on this PC, by its figures `f` (app/fit.mjs) at the context they are of,
 *  and what would; "" where it does, where this PC's parts are not read, and for the other models. */
export function noLoad(file, f) {
    if (!keysAtOnce(file) || f?.fits == null || !(f.short > 0 || f.more > 0)) return "";
    if (!(f.more > 0) && f.loadsAt) return `${file.id} does not load on this PC's card at a context of ${f.full.toLocaleString("en-US")}: ${f.loadsAt.toLocaleString("en-US")} is the longest it has the VRAM for`;
    if (dense(file) && f.loadsAt) return `${file.id} does not load on this PC at a context of ${f.full.toLocaleString("en-US")}: ${f.loadsAt.toLocaleString("en-US")} is the longest it has the RAM for`;
    return `${file.id} does not load on this PC: it lacks ${[f.short > 0 && `${f.short} GB of VRAM`, f.more > 0 && `${f.more} GB of RAM`].filter(Boolean).join(" and ")}`;
}
/** `startOf` for a command of the list's files alone, which refuses a file of one's own: `why` ends the sentence. */
export function listed(name, { settings }, why) {
    const start = startOf(name, settings?.own);
    if (start.own) throw new Error(`${start.own.name} is a file of your own (${start.own.model}), not one of Keyhole's list: ${why}`);
    return start;
}

/** The start of a serve or a tune, which may go without a name: then the app's own, its settings' mode where that file is
 *  here, else the first file here, as its Start page has it (app/web/screens/engine.js); with none here, the settings'
 *  mode. A file of one's own may have the name of one of the list's, being the same file in another folder: that name is
 *  the list's file where it is here, else one's own. */
export function startFor(name, given) {
    const { mode, own = [], ownId } = given.settings ?? {};
    if (modelOf(name)) return pickedStart(modelOf(name), given, folderOf(given));
    if (name) {
        const start = startOf(name, own), mine = !start.own && own.find(p => bare(p.name) === bare(name));
        return mine && !here(folderOf(given), start.file) ? ownStart(mine) : start;
    }
    const chosen = mode === OWN && own.find(p => p.id === ownId);
    if (chosen && fs.existsSync(chosen.model)) return ownStart(chosen);
    const set = STARTS.find(s => s.word === given.settings?.mode) ?? STARTS[0], folder = choices(set, given).vars.KEYHOLE_MODELS;
    return here(folder, set.file) ? set : STARTS.find(s => here(folder, s.file)) ?? set;
}

/** What a start of `start` is planned from, on this PC `pc`: the variables (a flag's value over the caller's own variable
 *  over the app's setting), with the models' folder, the context and the RAM always named; and the app's further flags.
 *  `loads`: this PC's own past loads (engine/load.mjs), by which the RAM is reckoned where there are some, as the app does.
 *  For a file of one's own, as the app has it: the settings' context, or the longest its family takes below it, else
 *  32,768, and the family's own RAM, which the plan names. For a model that lies whole in VRAM, the settings' context as far as this PC holds it, where what the file takes is known. */
export function choices(start, { flags = {}, env = process.env, settings: kept, pc, loads }) {
    // The context and the RAM an earlier version of the app settled from Flash-Next's file are auto here too, as the app
    // makes them at its next open (fit.mjs, `earlierFigures`).
    const settings = { ...kept, ...(!kept.fixed?.includes("figures") && earlierFigures(kept, pc)) };
    const set = launch(settings, start.word, pc?.gpu, start.own?.family), own = Object.fromEntries(Object.entries(env).filter(([name]) => name.startsWith("KEYHOLE_")));
    const vars = { ...set.env, ...own, ...flags }, takes = contexts(start.word, start.own?.family), longest = takes.at(-1), { file } = start;
    const wished = dense(file) && file.fit ? heldAt(file, pc, settings.context) : settings.context;
    const ctx = +(vars.KEYHOLE_CTX ?? takes.findLast(n => (start.own ? n <= wished : n === wished)) ?? fit(file, pc).context ?? 32768);
    /** A value that does not do, said with where it came from: its flag, the caller's variable, or the app's setting. */
    const refused = (name, words) => new Error(`${flags[name] != null ? `${Object.keys(VALUES).find(flag => VALUES[flag].env === name)} ${flags[name]}` : own[name] != null ? `${name}=${own[name]}` : `${vars[name]}, the app's setting`}: ${words}`);
    const checked = (name, item, value) => { try { item.check(value); } catch (e) { throw refused(name, e.message); } };
    if (!Number.isInteger(ctx) || ctx < LEAST || ctx > longest) throw refused("KEYHOLE_CTX", `the context of ${start.file.id} is a whole number of tokens from ${LEAST} to ${longest}`);
    if (dense(file)) delete vars.KEYHOLE_RAM_GB; // it has no experts for RAM
    const { KEYHOLE_RAM_GB: ram, KEYHOLE_RAM_ROOMS: rooms } = ramVars(file, pc, ctx, vars, loads, start.own ? ramAsked(start.own.family) : null);
    if (vars.KEYHOLE_RAM_GB != null) checked("KEYHOLE_RAM_GB", ADVANCED.ramGb, +ram); // a figure given; this PC's own may be less (an integrated GPU that holds every expert)
    checked("KEYHOLE_PORT", ADVANCED.port, +(vars.KEYHOLE_PORT ?? 8080));
    // A penalty that the engine does not take it would pass over with a line in its log.
    checked("KEYHOLE_PRESENCE_PENALTY", ADVANCED.presence, +(vars.KEYHOLE_PRESENCE_PENALTY ?? 0));
    checked("KEYHOLE_REPETITION_PENALTY", ADVANCED.repetition, +(vars.KEYHOLE_REPETITION_PENALTY ?? 1));
    Object.assign(vars, { KEYHOLE_MODELS: path.resolve(KEYHOLE, vars.KEYHOLE_MODELS || "models"), KEYHOLE_CTX: String(ctx), ...(ram != null && { KEYHOLE_RAM_GB: String(ram) }), ...(rooms && { KEYHOLE_RAM_ROOMS: rooms }) });
    return { vars, flags: set.flags };
}

/** Why there is no engine to start: `program` is its file. */
const noEngine = program => new Error(releaseHome(KEYHOLE) ? `the engine is not in Keyhole's folder (${path.join(KEYHOLE, "bin", path.basename(program))}): an antivirus may have taken it, or the folder was not unpacked whole; unpack the release over it again`
    : `the engine is not built: cargo build --release --manifest-path engine/Cargo.toml in ${KEYHOLE} (docs/setup.md, step 5)`);
const engineThere = engine => { if (path.isAbsolute(engine[0]) && !fs.existsSync(engine[0])) throw noEngine(engine[0]); };
/** The start `start` once the engine has looked at its file, where that is one's own, as the app has it do before each start: what would stop at its load is an
 *  error in words, and the family and the figures that it finds are the start's. Any other start is as it was. */
export async function looked(start, given, engine) {
    const { own } = start;
    if (!own) return start;
    engineThere(engine);
    if (!fs.existsSync(own.model)) throw new Error(`the file of ${own.name} is not there now: ${own.model}`);
    const said = await inspect(engine, ownFiles(own, false), undefined, folderOf(given));
    if (!said.ok) throw new Error(`${own.name} would not start: ${said.errors.join("; ") || "the engine's check says so"}`);
    return { ...ownStart({ ...own, family: FAMILIES[said.family] ? said.family : "" }, said), said };
}
/** What a start with those `choices` runs (engine/modes.mjs, `plan`) on `engine`, its command, once its file is here; else an error in words. */
export function planned(start, { vars, flags }, given, engine) {
    const { own, file } = start;
    if (!own && !here(vars.KEYHOLE_MODELS, file)) throw missing(given, file, vars.KEYHOLE_MODELS);
    engineThere(engine);
    const made = plan(own ? { own } : start.word, vars, KEYHOLE, flags);
    if (made.error) throw new Error(made.error);
    return made;
}

/** The models' folder of a command: a flag's, the caller's variable's, the app's setting, else models in Keyhole's folder. */
export const folderOf = ({ flags = {}, env = process.env, settings }) => path.resolve(KEYHOLE, flags.KEYHOLE_MODELS || env.KEYHOLE_MODELS || settings?.models || "models");
/** Whether all of an item of the catalog is in the models' folder; and how many of its bytes are, its parts that are whole
 *  and what came of the others' downloads. */
export const here = (folder, item) => item.shards.every(s => present(folder, item, s));
export const bytesHere = (folder, item) => item.shards.reduce((n, s) => {
    const file = path.join(where(folder, item), s.name);
    return n + (present(folder, item, s) ? s.size : Math.min(s.size, fs.statSync(`${file}.part`, { throwIfNoEntry: false })?.size ?? 0));
}, 0);

/** Why nothing can be said, brought or started of the models' folder `folder`, or "": it is the one of the app's settings
 *  and is not there (its drive not plugged in; `given.absent`), so nothing goes to another drive in its place; or it is one
 *  named for this command, by a flag or a variable, that is not there. */
export function notThere(given, folder) {
    const away = (given.absent ?? []).find(a => a.key === "models"), named = given.flags?.KEYHOLE_MODELS ?? (given.env ?? process.env).KEYHOLE_MODELS;
    if (away && fold(path.resolve(away.path)) === fold(folder)) return `${away.path}, the models' folder of the app's settings, is not there: plug in its drive, or name another with --models`;
    return named && !fs.existsSync(folder) ? `there is no folder ${folder}, which ${given.flags?.KEYHOLE_MODELS ? "--models" : "KEYHOLE_MODELS"} names` : "";
}
/** What other programs on this PC have of the catalog's files, looked for now (models/elsewhere.mjs), in the folder that
 *  --from names too; `folder`, the models' folder, is left out. A folder that this user may not open is said, with what
 *  opens Lemonade's: tens of GB may be there that a pull would fetch again. */
export async function othersHere(given, folder) {
    const env = given.env ?? process.env, from = given.flags?.KEYHOLE_ELSEWHERE;
    if (from && !fs.statSync(from, { throwIfNoEntry: false })?.isDirectory()) throw new Error(`there is no folder ${from}, which --from names`);
    const others = elsewhere({ folder: () => folder, list: () => places({ env: from ? { ...env, KEYHOLE_ELSEWHERE: from } : env }) });
    await others.look();
    for (const { by, dir, todo } of others.closed()) say(`${by === dir ? dir : `${by}, ${dir},`} is closed to your user, so a model that is there already is not seen${todo ? `: ${todo} opens it, once you have logged out and in again` : ""}`);
    return others;
}
/** Where a file's parts lie, all of them at their sizes, though not where Keyhole looks: in the models' folder itself, as
 *  one has them who named the file's own folder, or whose other programs keep them so. A sentence, or "". */
export function misplaced(file, folder) {
    if (!file.shards.every(s => fs.statSync(path.join(folder, s.name), { throwIfNoEntry: false })?.size === s.size)) return "";
    return fold(path.basename(folder)) === fold(file.folder) ? `${file.id} is in ${folder}, but the models' folder is the one above it, where each model has a folder of its own: --models "${path.dirname(folder)}"`
        : `${file.id} lies in ${folder} itself, where Keyhole does not look for it: move its files into ${path.join(folder, file.folder)}`;
}
/** The error of a start whose file is not wholly in `folder`: how it comes there, or that the folder is not there. */
export function missing(given, file, folder) {
    const some = bytesHere(folder, file), part = some ? `only ${gb(some)} of ${file.id}'s ${gb(bytes(file))} are in ${folder}: keyhole-cli pull ${file.id} brings the rest` : `${file.id} is not in ${folder}: keyhole-cli pull ${file.id} brings it`;
    return new Error(notThere(given, folder) || misplaced(file, folder) || part);
}
