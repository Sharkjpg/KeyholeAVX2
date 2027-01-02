// What the Models screen's parts share (screens/models.js, models-picks.js, models-table.js, models-detail.js): a
// packing's words, a file's name within its model, its distance from its model's reference, the parts of files that
// are one file on the drive, and the bars the table and the panel draw.
import { shortOf } from "../figures.js";
import { el } from "../ui/dom.js";
import { gb, partName } from "./files.js";

/** A packing in words ("experts Q5_K and Q6_K, the rest Q8_0"), its formats' names set apart as code. */
export const packing = words => String(words ?? "").split(/(IQ[0-9]_[A-Z]+|Q[0-9]_[0-9A-Z_]*[0-9A-Z]|MXFP4|BF16|F16|F32)/).map((part, i) => (i % 2 ? el("code", {}, part) : part));
/** A file's name without its model's, which the model's tab says already (figures.js, `shortOf`). */
export const short = (m, id) => (m ? shortOf(m.name, id) : id);
/** The catalog by its families, a tab each: a model, by the short name the catalog gives it, and with it the models that use its extras (the uncensored copy,
 *  Swift and the GSQ-RCO builds of Qwen4-35B-A3B), which are its `kinds`, itself the first. */
export const familiesOf = catalog => catalog.filter(m => !m.uses).map(m => ({ id: m.id, name: m.tab || m.short || m.name, kinds: [m, ...catalog.filter(o => o.uses === m.id)] }));
/** A kind's name beside the others of its family: what sets it apart ("Uncensored"), or "Original" for the model itself. */
export const kindName = ({ kinds: [first] }, m) => (m.id === first.id ? "Original" : m.name.includes(first.name) ? m.name.split(first.name).join("").replace(/^-+|-+$/g, "") : shortOf(first.name, m.name));
/** Names in a sentence: "A", "A and B", "A, B and 2 more". */
export const names = ids => (ids.length <= 2 ? ids.join(" and ") : `${ids.slice(0, 2).join(", ")} and ${ids.length - 2} more`);
/** A file's shards here that are one file with other files' shards here (download.mjs, `with`), or with a file in another
 *  program's folder (`lent`), each with its place. */
export const sharedOf = item => (item?.here ? (item.shards ?? []).map((s, k) => ({ ...s, k })).filter(s => s.here && (s.with?.length || s.lent)) : []);
/** What a file here shares with other files here, in a sentence, and what a delete of it frees; "" where it shares nothing. */
export function sharedLine(item) {
    const shared = sharedOf(item);
    if (!shared.length) return "";
    const which = shared.map(s => partName(s.k)).join(" and "), held = shared.reduce((n, s) => n + s.size, 0);
    const others = [...new Set(shared.flatMap(s => s.with))], lent = [...new Set(shared.map(s => s.lent).filter(Boolean))], one = shared.length === 1;
    return `${shared.length === item.shards.length && one ? "It" : `Its ${which}`} (${gb(held)}) ${one ? "is" : "are"} shared with ${names([...others, ...lent])}: Delete frees ${item.size > held ? gb(item.size - held) : "nothing"}, and ${
        lent.length ? `${one ? "it stays" : "they stay"} there` : `${others.length === 1 ? "that file keeps" : "those files keep"} ${one ? "it" : "them"}`}.`;
}
/** The bytes the files here take on the drive: a part shared by several of them counted once. */
export const onDrive = here => {
    const ids = new Set(here.map(i => i.id));
    return here.reduce((n, i) => n + i.shards.reduce((m, s) => m + (s.here ? s.size / (1 + (s.with ?? []).filter(id => ids.has(id)).length) : 0), 0), 0);
};

/** A file's distance from its model's reference, as the catalog has it: this project's own (`kl`: from the model's
 *  8-bit file, on the code reply, results/files.md) or, where the records have none, its publisher's (`kld`: the mean
 *  KL from the BF16 parent that the model's card gives); null where neither is known. The two are different
 *  yardsticks: the page names which it shows. */
export function distance(entry) {
    const f = entry?.fit ?? {};
    return f.kl != null ? { is: f.kl, own: true } : f.kld != null ? { is: f.kld, own: false } : null;
}
/** A distance in words: "KL 0.0177", "KLD 0.0668" (the publisher's), "the 8-bit file" for the reference itself. */
export const distanceWords = d => (!d ? "not measured" : d.own && d.is === 0 ? "the 8-bit file" : `${d.own ? "KL" : "KLD"} ${d.is.toFixed(4)}`);
/** Whether a file is one whose nearness its makers give as a score, a share of the full model's (`score`), or stand for the full
 *  model with (`released`): NemoChonk-Nano's. */
export const scored = entry => entry?.fit?.score != null || !!entry?.fit?.released;
/** That score in words, for a pick's line, "" where its makers give none; and as a share of a bar: the whole for the full model, a sliver at 90%. */
export const scoreWords = entry => (entry.fit.released ? "the makers' own experts" : entry.fit.score ? `${entry.fit.score.toFixed(1)}% by its makers' tests` : "");
export const scoreShare = entry => (entry.fit.released ? 1 : Math.max(0.06, 1 - (100 - entry.fit.score) / 10));
/** A bar of parts, each [share of the whole (0 to 1), class]: drawn for the eye only, its numbers stand beside it. */
export const bar = (cls, ...parts) => el("span", { class: cls, "aria-hidden": "true" }, parts.filter(p => p[0] > 0).map(([share, kind]) => el("i", { class: kind, style: `width: ${Math.min(100, Math.round(100 * share))}%` })));
/** How near a distance is, as a share of a bar: the reference whole, a KL of 0.12 or more a sliver. */
export const nearness = d => (d ? Math.max(0.06, 1 - d.is / 0.12) : 0);
