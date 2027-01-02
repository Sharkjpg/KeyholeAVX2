// The models the app knows: each model, then its files by their published names, and the modes each file runs in.
// A file is one entry however many shards it has; each shard has its path in the repository (`at`), its size and its
// SHA-256 (the hub's LFS record, checked at each download: decisions of 2026-11-25 to 2026-12-05, docs/setup.md,
// results/files.md). A shard two files share (a second part that is the n-gram table alone) is fetched once and the
// other file's name is a hard link to it (download.mjs). A file made on this PC from another (`made`, the words that
// follow "it is") is not downloaded: the engine makes it from the file `from` by its `recipe` (`keyhole-engine make`,
// app/models/make.mjs), byte for byte as llama.cpp's llama-quantize (b12977) made it here, and its shards' SHA-256 are
// those files' (results/files.md); a shard of it that another file has (`from`'s second part) is linked, not
// written. The Models screen says how it is made (`how`). An extra's `about` is what it gives, its `lack` what a start
// without it lacks. A model whose starts use another's extras names that model (`uses`). One whose name
// is too long for the page's tabs and side bar has a shorter one for them (`short`); `tab` is one's name on its own tab, and before
// what sets a model apart that uses its extras. A file the engine is not yet
// checked on (`checking`) is shown greyed, and neither downloaded nor started. A file or mode for experiments (`more`) is
// marked as such. A shard's `older` are the sizes and SHA-256 of its earlier releases, at the same name, which the engine
// runs too: the app learns which release a file here is (download.mjs), and offers the newer one over
// it, with the file's `news` (what the newer release gives). `version` is what its makers call the release, which the Models screen shows beside the name. The models are in the order the screens list them.
//
// Each file's `quant` is one line of what its weights are packed in, by the files' headers (results/files.md,
// docs/qwen4-35b.md); `kind` is the engine's flags for it (app/engine/modes.mjs); `fit` the figures this PC's defaults
// are reckoned from (app/fit.mjs): its experts, the bytes a slot of VRAM or RAM takes for one (the largest expert's),
// the experts the records' loads held in VRAM on a 16 GB card at a context of 32,768 (of a file whose every expert that
// card held, `room` beside it: how many its VRAM had the room for, a full context's keys in theirs, since the file's own count
// says nothing of what was left; results/placement.md, "RAM where VRAM holds every expert"), and its distance from the
// 8-bit file of its own model (the KL on the code reply, results/files.md; 0 for an 8-bit file itself), and `tps` the tok/s it wrote the IQ4_NL-experts file's own
// reply at, each file following that reply with the 4-bit word's settings (results/archive/writing-history.md, "The CPU's experts of
// several inputs, and an AVX2 path", the latest such table). A file's `ram` is its word's RAM in chat.sh where it is not its kind's. Each mode is a word of
// chat.sh's. A file with a packing under 4 bits has layers whose experts differ in size: it names the bytes one takes
// in VRAM on average (`mean`; VRAM's slots are each layer's own) and what an expert of each layer takes in RAM (`sizes`:
// [bytes, layers], from the largest), since RAM keeps each at its own size and holds as many as fit it whichever they
// are (engine/src/store.rs, `held`; app/web/figures.js, `ramHolds`); its `slot` is RAM's largest. `low`: a file of the
// stock model under 4 bits, which takes the page's tags only where no other fits (app/fit.mjs). NemoChonk-Nano's files (app/fit/nemochonk.mjs, picks.mjs)
// have `vram`, what its loads held at any context, with a short text; `fixed`, the bytes of VRAM that a file's weights beside its experts
// take, which differ from file to file; `head`, the drafting head's own experts, with the bytes each takes of RAM (`slot`) and VRAM (`mean`); `score`, the
// percent of the full model's score that the file keeps in its makers' own tests, not measured here (`released`: the file whose experts are the ones the makers
// released, which has no such score); and `tps`, the tok/s it wrote on the reference PC over ordinary requests. Each has a line that says which PC it is for (`says`).
// A file of a model without experts, Muse Glimmer's (app/fit/dense.mjs), has the bytes of VRAM that it takes for the model, what its passes write and what makes its
// pictures (`whole`), for its draft model (`draft`), and for each position of its context (`position`); and the MB of each of its blocks, the first to the last (`blocks`),
// of which the last ones lie in RAM on a card with less room. Each has a line that says which card it is for (`says`).
import path from "node:path";

const UNSLOTH = { repo: "unsloth/Qwen4-35B-A3B-GGUF", revision: "85a51187d937d87d799be9a10fa30732ee31432c" };
/** The drafting head's release of 2026-12-07 (unsloth's "Official Qwen4 MTP update"): the file's name and size are the
 *  same, its bytes not. That revision's model files differ from the ones above only in the drafting head built into
 *  them (their header and every other tensor are the same bytes), which the engine does not read: it drafts with this
 *  file. So the model files stay at the revision above (results/drafting.md, "The drafting head of 2026-12-07"). */
const UNSLOTH_HEAD = { ...UNSLOTH, revision: "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c" };
const HEAD_NEWS = "A newer drafting head is out (unsloth's, of 7 December): replies come 7 to 14% faster";
/** unsloth's Dynamic v3.5 of 2026-12-28: files made anew with other calibration text, under the names that they had. Their second parts, the n-gram
 *  table, are the same bytes as before. The first parts before them (revisions 85a51187 and 3260a77d) run as they did (`anew`). */
const UNSLOTH_35 = { ...UNSLOTH, revision: "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda", version: "v3.5", news: "unsloth made this file anew on 28 December (Dynamic v3.5). In Keyhole's short test it is about as near to the 8-bit file as the one here, which runs as before" };
/** UD-IQ2_XXS as it was before: the v3.5 file packs an expert's gate and up in two ways, where the engine reads both in one (results/files.md, "unsloth's Dynamic v3.5"). */
const UNSLOTH_LOW = { ...UNSLOTH, revision: "3260a77d6f04ad2a5b227b1915b6a1d148140fad" };
/** ISTA-DASLab's GSQ-RCO files of Qwen4-35B-A3B at the revision they were read at (results/files.md, "The files with
 *  packings under 4 bits"), and a build of them: its first part at the repository's root, and as its second the n-gram table in Q8_0
 *  that the repository keeps once for every build (`ngram/`), which is the stock 8-bit file's second part byte for byte. */
const GSQ = { repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", revision: "38e9fe264223145a2c0b52e77d569da0a1161e9f" };
const gsq = (name, size, sum) => [{ name: `Qwen4-35B-A3B-GSQ-RCO-${name}-00001-of-00002.gguf`, size, sha256: sum },
    { name: `Qwen4-35B-A3B-GSQ-RCO-${name}-00002-of-00002.gguf`, at: "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", size: 21760487616, sha256: "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e" }];
/** AtomicChat's uncensored edit of Qwen4-35B-A3B at the revision its headers were read at, and a build of it in two parts, the second the n-gram table. */
const ATOMIC = { repo: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", revision: "15a106ab34b68be0f4198355b9292c4d92fa9a3b" };
const ad = (name, sizes, sums) => sizes.map((size, i) => ({ name: `Qwen4-35B-A3B-Uncensored-AD-${name}-0000${i + 1}-of-00002.gguf`, size, sha256: sums[i] }));
const N35 = 40 * 256, NFLASH = 48 * 512, NNEMO = 28 * 512;
/** ISTA-DASLab's GSQ-RCO files of NemoChonk-Nano at the revision they were read at (docs/nemochonk.md): one file each, at the repository's root. */
const NEMO_GSQ = { repo: "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF", revision: "e91443894077fb5c48c426c242fe05e277bf9137", folder: "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF", kind: "nemo" };
/** The experts of the model's drafting head, 512 in MXFP4: as large as the 4-bit file's. */
const NEMO_HEAD = { experts: 512, slot: 3350528, mean: 3342336 };
/** Files of NemoChonk-Nano by other makers: unsloth's in the folder of its 4-bit file, and the two uncensored edits. Their drafting head and vision file are the original's. */
const NEMO_UD = { repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", revision: "230bd63684ec5070de38c6feecec8ce2767de429", folder: "NemoChonk-Nano-95B-A7B-Preview-GGUF", kind: "nemo" };
const NEMO_ABIRAY = { repo: "Abiray/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-GGUF", revision: "f6c90266dd2b4d1124bef0f4a921accab38e2edb", folder: "NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-GGUF", kind: "nemo" };
const NEMO_CHIPS = { repo: "Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF", revision: "82a2f5fbd88cf35797a47271f5ddaf3bf5b003c5", folder: "NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF", kind: "nemo" };
const nemoGsq = (name, size, sha256) => [{ name: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-${name}.gguf`, size, sha256 }];
/** A file of unsloth's Qwen4-35B-A3B repository in two parts, in its folder there. */
const ud = (name, sizes, sums) => sizes.map((size, i) => ({ name: `Qwen4-35B-A3B-${name}-0000${i + 1}-of-00002.gguf`, at: `${name}/Qwen4-35B-A3B-${name}-0000${i + 1}-of-00002.gguf`, size, sha256: sums[i] }));
/** `ud`'s shards whose first was released before, at `size` bytes with this SHA-256. */
const anew = ([first, ...rest], size, sha256) => [{ ...first, older: [{ size, sha256 }] }, ...rest];
/** ukisai's Swift-Qwen4-35B-A3B at its revision of 2026-12-18 (results/quality.md), and a file of it in two parts, in its
 *  folder there, named as unsloth's are without their "UD-". */
const SWIFT = { repo: "ukisai/Swift-Qwen4-35B-A3B-GGUF", revision: "13978aa0c053a7fc10fd10b8e68daf6bb4627f10" };
const sw = (name, sizes, sums) => sizes.map((size, i) => ({ name: `Swift-Qwen4-35B-A3B-${name}-0000${i + 1}-of-00002.gguf`, at: `${name}/Swift-Qwen4-35B-A3B-${name}-0000${i + 1}-of-00002.gguf`, size, sha256: sums[i] }));
const EXACT = word => ({ word, name: "Exact" }), NEVER = word => ({ word, name: "Never waiting" });
/** What the extras every model has give, in the Models screen's words, and what a start lacks without them. */
const HEAD = "Writes a few tokens ahead, which the model checks in one pass: replies come faster, and exact mode's text stays the model's own. Optional.";
const VISION = "Lets the model see the pictures attached to a message. Optional.";
const SLOWER = "replies come slower", BLIND = "the model does not see pictures";
/** ISTA-DASLab's files of Muse Glimmer 1.5 at the revision they were read at: the model's, its draft model's and its vision file, at the repository's root. */
/** Muse Glimmer's files of other makers: Meta's own in 4 bits, unsloth's, and the two uncensored edits. Their draft model and vision file are the ones beside ISTA-DASLab's. */
const MUSE_META = { repo: "meta-models/Muse-Glimmer-1.5-30B-GGUF", revision: "916bf4e6737f6e99751310a7d4c569f21da516aa", folder: "Muse-Glimmer-1.5-30B-GGUF" };
const MUSE_UD = { repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF", revision: "3fd47b689ebdc2e160b537717cae869a85e1811a", folder: "Muse-Glimmer-1.5-30B-UD-GGUF" };
const MUSE_ATOMIC = { repo: "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", revision: "c4b679d3abdb77d18bfb3c8bab7cf8848471c458", folder: "Muse-Glimmer-1.5-30B-Uncensored-GGUF" };
const MUSE_CHIPS = { repo: "Kujirachan/Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF", revision: "a4dbcaca03b023c94b4e592b4d0e68b7ae00da64", folder: "Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF" };
const MUSE = { repo: "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", revision: "910b6e20c9764098ef08b708df2e2be98a3c8394", folder: "Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF" };

export const MODELS = [
    {
        id: "qwen4-35b", name: "Qwen4-35B-A3B", tab: "Qwen4",
        about: "35 billion weights, 256 experts a layer. On a 16 GB card with 32 GB of RAM its 4- and 5-bit files read nothing from the drive.",
        extras: [
            { id: "mtp-Qwen4-35B-A3B-Q8_0", what: "the drafting head", kind: "head", about: HEAD, lack: SLOWER, folder: "Qwen4-35B-A3B-GGUF", ...UNSLOTH_HEAD, news: HEAD_NEWS,
                shards: [{ name: "mtp-Qwen4-35B-A3B-Q8_0.gguf", at: "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", size: 2006805984, sha256: "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6",
                    older: [{ size: 2006805984, sha256: "397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89" }] }] },
            // docs/qwen4-35b.md, section 9: a draft step 1.0 to 1.2 ms for 1.7, 385 experts more in VRAM.
            { id: "mtp-Qwen4-35B-A3B-Q4_0", what: "the drafting head's 4-bit copy", kind: "head", folder: "Qwen4-35B-A3B-GGUF",
                about: "A smaller copy of the drafting head. The files with 4- and 5-bit experts use it in place of the 8-bit head when it is here: a draft step takes 1.0 to 1.2 ms instead of 1.7, and VRAM holds 385 more experts. The text is the same with either head. Optional.",
                made: "made on this PC from the drafting head", from: "mtp-Qwen4-35B-A3B-Q8_0", recipe: "head-q4",
                how: "Not downloaded: Keyhole makes it from the drafting head above, in a few seconds.",
                shards: [{ name: "mtp-Qwen4-35B-A3B-Q4_0.gguf", size: 1069870560, sha256: "f4d475ad5dfb93a65c66a454fcb35ffa0fb6004278104513bdcdd9c05eb39988",
                    older: [{ size: 1069870560, sha256: "7930a8cbf4f2f007cd7bbff9837f894d88b7b4aed0775b003d6774cfbf4ff96f" }] }] },
            { id: "mmproj-F16", what: "the vision file", kind: "vision", about: VISION, lack: BLIND, folder: "Qwen4-35B-A3B-GGUF", ...UNSLOTH, shards: [{ name: "mmproj-F16.gguf", size: 899283200, sha256: "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6" }] },
        ],
        files: [
            // The first file the Models screen lists and the Start page offers: the fastest, and the app's default mode.
            { id: "Qwen4-35B-A3B-UD-IQ4_XS", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", quant: "experts IQ4_XS and Q4_K, the rest Q8_0, Q6_K and Q5_K",
                shards: ud("UD-IQ4_XS", [20516282464, 11520258240], ["513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-iq4xs")], fit: { experts: N35, slot: 1703936, vram: 6159, kl: 1.77e-2, tps: 134.91 } },
            { id: "Qwen4-35B-A3B-Q8_0", folder: "Qwen4-35B-A3B-GGUF", ...UNSLOTH, kind: "q35-8bit", quant: "every matrix Q8_0",
                shards: ud("Q8_0", [38232743776, 21760487616], ["f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-exact"), NEVER("qwen4-35b")], fit: { experts: N35, slot: 3342336, vram: 2680, kl: 0 } },
            { id: "Qwen4-35B-A3B-UD-Q5_K_M", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", quant: "experts Q5_K and Q6_K, the rest Q8_0 and Q6_K",
                shards: ud("UD-Q5_K_M", [27017822816, 15360344256], ["413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-q5km")], fit: { experts: N35, slot: 2301952, vram: 4452, kl: 5.9e-3, tps: 114.99 } },
            { id: "Qwen4-35B-A3B-UD-Q4_K_M", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", quant: "experts IQ4_XS, Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ud("UD-Q4_K_M", [23664328800, 11520258240], ["e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-q4km")], fit: { experts: N35, slot: 2301952, vram: 4372, kl: 1.2e-2, tps: 118.21 } },
            // Its second part is the 8-bit file's, byte for byte: linked to it, not written.
            { id: "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL", folder: "Qwen4-35B-A3B-GGUF", kind: "q35-4bit", quant: "experts IQ4_NL, the rest Q8_0",
                made: "made on this PC from the 8-bit file", from: "Qwen4-35B-A3B-Q8_0", recipe: "experts-iq4nl",
                how: "Not downloaded: Keyhole makes it from Qwen4-35B-A3B-Q8_0 above, in about a minute; its second part is the 8-bit file's own. UD-IQ4_XS, a download, writes at about the same speed.",
                shards: [{ name: "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf", size: 21723963232, sha256: "216a378946c5bd49c14f0da25df02e9c0d517d7b6b2e49779d7366453b8ad145" },
                    { name: "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00002-of-00002.gguf", size: 21760487616, sha256: "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e" }],
                modes: [EXACT("qwen4-35b-q4")], fit: { experts: N35, slot: 1769472, vram: 5400, kl: 1.37e-2, tps: 133.87 } },
                        // unsloth's XL files (results/files.md, "The XL files"): each second part is the same bytes as another file's.
            { id: "Qwen4-35B-A3B-UD-Q4_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH_35, kind: "q35-4bit", ram: 16, quant: "experts Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: anew(ud("UD-Q4_K_XL", [25096552544, 11520258240], ["a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                    24719106144, "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"),
                modes: [EXACT("qwen4-35b-q4kxl")], fit: { experts: N35, slot: 2314240, vram: 4411, kl: 1.04e-2, tps: 119.24 } },
            { id: "Qwen4-35B-A3B-UD-Q5_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", ram: 17, quant: "experts Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ud("UD-Q5_K_XL", [27838636640, 15360344256], ["763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-q5kxl")], fit: { experts: N35, slot: 2592768, vram: 3885, kl: 4.7e-3, tps: 106.47 } },
            { id: "Qwen4-35B-A3B-UD-Q6_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", ram: 17, quant: "experts Q6_K, the rest Q8_0",
                shards: ud("UD-Q6_K_XL", [30450999392, 21760487616], ["078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-q6kxl")], fit: { experts: N35, slot: 2592768, vram: 3885, kl: 5.38e-3, tps: 103.76 } },
            // In the list since v3.5 and not run on the reference PC: what it takes is reckoned from its header, its experts are in UD-Q5_K_XL's packings.
            { id: "Qwen4-35B-A3B-UD-Q6_K", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH_35, kind: "q35-4bit", ram: 17, quant: "experts Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ud("UD-Q6_K", [29186981984, 21760487616], ["803fa804febe849e9a649f688b158fd1aeaf2a47e4a2a73379987f08e8948745", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-q6k")], fit: { experts: N35, slot: 2592768, vram: 3885 } },
            // unsloth's files under 4 bits (results/files.md, "The files with packings under 4 bits"): smaller, and further from the 8-bit file. For a
            // PC whose VRAM and RAM do not hold a 4-bit file's experts (`low`: app/fit.mjs's tags go to such a file only where no
            // other fits). Each second part is UD-IQ4_XS's.
            { id: "Qwen4-35B-A3B-UD-Q3_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH_35, kind: "q35-4bit", low: true, quant: "experts IQ3_S, IQ4_XS and Q4_K, the rest Q8_0",
                shards: anew(ud("UD-Q3_K_XL", [19360743520, 11520258240], ["00a6fed8ad4548162940ba7e112ab9150f416fd452da5b78394bfc043aa9b5be", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                    19360743520, "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810"),
                modes: [EXACT("qwen4-35b-q3kxl")], fit: { experts: N35, slot: 1716224, mean: 1585971, vram: 6422, kl: 1.51e-2,
                    sizes: [[1716224, 16], [1503232, 24]] } },
            // As UD-Q6_K above: not run on the reference PC, its room reckoned from its header. A Vega Frontier Edition of 16 GB held 7,404 of its experts (issue #88).
            { id: "Qwen4-35B-A3B-UD-IQ3_S", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH_35, kind: "q35-4bit", low: true, quant: "experts IQ3_XXS to Q4_K by layer, the rest Q8_0 to Q4_K",
                shards: ud("UD-IQ3_S", [18365120608, 11520258240], ["2a4b83f05d1f335012f9dc1368c8ddfc7ab409d4a00361c6fe8931e075be80bf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-iq3s")], fit: { experts: N35, slot: 1716224, mean: 1523712, vram: 6900, kl: 1.90e-2,
                    sizes: [[1716224, 16], [1470464, 16], [1265664, 8]] } },
            { id: "Qwen4-35B-A3B-UD-Q2_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH_35, kind: "q35-4bit", low: true, quant: "experts IQ3_XXS, IQ3_S and IQ4_XS, the rest Q8_0, the shared expert Q5_K",
                shards: anew(ud("UD-Q2_K_XL", [16161538144, 11520258240], ["ba1ed0ef5fb65487e798b3cda07960e525329a6de4f99370507962f0cf124e70", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                    16161538144, "f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406"),
                modes: [EXACT("qwen4-35b-q2kxl")], fit: { experts: N35, slot: 1372160, mean: 1300889, vram: 8046, kl: 3.13e-2,
                    sizes: [[1372160, 16], [1265664, 24]] } },
            { id: "Qwen4-35B-A3B-UD-IQ2_XXS", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH_LOW, kind: "q35-4bit", low: true, quant: "experts IQ2_XXS to IQ3_XXS by layer, the rest Q8_0 and Q4_K, the attention Q6_K",
                shards: ud("UD-IQ2_XXS", [11876524128, 11520258240], ["a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-iq2xxs")], fit: { experts: N35, slot: 1085440, mean: 909312, vram: 10240, room: 12200, kl: 6.78e-2,
                    sizes: [[1085440, 8], [954368, 8], [856064, 24]] } },
        ],
    },
    {
        id: "qwen4-35b-gsq", name: "Qwen4-35B-A3B-GSQ-RCO",
        about: "ISTA-DASLab's files of Qwen4-35B-A3B in 2.75 to 4.5 bits a weight: a search (RCO) gives each tensor a packing of its own, and the codes are fitted to the model (GSQ). Its makers' own tests, against the model at full precision: Q3_K 99.8% and Q3_K_XXS 96.9% of its average over AIME25, GPQA-Diamond, LiveCodeBench v6 and DeepSWE 1.1; IQ3_XXS 100.2% and IQ2_S 95.3% with Terminal-Bench 2.1 too. Smaller than a 4-bit file: for a PC whose VRAM and RAM do not hold one's experts. Its drafting head and vision file are the stock model's.",
        extras: [], uses: "qwen4-35b",
        files: [
            // Its makers' recommended build first, then their other builds of scalar packings ("K builds"), then those with the IQ
            // packings in their experts. In every build attn_k, attn_v, ssm_beta_alpha, the output mixer and the embedding are
            // BF16, and in the IQ builds attn_q, attn_output and ssm_out are K-quants by layer: the load computes those the
            // engine has no product for in Q8_0 (51 tensors of a K build, 95 to 101 of an IQ build), and says so.
            { id: "Qwen4-35B-A3B-GSQ-RCO-Q3_K", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts Q2_0, Q2_K, Q3_K and Q5_K by layer, the rest Q8_0 and BF16",
                shards: gsq("Q3_K", 16614736160, "9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5"),
                modes: [EXACT("qwen4-35b-gsq-q3k")], fit: { experts: N35, slot: 1904640, mean: 1248460, vram: 8187, kl: 5.16e-2,
                    sizes: [[1798144, 1], [1363968, 17], [1257472, 2], [1208320, 1], [1150976, 13], [1052672, 1], [1044480, 4], [946176, 1]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts Q2_K, Q3_K, IQ4_XS and Q4_K by layer, the rest Q8_0 and BF16",
                shards: gsq("Q3_K_XL", 18772705568, "4e2eb154f46317735a9d6ab93e6dc20526b648d2e3840ce6e8e543e8dbd735ad"),
                modes: [EXACT("qwen4-35b-gsq-q3kxl")], fit: { experts: N35, slot: 1716224, mean: 1458995, vram: 6976, kl: 2.14e-2,
                    sizes: [[1683456, 6], [1576960, 1], [1503232, 3], [1470464, 18], [1363968, 8], [1257472, 1], [1150976, 3]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts IQ4_XS and Q4_K, a few layers Q2_K and Q3_K, the rest Q8_0 and BF16",
                shards: gsq("Q4_K_S", 20924383520, "1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374"),
                modes: [EXACT("qwen4-35b-gsq-q4ks")], fit: { experts: N35, slot: 1781760, mean: 1656422, vram: 6095, kl: 1.55e-2,
                    sizes: [[1781760, 2], [1748992, 1], [1716224, 10], [1683456, 22], [1503232, 1], [1470464, 3], [1257472, 1]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts Q2_0, Q2_K, Q3_K and Q4_K by layer, the rest Q8_0 and BF16",
                shards: gsq("Q3_K_XXS", 14460526880, "34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe"),
                modes: [EXACT("qwen4-35b-gsq-q3kxxs")], fit: { experts: N35, slot: 1503232, mean: 1031782, vram: 9845, kl: 9.02e-2,
                    sizes: [[1363968, 1], [1191936, 1], [1150976, 5], [1044480, 23], [946176, 8], [897024, 2]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts IQ1_M and IQ2_XXS to IQ3_S by layer, the rest IQ4_XS to Q6_K and BF16",
                shards: gsq("IQ3_XXS", 15537914144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
                modes: [EXACT("qwen4-35b-gsq-iq3xxs")], fit: { experts: N35, slot: 1363968, mean: 1196032, vram: 8815, kl: 3.84e-2,
                    sizes: [[1363968, 17], [1265664, 2], [1249280, 1], [1216512, 1], [1134592, 5], [1085440, 2], [1069056, 2], [1019904, 3], [1003520, 4], [954368, 1], [856064, 1], [741376, 1]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-IQ3_S", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts IQ1_M and IQ2_XXS to IQ3_S by layer, the rest IQ4_XS to Q6_K and BF16",
                shards: gsq("IQ3_S", 16613949728, "4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6"),
                modes: [EXACT("qwen4-35b-gsq-iq3s")], fit: { experts: N35, slot: 1363968, mean: 1299865, vram: 8097, kl: 3.21e-2,
                    sizes: [[1363968, 25], [1314816, 2], [1265664, 7], [1134592, 2], [1069056, 1], [1003520, 1], [921600, 1], [888832, 1]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts IQ1_S and IQ2_XXS to IQ3_S by layer, the rest IQ4_XS to Q6_K and BF16",
                shards: gsq("Q2_K_XL", 14462927136, "a8b4b6a39d44fb17547b1fecf2882d59cd9b49de3c2c67ac666c2cbccfc28de8"),
                modes: [EXACT("qwen4-35b-gsq-q2kxl")], fit: { experts: N35, slot: 1363968, mean: 1091174, vram: 9584, kl: 5.73e-2,
                    sizes: [[1363968, 7], [1249280, 1], [1216512, 1], [1183744, 1], [1134592, 8], [1118208, 1], [1085440, 2], [1069056, 4], [1019904, 1], [1003520, 5], [954368, 4], [921600, 1], [888832, 1], [823296, 1], [757760, 1], [692224, 1]] } },
            { id: "Qwen4-35B-A3B-GSQ-RCO-IQ2_S", folder: "Qwen4-35B-A3B-GSQ-RCO-GGUF", ...GSQ, kind: "q35-4bit", quant: "experts IQ1_S to IQ3_S by layer, the rest IQ4_XS to Q6_K and BF16",
                shards: gsq("IQ2_S", 13386391840, "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11"),
                modes: [EXACT("qwen4-35b-gsq-iq2s")], fit: { experts: N35, slot: 1363968, mean: 990412, vram: 10240, room: 10800, kl: 1.06e-1,
                    sizes: [[1363968, 3], [1314816, 1], [1249280, 1], [1216512, 2], [1134592, 2], [1069056, 6], [1019904, 2], [1003520, 5], [921600, 2], [888832, 5], [856064, 5], [806912, 1], [774144, 1], [757760, 1], [741376, 1], [692224, 2]] } },
        ],
    },
    {
        id: "qwen4-35b-unc", name: "Qwen4-35B-A3B-Uncensored",
        about: "Two makers' edits of Qwen4-35B-A3B that answer where the stock model refuses: OpenUncensored's, a refusal direction taken out of the weights that write to the residual stream in layers 8 to 33, and AtomicChat's, whose files' names begin with AD. The drafting head and the vision file are the stock model's.",
        extras: [], uses: "qwen4-35b",
        files: [
            // The revision of its download (2026-12-04), 81a0b3d8 as recorded then, whole as the hub's API resolves it.
            { id: "Qwen4-35B-A3B-Uncensored-Q8_0", folder: "Qwen4-35B-A3B-Uncensored-GGUF", repo: "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF", revision: "81a0b3d826fcfb27cdc3a04ee91df94218a451d7", kind: "q35-8bit", quant: "experts Q8_0, the mixers BF16 (loaded as Q8_0), the n-gram table in the same file",
                shards: [{ name: "Qwen4-35B-A3B-Uncensored-Q8_0.gguf", size: 59402710592, sha256: "5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f" }],
                modes: [EXACT("qwen4-35b-unc-q8")], fit: { experts: N35, slot: 3342336, vram: 2680, kl: 0 } },
            { id: "Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL", folder: "Qwen4-35B-A3B-Uncensored-GGUF", kind: "q35-4bit", quant: "experts IQ4_NL, the rest Q8_0",
                made: "made on this PC from the 8-bit download", from: "Qwen4-35B-A3B-Uncensored-Q8_0", recipe: "uncensored-iq4nl",
                how: "Not downloaded: Keyhole makes it from Qwen4-35B-A3B-Uncensored-Q8_0 above, in about a minute and a half.",
                shards: [{ name: "Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf", size: 42971934272, sha256: "2272e6c6eff61aaab005379e8b380002aa876e73b1a5b20cb8548f32aebbb602" }],
                modes: [EXACT("qwen4-35b-unc")], fit: { experts: N35, slot: 1769472, vram: 5207, kl: 0.00937 } },
            // AtomicChat's, known by their headers (`keyhole-engine inspect` takes each) and not run here. `vram` is reckoned from the file above,
            // whose other weights are in Q8_0 as theirs, by the bytes of an expert. Their AD-Q6_K has experts in Q8_0 beside others in
            // Q6_K, which the engine does not take, and their 8-bit file has the name of the one above.
            { id: "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS", folder: "Qwen4-35B-A3B-Uncensored-AtomicChat-GGUF", ...ATOMIC, kind: "q35-4bit", quant: "experts IQ4_XS, Q4_K and Q5_K by layer, the rest Q8_0",
                shards: ad("IQ4_XS", [22629933344, 12800286912], ["75b95aff33b71cbe5d90eb971aa3e98864f77eb46bb27321ff096f10f5f51135", "e9fc67c0527a3c4f3e38f58da39378a276bd32f9b4583968964c75e45ac0b1f4"]),
                modes: [EXACT("qwen4-35b-unc-iq4xs")], fit: { experts: N35, slot: 2174976, mean: 1818624, vram: 5066 } },
            { id: "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M", folder: "Qwen4-35B-A3B-Uncensored-AtomicChat-GGUF", ...ATOMIC, kind: "q35-4bit", quant: "experts Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ad("Q4_K_M", [24496398624, 14080315584], ["0348b2cef11d8364a3c24da4ff85bcedda56e1d2bf32a8c6920f3045b107eb82", "4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651"]),
                modes: [EXACT("qwen4-35b-unc-q4km")], fit: { experts: N35, slot: 2314240, mean: 2000896, vram: 4604 } },
            { id: "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M", folder: "Qwen4-35B-A3B-Uncensored-AtomicChat-GGUF", ...ATOMIC, kind: "q35-4bit", quant: "experts Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ad("Q5_K_M", [28292243744, 15360344256], ["59f5ab174851114b90f556ecd40520cbaa04dd2053b5c89bf5bdc78f9cff57bc", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-unc-q5km")], fit: { experts: N35, slot: 2592768, mean: 2371584, vram: 3885 } },
            { id: "Qwen4-35B-A3B-Uncensored-AD-IQ3_S", folder: "Qwen4-35B-A3B-Uncensored-AtomicChat-GGUF", ...ATOMIC, kind: "q35-4bit", quant: "experts IQ3_S, IQ4_XS and Q4_K by layer, the rest Q8_0",
                shards: ad("IQ3_S", [19568091424, 11520258240], ["62aff77b4b3e26b23c6e1e50c3e9eb6f185585a4b9d5f2361789377de966d0dc", "49b857ad091ade192fedea77effbb613853803ec78cfef2a021d0502106ad089"]),
                modes: [EXACT("qwen4-35b-unc-iq3s")], fit: { experts: N35, slot: 1716224, mean: 1531904, vram: 6014,
                    sizes: [[1716224, 10], [1470464, 30]] } },
            { id: "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS", folder: "Qwen4-35B-A3B-Uncensored-AtomicChat-GGUF", ...ATOMIC, kind: "q35-4bit", quant: "experts IQ2_XS, IQ2_S and IQ3_XXS by layer, the rest Q5_K and Q6_K",
                shards: ad("IQ2_XS", [12709689632, 11520258240], ["ea8aebb0039f5473b6c36191a45b71465df6c14935201aea24a77a38cac508ba", "49b857ad091ade192fedea77effbb613853803ec78cfef2a021d0502106ad089"]),
                modes: [EXACT("qwen4-35b-unc-iq2xs")], fit: { experts: N35, slot: 1085440, mean: 974848, vram: 9451,
                    sizes: [[1085440, 10], [954368, 30]] } },
            { id: "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS", folder: "Qwen4-35B-A3B-Uncensored-AtomicChat-GGUF", ...ATOMIC, kind: "q35-4bit", quant: "experts IQ2_XXS, IQ2_XS and IQ2_S by layer, the rest Q5_K and Q6_K",
                shards: ad("IQ2_XXS", [11619170592, 11520258240], ["826c0e808837462bef133e96af5e3d32d36ad73d2b55aa73287af796e2ae1597", "49b857ad091ade192fedea77effbb613853803ec78cfef2a021d0502106ad089"]),
                modes: [EXACT("qwen4-35b-unc-iq2xxs")], fit: { experts: N35, slot: 954368, mean: 868352, vram: 10240, room: 10610,
                    sizes: [[954368, 10], [856064, 30]] } },
        ],
    },
    {
        id: "qwen4-35b-swift", name: "Swift-Qwen4-35B-A3B",
        about: "ukisai's fine-tune of Qwen4-35B-A3B. Its publisher's own tests, at full precision against the stock model: Terminal-Bench 2.1 77.1 for 70.1, LiveCodeBench 72.2 for 65.0, GPQA-D and MMLU-Pro about level, and 54% fewer thinking tokens on Terminal-Bench. Its drafting head and vision file are the stock model's.",
        extras: [], uses: "qwen4-35b",
        files: [
            // ukisai's files are unsloth's recipes (the same tensors, of the same packings and shapes, by their headers; so
            // the same figures and the same flags as the stock word of each: results/quality.md), and each second part, the
            // n-gram table, is the stock file's of the same quant byte for byte: one of the two is a hard link to the other
            // (download.mjs). In the stock card's order, without the IQ4_NL-experts file made on this PC; the 8-bit file in
            // exact mode alone, as the uncensored copy's is.
            // A file's `kld` is its publisher's own distance, where the records here have none for the fine-tune: the mean KL
            // from the BF16 parent on the model's card at this revision (llama-perplexity --kl-divergence, WikiText-2 test,
            // 100 chunks of 512). It is another yardstick than `kl`, which counts from the 8-bit file on a code reply: the
            // Models screen shows it under its own name, and the page's tags do not read it (app/fit.mjs).
            { id: "Swift-Qwen4-35B-A3B-IQ4_XS", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", quant: "experts IQ4_XS and Q4_K, the rest Q8_0, Q6_K and Q5_K",
                shards: sw("IQ4_XS", [20516282336, 11520258240], ["5789d454f5edafd01ad383212d223d30ed7c6859c1525f98f8c251adb45bb2b3", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-swift")], fit: { experts: N35, slot: 1703936, vram: 6159, kld: 0.066827 } },
            { id: "Swift-Qwen4-35B-A3B-Q8_0", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-8bit", quant: "every matrix Q8_0",
                shards: sw("Q8_0", [38232743904, 21760487616], ["657e8f1d7e59073bb6edef638c4e0e0faf53c667aba64ffe1b3c1303037a6e30", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-swift-exact")], fit: { experts: N35, slot: 3342336, vram: 2680, kld: 0.026738 } },
            { id: "Swift-Qwen4-35B-A3B-Q5_K_M", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", quant: "experts Q5_K and Q6_K, the rest Q8_0 and Q6_K",
                shards: sw("Q5_K_M", [27017822688, 15360344256], ["63ea07fc18077a07c8fc7d778da0fbf7116a24659e9d4ef4b292134d707ce88d", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-swift-q5km")], fit: { experts: N35, slot: 2301952, vram: 4452, kld: 0.034657 } },
            { id: "Swift-Qwen4-35B-A3B-Q4_K_M", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", quant: "experts IQ4_XS, Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: sw("Q4_K_M", [23664328672, 11520258240], ["0ff258f1acaa79f95d713c1e2b9fdb20bbe8d149ec5928cb4d30a5882916961a", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-swift-q4km")], fit: { experts: N35, slot: 2301952, vram: 4372, kld: 0.048831 } },
            { id: "Swift-Qwen4-35B-A3B-Q4_K_XL", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", ram: 16, quant: "experts Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: sw("Q4_K_XL", [24719106016, 11520258240], ["c0b1a1570b8bb9bc44d91f6b7782e509ca9dedd73da0858c1530a78b507df712", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-swift-q4kxl")], fit: { experts: N35, slot: 2314240, vram: 4411, kld: 0.045778 } },
            { id: "Swift-Qwen4-35B-A3B-Q5_K_XL", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", ram: 17, quant: "experts Q5_K and Q6_K by layer, the rest Q8_0",
                shards: sw("Q5_K_XL", [27838636512, 15360344256], ["11ca43e5dde00db9f9249f20ccf2215b2781161c6487a26d7352c0f9c01bd1f4", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-swift-q5kxl")], fit: { experts: N35, slot: 2592768, vram: 3885, kld: 0.033635 } },
            { id: "Swift-Qwen4-35B-A3B-Q6_K_XL", folder: "Swift-Qwen4-35B-A3B-GGUF", ...SWIFT, kind: "q35-4bit", ram: 17, quant: "experts Q6_K, the rest Q8_0",
                shards: sw("Q6_K_XL", [30450999264, 21760487616], ["f9b59c41bfce41578a0b5b2fcce34d2f6cd4969afc10caabd5c78e6d92c21a30", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-swift-q6kxl")], fit: { experts: N35, slot: 2592768, vram: 3885, kld: 0.029099 } },
        ],
    },
    {
        id: "muse-glimmer", name: "Muse-Glimmer-1.5-30B", short: "Muse Glimmer 1.5",
        about: "By Meta: 28 billion weights, every one of them used for every token, in exact mode. So it belongs on the graphics card: one of 16 GB holds the 3-bit file with its draft model and a context of 131,072 tokens. What a card has no room for lies in RAM, a longer context first, and replies come slower the more of the model lies there.",
        extras: [
            { id: "dflash-Muse-Glimmer-1.5-30B-Q4_K", what: "the draft model", kind: "head", about: "Guesses the next few tokens, which the model checks in one pass: replies come faster, and the text stays the model's own. Optional.", lack: SLOWER, ...MUSE,
                shards: [{ name: "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf", size: 1883988992, sha256: "0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745" }] },
            { id: "mmproj-Muse-Glimmer-1.5-30B-Q8_0", what: "the vision file", kind: "vision", about: VISION, lack: BLIND, ...MUSE,
                shards: [{ name: "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", size: 2055298080, sha256: "8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107" }] },
        ],
        files: [
            // By their headers 52 blocks of width 6,656, their matrices in packings of their own; the embedding, 2.7 GB of each file, stays on the drive, where a token's row is read as it
            // is needed. `whole`, `draft` and `position` by Windows' count of the engine's VRAM on the RX 7900 GRE behind a prompt and its reply: 13.27 GB of the first file
            // and 11.69 of the second at a context of 32,768; 1.80 less without the draft model. `whole` has 0.22 GB more, which the first picture takes and
            // which stay taken (13.31 GB before and 13.53 after it): counted without the vision file too. `blocks` by the packings of their matrices as the engine lays them out.
            { id: "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS", ...MUSE, kind: "muse", says: "For a card of 16 GB, which holds all of it",
                quant: "matrices IQ1_S to Q4_K by block, the rest Q8_0 and BF16",
                shards: [{ name: "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", size: 12627774976, sha256: "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762" }],
                modes: [EXACT("muse-glimmer-gsq-iq3xxs")], fit: { whole: 11.25e9, draft: 1.8e9, position: 13312, kl: 0.0995,
                    blocks: [177, 171, 149, 189, 188, 171, 193, 207, 143, 174, 181, 182, 170, 189, 182, 150, 180, 155, 200, 188, 191, 195, 206, 198, 218, 204, 192, 200, 190, 199, 198, 195, 201, 187, 189, 197, 181, 204, 174, 192, 191, 182, 175, 183, 207, 196, 184, 178, 176, 174, 184, 201] } },
            { id: "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS", ...MUSE, kind: "muse", says: "For cards of 12 and 8 GB: less of it lies in RAM",
                quant: "matrices IQ1_S to Q3_K by block, the rest Q8_0 and BF16",
                shards: [{ name: "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf", size: 10989277440, sha256: "06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484" }],
                modes: [EXACT("muse-glimmer-gsq-iq2xs")], fit: { whole: 9.68e9, draft: 1.8e9, position: 13312, kl: 0.2307,
                    blocks: [126, 170, 139, 149, 149, 138, 164, 151, 155, 165, 143, 147, 145, 152, 132, 141, 123, 142, 133, 145, 157, 176, 174, 156, 170, 184, 164, 168, 174, 188, 165, 157, 162, 157, 162, 172, 183, 185, 176, 163, 163, 171, 181, 164, 155, 157, 164, 158, 153, 144, 160, 170] } },
            // Meta's own file in 4 bits, whose weights were trained for that (its card: 2.0% less accurate than the full model on average); unsloth's in 5 bits, and the one in 8,
            // from which the others' distance is counted. What they take is reckoned from their headers as the two above measure.
            { id: "Muse-Glimmer-1.5-30B-INT4-Q4_K", ...MUSE_META, kind: "muse", says: "Meta's own in 4 bits, for a card of 20 or 24 GB",
                quant: "every matrix Q4_K",
                shards: [{ name: "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", size: 15686273440, sha256: "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91" }],
                modes: [EXACT("muse-glimmer-int4")], fit: { whole: 15.86e9, draft: 1.8e9, position: 13312, kl: 0.043,
                    blocks: [274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274, 274] } },
            { id: "Muse-Glimmer-1.5-30B-UD-Q5_K_M", ...MUSE_UD, kind: "muse", says: "For a card of 24 GB",
                quant: "matrices Q5_K, some Q6_K and Q4_K",
                shards: [{ name: "Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf", size: 19194299168, sha256: "522167651d54599f1531eff28071d08617be6128256eb2079afae07f0662f349" }],
                modes: [EXACT("muse-glimmer-q5km")], fit: { whole: 19.09e9, draft: 1.8e9, position: 13312, kl: 0.0036,
                    blocks: [329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329, 329] } },
            { id: "Muse-Glimmer-1.5-30B-Q8_0", ...MUSE_UD, kind: "muse", says: "For a card of 32 GB: the nearest to the model as Meta released it",
                quant: "every matrix Q8_0",
                shards: [{ name: "Muse-Glimmer-1.5-30B-Q8_0.gguf", size: 29612982336, sha256: "3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f" }],
                modes: [EXACT("muse-glimmer-q8")], fit: { whole: 29.21e9, draft: 1.8e9, position: 13312, kl: 0,
                    blocks: [518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518, 518] } },
        ],
    },
    {
        id: "muse-glimmer-unc", name: "Muse-Glimmer-1.5-30B-Uncensored", short: "Muse Glimmer 1.5 Uncensored",
        about: "Two makers' edits of Muse Glimmer 1.5 that answer where the original refuses: a direction of refusal taken out of the weights. AtomicChat's own tests give 0 refusals of 181 harmful questions where the original refuses 128, and 90.6% of 500 questions of MMLU for 89.8%. The draft model and the vision file are the original's.",
        extras: [], uses: "muse-glimmer",
        files: [
            // By their headers, as the original's. `kld` is AtomicChat's own figure for its files, the mean KL from the model in BF16; Kujirachan gives none.
            { id: "Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS", ...MUSE_ATOMIC, kind: "muse", says: "For a card of 16 GB. By AtomicChat",
                quant: "matrices IQ3_XXS and IQ3_S, some Q5_K, IQ2_S and Q4_K",
                shards: [{ name: "Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf", size: 11142406592, sha256: "ea4ebcef8c4090f1680733495f98aff51dd2eb3728f2d6b9b34c7a1b1d3e81d9" }],
                modes: [EXACT("muse-glimmer-unc")], fit: { whole: 12.02e9, draft: 1.8e9, position: 13312, kld: 0.08991,
                    blocks: [197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197, 197] } },
            { id: "Muse-Glimmer-1.5-30B-Uncensored-GSQ-RCO-IQ3_XXS", ...MUSE_CHIPS, kind: "muse", says: "For a card of 16 GB: the original's GSQ-RCO-IQ3_XXS, its refusals taken out by Kujirachan",
                quant: "matrices IQ1_S to Q4_K by block, the rest Q8_0 and BF16",
                shards: [{ name: "Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_XXS.gguf", size: 12627774976, sha256: "961ce9e42b80121d9f0889cfbec3fb326eeb12f9aedbcbc0e4e938cad37d6738" }],
                modes: [EXACT("muse-glimmer-unc-gsq")], fit: { whole: 11.25e9, draft: 1.8e9, position: 13312,
                    blocks: [177, 171, 149, 189, 188, 171, 193, 207, 143, 174, 181, 182, 170, 189, 182, 150, 180, 155, 200, 188, 191, 195, 206, 198, 218, 204, 192, 200, 190, 199, 198, 195, 201, 187, 189, 197, 181, 204, 174, 192, 191, 182, 175, 183, 207, 196, 184, 178, 176, 174, 184, 201] } },
            { id: "Muse-Glimmer-1.5-30B-Uncensored-IQ2_M", ...MUSE_ATOMIC, kind: "muse", says: "For cards of 12 and 8 GB. By AtomicChat",
                quant: "matrices IQ2_S and IQ3_S, some Q5_K and Q4_K",
                shards: [{ name: "Muse-Glimmer-1.5-30B-Uncensored-IQ2_M.gguf", size: 9845178816, sha256: "f1dd056f021fe6d74ecbfc1b24e27e4bc7d48213cb9dc6bbc40565bc11d188c6" }],
                modes: [EXACT("muse-glimmer-unc-iq2m")], fit: { whole: 10.38e9, draft: 1.8e9, position: 13312, kld: 0.17517,
                    blocks: [178, 178, 178, 178, 178, 178, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164, 164] } },
            { id: "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M", ...MUSE_ATOMIC, kind: "muse", says: "For a card of 24 GB. By AtomicChat",
                quant: "matrices Q4_K, some Q6_K",
                shards: [{ name: "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", size: 16935316192, sha256: "8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3" }],
                modes: [EXACT("muse-glimmer-unc-q4km")], fit: { whole: 17.16e9, draft: 1.8e9, position: 13312, kld: 0.02527,
                    blocks: [310, 310, 310, 310, 310, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 274, 274, 310, 310, 310, 310, 310, 310, 310, 310] } },
        ],
    },
    {
        id: "nemochonk", name: "NemoChonk-Nano-95B-A7B-Preview", short: "NemoChonk-Nano",
        about: "A preview by Mistral and NVIDIA: 95 billion weights, in exact mode. unsloth's file of 53 GB has the experts as their makers released them; ISTA-DASLab's GSQ-RCO files, 28 to 40 GB, are smaller and reply faster, and keep the share of the full model's score that their rows give.",
        extras: [
            { id: "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0", what: "the drafting head", kind: "head", about: HEAD, lack: SLOWER, folder: "NemoChonk-Nano-95B-A7B-Preview-GGUF", repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", revision: "230bd63684ec5070de38c6feecec8ce2767de429",
                shards: [{ name: "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", size: 3530492736, sha256: "634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce" }] },
            // Its name has the model's: the repository calls it mmproj-BF16.gguf, and Qwen4-35B-A3B's is mmproj-F16.
            { id: "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16", what: "the vision file", kind: "vision", about: VISION, lack: BLIND, folder: "NemoChonk-Nano-95B-A7B-Preview-GGUF", repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", revision: "230bd63684ec5070de38c6feecec8ce2767de429",
                shards: [{ name: "mmproj-BF16.gguf", size: 3375479264, sha256: "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b" }] },
        ],
        files: [
            // Exact alone. By its header 28 layers of 512 experts, each two matrices in MXFP4 (4,096 by 768 and back).
            // `vram`: what the loads on the 16 GB card held with the drafting head and a short text, whatever the context (2,760 to
            // 2,779 at 32,768 to 262,144; some of them leave as the text comes), beside a desktop that held 2 GB of the card. An expert takes 3,342,336 bytes of VRAM
            // (`mean`) and 3,350,528 of RAM (`slot`), a block of the drive more for each matrix.
            { id: "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL", folder: "NemoChonk-Nano-95B-A7B-Preview-GGUF", repo: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", revision: "230bd63684ec5070de38c6feecec8ce2767de429", kind: "nemo",
                quant: "experts MXFP4, the routers F32, the rest Q8_0", says: "For 64 GB of RAM: the experts as their makers released them",
                shards: [{ name: "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", at: "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", size: 49524185280, sha256: "acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d" },
                    { name: "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf", at: "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf", size: 3858659584, sha256: "c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4" }],
                modes: [EXACT("nemochonk-q4kxl")], fit: { experts: NNEMO, slot: 3350528, mean: 3342336, fixed: 4.5e9, vram: 2760, head: NEMO_HEAD, released: true, tps: 63 } },
            // ISTA-DASLab's. By their headers: the experts' two matrices in the packings named here by layer, the recurrent layers' projections, the shared experts and
            // the output matrix in packings of their own from IQ1_S to Q4_K, the attention's Q8_0 and BF16. `fixed`: the weights that are no expert's, without the
            // embedding, as the file has them. `mean` and `sizes` as for the other files under 4 bits.
            { id: "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS", ...NEMO_GSQ, 
                says: "For a 16 GB card and 32 GB of RAM: next to nothing lost",
                quant: "experts IQ2_XXS to IQ3_S by layer, the rest IQ2_XS to Q4_K, Q8_0 and BF16",
                shards: nemoGsq("IQ3_XXS", 37009231456, "2cf406d8e2e4d1ac09012c77a5e47a0933ff91d2a80b174dffa053b067285276"),
                modes: [EXACT("nemochonk-gsq-iq3xxs")], fit: { experts: NNEMO, slot: 2711552, mean: 2295223, fixed: 2.64e9, vram: 4800, head: NEMO_HEAD, score: 99.8, tps: 147,
                    sizes: [[2711552, 1], [2564096, 6], [2416640, 3], [2367488, 2], [2269184, 2], [2220032, 7], [2170880, 1], [2121728, 2], [2023424, 1], [1925120, 2], [1728512, 1]] } },
            { id: "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S", ...NEMO_GSQ, 
                says: "For a 20 GB card, or 48 GB of RAM: a shade nearer still",
                quant: "experts IQ2_XXS to IQ3_S by layer, the rest IQ2_XXS to Q4_K, Q8_0 and BF16",
                shards: nemoGsq("IQ3_S", 39965122144, "39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409"),
                modes: [EXACT("nemochonk-gsq-iq3s")], fit: { experts: NNEMO, slot: 2711552, mean: 2505874, fixed: 2.73e9, vram: 4370, head: NEMO_HEAD, score: 99.9, tps: 127,
                    sizes: [[2711552, 3], [2564096, 16], [2416640, 3], [2367488, 3], [2220032, 2], [1826816, 1]] } },
            { id: "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S", ...NEMO_GSQ, 
                says: "For a 12 GB card and 32 GB of RAM: a little lost",
                quant: "experts IQ1_M to IQ3_S by layer, the rest IQ1_M to Q4_K, Q8_0 and BF16",
                shards: nemoGsq("IQ2_S", 34051706464, "b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d"),
                modes: [EXACT("nemochonk-gsq-iq2s")], fit: { experts: NNEMO, slot: 2564096, mean: 2090715, fixed: 2.51e9, vram: 5310, head: NEMO_HEAD, score: 98.7, tps: 156,
                    sizes: [[2564096, 2], [2416640, 3], [2367488, 1], [2269184, 2], [2220032, 4], [2121728, 2], [2023424, 5], [1925120, 2], [1826816, 4], [1728512, 2], [1507328, 1]] } },
            { id: "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS", ...NEMO_GSQ, 
                says: "Small, weaker at long work with tools; IQ2_XXS is smaller",
                quant: "experts IQ1_M to IQ3_S by layer, the rest IQ1_M to IQ4_XS, Q8_0 and BF16",
                shards: nemoGsq("IQ2_XS", 31086095968, "4ad38de37c7f537aa6ee4d23699a890f2b1fd05d9c91f53325353e8ebc15997a"),
                modes: [EXACT("nemochonk-gsq-iq2xs")], fit: { experts: NNEMO, slot: 2269184, mean: 1892352, fixed: 2.34e9, vram: 5960, head: NEMO_HEAD, score: 95.0, tps: 164,
                    sizes: [[2269184, 1], [2121728, 6], [2023424, 1], [1925120, 7], [1826816, 9], [1630208, 1], [1605632, 1], [1507328, 2]] } },
            { id: "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS", ...NEMO_GSQ, 
                says: "For an 8 GB card, or 16 GB of RAM: weaker at long work with tools",
                quant: "experts IQ1_S to IQ3_XXS by layer, the rest IQ1_S to IQ3_S, Q8_0 and BF16",
                shards: nemoGsq("IQ2_XXS", 28141301344, "b989bc6f1353aae89e4678e8c46031fb3d699c4a245674e8d875a4c1f46b7906"),
                modes: [EXACT("nemochonk-gsq-iq2xxs")], fit: { experts: NNEMO, slot: 2023424, mean: 1687845, fixed: 2.31e9, vram: 6640, head: NEMO_HEAD, score: 95.8, tps: 171,
                    sizes: [[2023424, 1], [1925120, 3], [1826816, 6], [1728512, 8], [1630208, 1], [1605632, 2], [1531904, 1], [1507328, 2], [1433600, 1], [1384448, 2], [1310720, 1]] } },
            // unsloth's under 4 bits, by their headers as the files above; `vram` and `tps` by their runs of 2027-01-02 (results/benchmarks.md, "NemoChonk-Nano-95B-A7B").
            { id: "NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL", ...NEMO_UD,
                says: "unsloth's, near the 4-bit file: for 64 GB of RAM",
                quant: "experts MXFP4, IQ3_S and IQ3_XXS by layer, the rest Q8_0, Q6_K and BF16",
                shards: [{ name: "NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf", size: 49906151968, sha256: "47fc2bff47fa9bfa7298aac15229bb436e843fd4d1340b29928a1d7f48687821" }],
                modes: [EXACT("nemochonk-q3kxl")], fit: { experts: NNEMO, slot: 3350528, mean: 3172937, fixed: 3.74e9, vram: 3107, head: NEMO_HEAD, tps: 77,
                    sizes: [[3350528, 15], [3031040, 9], [2883584, 4]] } },
            { id: "NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS", ...NEMO_UD,
                says: "unsloth's: for 48 GB of RAM",
                quant: "experts IQ2_S to MXFP4 by layer, the rest Q8_0, Q6_K and BF16",
                shards: [{ name: "NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf", size: 41400149536, sha256: "188ff74867fc4e4658269c961164232537bb8a7bc1666b6d91a780c1a5861e29" }],
                modes: [EXACT("nemochonk-iq3xxs")], fit: { experts: NNEMO, slot: 3031040, mean: 2598034, fixed: 3.58e9, vram: 3790, head: NEMO_HEAD, tps: 97,
                    sizes: [[3031040, 4], [2883584, 5], [2686976, 1], [2564096, 7], [2416640, 4], [2392064, 2], [2367488, 1], [2244608, 4]] } },
            { id: "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL", ...NEMO_UD,
                says: "unsloth's: for a 16 GB card and 32 GB of RAM",
                quant: "experts IQ2_XS to IQ3_S by layer, the rest Q6_K, Q8_0 and BF16",
                shards: [{ name: "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf", size: 38325811744, sha256: "fd09188dc98e3e33729367362be9d7287440c0c5a727de7b8f621d54efbad329" }],
                modes: [EXACT("nemochonk-q2kxl")], fit: { experts: NNEMO, slot: 2711552, mean: 2392649, fixed: 3.45e9, vram: 4220, head: NEMO_HEAD, tps: 112,
                    sizes: [[2711552, 2], [2564096, 11], [2416640, 2], [2392064, 1], [2244608, 1], [2220032, 8], [2121728, 3]] } },
            { id: "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS", ...NEMO_UD,
                says: "unsloth's smallest: for an 8 GB card, or 16 GB of RAM",
                quant: "experts IQ1_S to IQ2_S by layer, the rest Q8_0, Q6_K, Q5_K and Q4_K",
                shards: [{ name: "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", size: 26760020512, sha256: "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839" }],
                modes: [EXACT("nemochonk-iq2xxs")], fit: { experts: NNEMO, slot: 1925120, mean: 1625527, fixed: 2.98e9, vram: 6340, head: NEMO_HEAD, tps: 151,
                    sizes: [[1925120, 1], [1826816, 8], [1728512, 6], [1531904, 2], [1433600, 11]] } },
        ],
    },
    {
        id: "nemochonk-unc", name: "NemoChonk-Nano-95B-A7B-Uncensored", short: "NemoChonk-Nano Uncensored",
        about: "Two makers' edits of NemoChonk-Nano that answer where the original refuses. Abiray's are ISTA-DASLab's GSQ-RCO files with 72 matrices changed, and answer nearly as those do (a KL of 0.014, by their maker). Kujirachan's are made from unsloth's: of 90 harmful questions in their maker's test the original refused 70, and this one none.",
        extras: [], uses: "nemochonk",
        files: [
            { id: "NemoChonk-Nano-95B-A7B-Uncensored-GSQ-RCO-IQ3_XXS", ...NEMO_ABIRAY,
                says: "For a 16 GB card and 32 GB of RAM. By Abiray",
                quant: "experts IQ2_XXS to IQ3_S by layer, the rest IQ2_XS to Q4_K, Q8_0 and BF16",
                shards: [{ name: "NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf", size: 37211627104, sha256: "984210d68ac0537b1e1a7c1ef5efe07e54124b26650b60ffa9a6e624167b20b9" }],
                modes: [EXACT("nemochonk-unc")], fit: { experts: NNEMO, slot: 2711552, mean: 2283813, fixed: 2.84e9, vram: 4710, head: NEMO_HEAD, tps: 146,
                    sizes: [[2711552, 1], [2564096, 6], [2416640, 3], [2367488, 2], [2269184, 2], [2220032, 7], [2170880, 1], [2121728, 2], [2023424, 1], [1925120, 2], [1728512, 1]] } },
            { id: "NemoChonk-Nano-95B-A7B-Uncensored-GSQ-RCO-IQ2_S", ...NEMO_ABIRAY,
                says: "For a 12 GB card and 32 GB of RAM. By Abiray",
                quant: "experts IQ1_M to IQ3_S by layer, the rest IQ1_M to Q4_K, Q8_0 and BF16",
                shards: [{ name: "NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ2_S.gguf", size: 34279095904, sha256: "531d9f748beecf98b5229b24d6137839013acef7d294c3d928ad03f808be0e07" }],
                modes: [EXACT("nemochonk-unc-iq2s")], fit: { experts: NNEMO, slot: 2564096, mean: 2086327, fixed: 2.74e9, vram: 5205, head: NEMO_HEAD, tps: 158,
                    sizes: [[2564096, 2], [2416640, 3], [2367488, 1], [2269184, 2], [2220032, 4], [2121728, 2], [2023424, 5], [1925120, 2], [1826816, 4], [1728512, 2], [1507328, 1]] } },
            { id: "NemoChonk-Nano-95B-A7B-Uncensored-UD-IQ2_XXS", ...NEMO_CHIPS,
                says: "For an 8 GB card, or 16 GB of RAM. By Kujirachan",
                quant: "experts IQ1_S to IQ2_S by layer, the rest Q8_0, Q6_K, Q5_K and Q4_K",
                shards: [{ name: "NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-IQ2_XXS.gguf", size: 26760020512, sha256: "22ca351ca3000f96892ea4c49de0f746f66d5e9a3c662b6dd3a72182409dce1a" }],
                modes: [EXACT("nemochonk-unc-iq2xxs")], fit: { experts: NNEMO, slot: 1925120, mean: 1625527, fixed: 2.98e9, vram: 6340, head: NEMO_HEAD, tps: 159,
                    sizes: [[1925120, 1], [1826816, 8], [1728512, 6], [1531904, 2], [1433600, 11]] } },
            { id: "NemoChonk-Nano-95B-A7B-Uncensored-UD-Q4_K_XL", ...NEMO_CHIPS,
                says: "For 64 GB of RAM: the experts as released. By Kujirachan",
                quant: "experts MXFP4, the routers F32, the rest Q8_0",
                shards: [{ name: "NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q4_K_XL-00001-of-00002.gguf", at: "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q4_K_XL-00001-of-00002.gguf", size: 49524185280, sha256: "770271c109ad686dd39f10202c591d447de70db07903e2bd0c0979bba6af91e6" },
                    { name: "NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q4_K_XL-00002-of-00002.gguf", at: "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q4_K_XL-00002-of-00002.gguf", size: 3858659584, sha256: "43ef75f24aad7fce425efc8c299771490bab5b3fc736d287d5b530f670b84abf" }],
                modes: [EXACT("nemochonk-unc-q4kxl")], fit: { experts: NNEMO, slot: 3350528, mean: 3342336, fixed: 4.5e9, vram: 2760, head: NEMO_HEAD, released: true } },
        ],
    },
    {
        id: "flash-next", name: "Qwen3.8-Flash-Next",
        about: "The model Keyhole is built for: 125 billion weights, 512 experts a layer, 102 GB in 4 bits. Its experts do not fit 32 GB: the engine keeps the ones it uses most in VRAM and RAM and reads the rest from the drive.",
        extras: [
            { id: "mtp-Qwen3.8-Flash-Next-Q4_0", what: "the drafting head", kind: "head", about: HEAD, lack: SLOWER, folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36",
                shards: [{ name: "mtp-Qwen3.8-Flash-Next-Q4_0.gguf", size: 2199652640, sha256: "a27ac69780379db307a1aabbd9ab1aaf8e9df935c0609d505629dc60455a22de" }] },
            { id: "mmproj-Qwen3.8-Flash-Next-Q8_0", what: "the vision file", kind: "vision", about: VISION, lack: BLIND, folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36",
                shards: [{ name: "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf", size: 616703104, sha256: "b2e9b5e4a44c107f8867e67dbf09b607fd99ae33c1a97a60a6720aeb252a9dad" }] },
        ],
        files: [
            { id: "Qwen3.8-Flash-Next-IQ4_NL", folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36", kind: "flash",
                quant: "experts IQ4_NL, the rest Q8_0 and IQ4_NL",
                shards: [{ name: "Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf", size: 10945568, sha256: "fff211678a8e954f8872998f549728653e3e4a285af2cee9c1d2e4017cc488f7" },
                    { name: "Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf", size: 102037963584, sha256: "cda8655e452be8307cc4035a6aabe9c6e000ad0be5d6a9281f79d7573cd41a96" }],
                modes: [NEVER("qwen"), EXACT("qwen-exact")],
                fit: { experts: NFLASH, slot: 2777088, vram: 3400, drive: true, kl: 0.0323 } },
            { id: "Qwen3.8-Flash-Next-Q8_0", folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36", kind: "flash-q8", more: true,
                quant: "every matrix Q8_0",
                shards: [{ name: "Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf", size: 10945568, sha256: "f4ad75b0b71b50c63359a3f3a36b4886e74a8ed464eb7d1f6c5680c742825f2e" },
                    { name: "Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf", size: 162613871424, sha256: "f83d260b401e8ae5e64bd1ed5b9ec5017521e0804364bac844dbeae244fc8c64" }],
                modes: [EXACT("qwen-q8")],
                fit: { experts: NFLASH, slot: 5235602, vram: 1800, drive: true, kl: 0 } },
        ],
    },
];

/** Every file and extra a download can bring, flat, each with its model's id; and every file with a mode, by its id. */
export const FILES = MODELS.flatMap(m => m.files.map(f => ({ ...f, model: m.id, family: m.name, familyShort: m.short ?? m.name })));
export const ITEMS = [...FILES, ...MODELS.flatMap(m => m.extras.map(x => ({ ...x, model: m.id, extra: true })))];
/** Each start's word: its file and its mode. `KNOWN` has the files being checked too, whose flags and settings are laid down
 *  before anybody can start them; `STARTS` are the ones a person has. */
export const KNOWN = FILES.flatMap(f => f.modes.map(mode => ({ word: mode.word, file: f, mode })));
export const STARTS = KNOWN.filter(s => !s.file.checking);
/** The longest context a file takes in one of its modes. Qwen4-35B-A3B's modes take 262,144: at that many positions its
 *  ten attention layers' keys and values would take 10.7 GB of VRAM in 32 bits, more than its weights leave of a 16 GB
 *  card, so they are filed in 16 bits there (app/engine/modes.mjs). Its exact modes of the files in 4 to 6 bits take
 *  524,288: past 262,144 the keys no longer fit VRAM even in 16 bits, and the old ones go to RAM (KEYHOLE_KVRAM, exact;
 *  9.06 GB of the RAM for experts at 524,288; results/long-context.md, "Past 262,144 in the engine"). Not the 8-bit files,
 *  whose experts the drive serves in part already, and not the never-waiting mode, not tried with the old keys in RAM.
 *  NemoChonk-Nano takes 262,144, its engine's longest, in 32 bits at every length. Flash-Next's modes take 131,072. Muse
 *  Glimmer takes the 1,048,576 it was made for, as many of them as the card has the VRAM for. A file of one's own says its family's (own.mjs). */
export const longest = (file, mode) => file.longest ?? (file.kind === "q35-4bit" && mode.name === "Exact" ? 524288 : file.kind === "muse" ? 1048576 : file.kind.startsWith("flash") ? 131072 : 262144);
/** A file's address: its repository at the pinned revision, at its path there. */
export const url = (item, shard) => `https://huggingface.co/${item.repo}/resolve/${item.revision}/${shard.at ?? shard.name}`;
/** Where an item's shards go: its folder under the models' folder. */
export const where = (models, item) => path.join(models, item.folder);
export const bytes = item => item.shards.reduce((sum, s) => sum + s.size, 0);
