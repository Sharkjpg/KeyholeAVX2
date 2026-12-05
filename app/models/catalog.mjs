// The models the app knows: each model, then its files by their published names, and the modes each file runs in.
// A file is one entry however many shards it has; each shard has its path in the repository (`at`), its size and its
// SHA-256 (the hub's LFS record, checked at each download: decisions of 2026-11-25 to 2026-12-05, docs/setup.md,
// results/quants.md). A shard two files share (a second part that is the n-gram table alone) is fetched once and the
// other file's name is a hard link to it (download.mjs). A file made on this PC from another (`made`, the words that
// follow "it is") is not downloaded: the Models screen says how it is made (`how`) and, where one command of llama.cpp's
// makes it, that command (`make`, run in the file's folder). An extra's `about` is what it gives. A file the engine is
// not yet checked on (`checking`) is shown greyed, and neither downloaded nor started. A file or mode for experiments
// (`more`) is marked as such. The models are in the order the screens list them.
//
// Each file's `quant` is one line of what its weights are packed in, by the files' headers (results/quants.md,
// docs/qwen4-35b.md); `kind` is the engine's flags for it (app/engine/modes.mjs); `fit` the figures this PC's defaults
// are reckoned from (app/fit.mjs): its experts, the bytes a slot of VRAM or RAM takes for one (the largest expert's),
// the experts the records' loads held in VRAM on a 16 GB card at a context of 32,768, and its distance from the
// 8-bit file (the KL on the code reply, results/quants.md), and `tps` the tok/s it wrote the IQ4_NL-experts file's own
// reply at, each file following that reply with the 4-bit word's settings (results/quants.md, "The CPU's experts of
// several inputs, and an AVX2 path", the latest such table). A file's `ram` is its word's RAM in chat.sh where it is not its kind's. Each mode is a word of
// chat.sh's.
import path from "node:path";

const UNSLOTH = { repo: "unsloth/Qwen4-35B-A3B-GGUF", revision: "85a51187d937d87d799be9a10fa30732ee31432c" };
const N35 = 40 * 256, NFLASH = 48 * 512;
/** A file of unsloth's Qwen4-35B-A3B repository in two parts, in its folder there. */
const ud = (name, sizes, sums) => sizes.map((size, i) => ({ name: `Qwen4-35B-A3B-${name}-0000${i + 1}-of-00002.gguf`, at: `${name}/Qwen4-35B-A3B-${name}-0000${i + 1}-of-00002.gguf`, size, sha256: sums[i] }));
const EXACT = word => ({ word, name: "Exact" }), NEVER = word => ({ word, name: "Never waiting" });
/** What the extras every model has give, in the Models screen's words. */
const HEAD = "Writes a few tokens ahead, which the model checks in one pass: replies come faster, and exact mode's text stays the model's own. Optional.";
const VISION = "Lets the model see the pictures attached to a message. Optional.";

export const MODELS = [
    {
        id: "qwen4-35b", name: "Qwen4-35B-A3B",
        about: "Flash-Next's architecture, smaller: 256 experts a layer, 35 billion weights. In 4 or 5 bits its experts fit VRAM and RAM together, so no token reads the drive.",
        extras: [
            { id: "mtp-Qwen4-35B-A3B-Q8_0", what: "the drafting head", about: HEAD, folder: "Qwen4-35B-A3B-GGUF", ...UNSLOTH, shards: [{ name: "mtp-Qwen4-35B-A3B-Q8_0.gguf", at: "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", size: 2006805984, sha256: "397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89" }] },
            // docs/qwen4-35b.md, section 9: a draft step 1.0 to 1.2 ms for 1.7, 385 experts more in VRAM, 3 s to make.
            { id: "mtp-Qwen4-35B-A3B-Q4_0", what: "the drafting head's 4-bit copy, for the files with 4- and 5-bit experts", folder: "Qwen4-35B-A3B-GGUF",
                about: "A smaller copy of the drafting head. The files with 4- and 5-bit experts use it in place of the 8-bit head when it is here: a draft step takes 1.0 to 1.2 ms instead of 1.7, and VRAM holds 385 more experts. The text is the same with either head. Optional.",
                made: "made on this PC from the drafting head", how: "Keyhole does not download it: it is made from the drafting head above in about 3 seconds, with llama-quantize, a tool of llama.cpp that Keyhole does not include.",
                make: "llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q4_0 mtp-Qwen4-35B-A3B-Q8_0.gguf mtp-Qwen4-35B-A3B-Q4_0.gguf Q4_0 16",
                shards: [{ name: "mtp-Qwen4-35B-A3B-Q4_0.gguf", size: 1069870560 }] },
            { id: "mmproj-F16", what: "the vision file", about: VISION, folder: "Qwen4-35B-A3B-GGUF", ...UNSLOTH, shards: [{ name: "mmproj-F16.gguf", size: 899283200, sha256: "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6" }] },
        ],
        files: [
            { id: "Qwen4-35B-A3B-Q8_0", folder: "Qwen4-35B-A3B-GGUF", ...UNSLOTH, kind: "q35-8bit", quant: "every matrix Q8_0",
                shards: ud("Q8_0", [38232743776, 21760487616], ["f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-exact"), NEVER("qwen4-35b")], fit: { experts: N35, slot: 3342336, vram: 2680, kl: 0 } },
            { id: "Qwen4-35B-A3B-UD-Q5_K_M", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", quant: "experts Q5_K and Q6_K, the rest Q8_0 and Q6_K",
                shards: ud("UD-Q5_K_M", [27017822816, 15360344256], ["413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-q5km")], fit: { experts: N35, slot: 2301952, vram: 4452, kl: 5.9e-3, tps: 114.99 } },
            { id: "Qwen4-35B-A3B-UD-Q4_K_M", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", quant: "experts IQ4_XS, Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ud("UD-Q4_K_M", [23664328800, 11520258240], ["e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-q4km")], fit: { experts: N35, slot: 2301952, vram: 4372, kl: 1.2e-2, tps: 118.21 } },
            { id: "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL", folder: "Qwen4-35B-A3B-GGUF", kind: "q35-4bit", quant: "experts IQ4_NL, the rest Q8_0",
                made: "made on this PC from the 8-bit file", how: "Keyhole does not download it: it is made from Qwen4-35B-A3B-Q8_0 above in about 7 minutes, with llama-quantize, a tool of llama.cpp that Keyhole does not include. UD-IQ4_XS, a download, writes at about the same speed.",
                make: "llama-quantize --allow-requantize --keep-split --tensor-type ffn_gate_exps=iq4_nl --tensor-type ffn_up_exps=iq4_nl --tensor-type ffn_down_exps=iq4_nl Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Qwen4-35B-A3B-Q8_0-experts-IQ4_NL Q8_0 16",
                shards: [{ name: "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf", size: 21723963232 }, { name: "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00002-of-00002.gguf", size: 21760487616 }],
                modes: [EXACT("qwen4-35b-q4")], fit: { experts: N35, slot: 1769472, vram: 5400, kl: 1.37e-2, tps: 133.87 } },
            { id: "Qwen4-35B-A3B-UD-IQ4_XS", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", quant: "experts IQ4_XS and Q4_K, the rest Q8_0, Q6_K and Q5_K",
                shards: ud("UD-IQ4_XS", [20516282464, 11520258240], ["513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-iq4xs")], fit: { experts: N35, slot: 1703936, vram: 6159, kl: 1.77e-2, tps: 134.91 } },
                        // unsloth's XL files (results/quants.md, "The XL files"): each second part is the same bytes as another file's.
            { id: "Qwen4-35B-A3B-UD-Q4_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", ram: 16, quant: "experts Q4_K, Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ud("UD-Q4_K_XL", [24719106144, 11520258240], ["c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"]),
                modes: [EXACT("qwen4-35b-q4kxl")], fit: { experts: N35, slot: 2314240, vram: 4411, kl: 9.44e-3, tps: 119.24 } },
            { id: "Qwen4-35B-A3B-UD-Q5_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", ram: 17, quant: "experts Q5_K and Q6_K by layer, the rest Q8_0",
                shards: ud("UD-Q5_K_XL", [27838636640, 15360344256], ["763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a", "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e"]),
                modes: [EXACT("qwen4-35b-q5kxl")], fit: { experts: N35, slot: 2592768, vram: 3885, kl: 4.7e-3, tps: 106.47 } },
            { id: "Qwen4-35B-A3B-UD-Q6_K_XL", folder: "Qwen4-35B-A3B-UD-GGUF", ...UNSLOTH, kind: "q35-4bit", ram: 17, quant: "experts Q6_K, the rest Q8_0",
                shards: ud("UD-Q6_K_XL", [30450999392, 21760487616], ["078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"]),
                modes: [EXACT("qwen4-35b-q6kxl")], fit: { experts: N35, slot: 2592768, vram: 3885, kl: 5.38e-3, tps: 103.76 } },
        ],
    },
    {
        id: "qwen4-35b-unc", name: "Qwen4-35B-A3B-Uncensored",
        about: "OpenUncensored's edit of Qwen4-35B-A3B: a refusal direction taken out of the weights that write to the residual stream in layers 8 to 33. Its drafting head and vision file are the stock model's.",
        extras: [],
        files: [
            // The revision of its download (2026-12-04), 81a0b3d8 as recorded then, whole as the hub's API resolves it.
            { id: "Qwen4-35B-A3B-Uncensored-Q8_0", folder: "Qwen4-35B-A3B-Uncensored-GGUF", repo: "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF", revision: "81a0b3d826fcfb27cdc3a04ee91df94218a451d7", kind: "q35-8bit", quant: "every matrix Q8_0, the n-gram table in the same file",
                shards: [{ name: "Qwen4-35B-A3B-Uncensored-Q8_0.gguf", size: 59402710592, sha256: "5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f" }],
                modes: [EXACT("qwen4-35b-unc-q8")], fit: { experts: N35, slot: 3342336, vram: 2680 } },
            { id: "Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL", folder: "Qwen4-35B-A3B-Uncensored-GGUF", kind: "q35-4bit", quant: "experts IQ4_NL, the rest Q8_0",
                made: "made on this PC from the 8-bit download", how: "Keyhole does not download it: it is made from Qwen4-35B-A3B-Uncensored-Q8_0 above in about 9 minutes, with a script of Keyhole's source repository and llama-quantize. That repository's docs/qwen4-35b.md, \"An uncensored copy\", gives the commands.",
                shards: [{ name: "Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf", size: 42971934272 }],
                modes: [EXACT("qwen4-35b-unc")], fit: { experts: N35, slot: 1769472, vram: 5207 } },
        ],
    },
    {
        id: "flash-next", name: "Qwen3.8-Flash-Next",
        about: "The model Keyhole is built for: 125 billion weights, 512 experts a layer, 102 GB in 4 bits. Its experts do not fit 32 GB: the engine keeps the ones it uses most in VRAM and RAM and reads the rest from the drive.",
        extras: [
            { id: "mtp-Qwen3.8-Flash-Next-Q4_0", what: "the drafting head", about: HEAD, folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36",
                shards: [{ name: "mtp-Qwen3.8-Flash-Next-Q4_0.gguf", size: 2199652640, sha256: "a27ac69780379db307a1aabbd9ab1aaf8e9df935c0609d505629dc60455a22de" }] },
            { id: "mmproj-Qwen3.8-Flash-Next-Q8_0", what: "the vision file", about: VISION, folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36",
                shards: [{ name: "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf", size: 616703104, sha256: "b2e9b5e4a44c107f8867e67dbf09b607fd99ae33c1a97a60a6720aeb252a9dad" }] },
        ],
        files: [
            { id: "Qwen3.8-Flash-Next-IQ4_NL", folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36", kind: "flash",
                quant: "experts IQ4_NL, the rest Q8_0 and IQ4_NL",
                shards: [{ name: "Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf", size: 10945568, sha256: "fff211678a8e954f8872998f549728653e3e4a285af2cee9c1d2e4017cc488f7" },
                    { name: "Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf", size: 102037963584, sha256: "cda8655e452be8307cc4035a6aabe9c6e000ad0be5d6a9281f79d7573cd41a96" }],
                modes: [NEVER("qwen"), EXACT("qwen-exact"), { word: "qwen-lean", name: "Lighter weights", more: true }, { word: "qwen-fixed8", name: "8-bit always-used", more: true }],
                fit: { experts: NFLASH, slot: 2777088, vram: 3400, drive: true } },
            { id: "Qwen3.8-Flash-Next-Q8_0", folder: "Qwen3.8-Flash-Next-GGUF", repo: "ggml-org/Qwen3.8-Flash-Next-GGUF", revision: "a3e717e66206086bffa2be26abbbf22e84e93f36", kind: "flash-q8", more: true,
                quant: "every matrix Q8_0",
                shards: [{ name: "Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf", size: 10945568, sha256: "f4ad75b0b71b50c63359a3f3a36b4886e74a8ed464eb7d1f6c5680c742825f2e" },
                    { name: "Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf", size: 162613871424, sha256: "f83d260b401e8ae5e64bd1ed5b9ec5017521e0804364bac844dbeae244fc8c64" }],
                modes: [EXACT("qwen-q8")],
                fit: { experts: NFLASH, slot: 5235602, vram: 1800, drive: true } },
        ],
    },
];

/** Every file and extra a download can bring, flat, each with its model's id; and every file with a mode, by its id. */
export const FILES = MODELS.flatMap(m => m.files.map(f => ({ ...f, model: m.id, family: m.name })));
export const ITEMS = [...FILES, ...MODELS.flatMap(m => m.extras.map(x => ({ ...x, model: m.id, extra: true })))];
/** Each start's word: its file and its mode (a file being checked has none yet). */
export const STARTS = FILES.flatMap(f => (f.checking ? [] : f.modes.map(mode => ({ word: mode.word, file: f, mode }))));
/** A file's address: its repository at the pinned revision, at its path there. */
export const url = (item, shard) => `https://huggingface.co/${item.repo}/resolve/${item.revision}/${shard.at ?? shard.name}`;
/** Where an item's shards go: its folder under the models' folder. */
export const where = (models, item) => path.join(models, item.folder);
export const bytes = item => item.shards.reduce((sum, s) => sum + s.size, 0);
