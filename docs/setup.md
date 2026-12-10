# Setting up Keyhole on a new PC

**To use Keyhole, take the release instead:** unpack `Keyhole-VERSION-windows-x64.zip`, run
`Keyhole.exe`, and download the model on its Models screen (README.md, "Quick start"). Nothing
below is needed for that. The release is made from a clone by `node app/release/pack.mjs`, after
`cargo build --release` of the engine (step 5) and of `app/native` (Keyhole.exe, the app's window).

This guide takes a PC like the project's from `git clone` to the model answering on the
engine in the Keyhole app (`Keyhole.cmd`), in its chat window or in Claude Code. The engine runs two
models: Qwen3.8-Flash-Next (102 GB in 4 bits, the model it is built for, which the steps below follow)
and the smaller Qwen4-35B-A3B in several files, a few of which need a tool of llama.cpp to make
(step 4). Each step gives the command, what it costs, and a check that prints a line you can compare.

**Not checked on a second PC.** The steps come from the scripts and the records of the
project's own PC. "Not recorded" at the end says what the records leave out.

Words used below:

- **The engine**: this repository's program (`engine/`). It runs the model on the GPU and the
  CPU and serves it to Claude Code at `http://127.0.0.1:8080`.
- **Experts**: the model's 512 small networks in each layer. Each token uses ten of them. They
  do not all fit in VRAM, so the engine keeps the most used ones in VRAM, more of them in RAM
  (24 GB, locked so that Windows does not page them out), and reads the rest from the SSD.
- **Exact** and **never waiting**: exact computes the model as it is. Never waiting does not
  wait for the SSD while it writes. When an expert is not in VRAM or RAM yet, it uses the
  best one that is. It is faster, and its text differs a little from exact.
- **The scripts**: `code.sh` runs `chat.sh`. They are bash scripts and run in Git for Windows'
  bash. `Keyhole.cmd`, the app, starts the engine itself and runs `code.sh` for Claude Code
  (step 7).
- **The rig lock**: while the engine runs, `chat.sh` holds a lock (`.git/rig.lock`), because
  two engines do not fit in memory. A second launch waits until the first one ends.
- **Context**: how many tokens of the conversation the engine holds.
- **Effort**: how long the model may think before it answers (Claude Code's `--effort`).

Run every command in Git Bash, in the folder you cloned into. `C:\path\to\Keyhole` stands for
that folder (`/c/path/to/Keyhole` in Git Bash).

| Step | On disk | Time |
|---|---|---|
| 1. The tools | not recorded | not recorded |
| 2. The repository | about 40 MB | not recorded |
| 3. Python for the one-time steps | 0.98 GB | not recorded |
| 4. The model's files | 104.9 GB for Flash-Next's 4-bit file with its head and vision file (162.6 GB more for its 8-bit file, which only `qwen-q8` reads); 32.0 to 60.0 GB for each file of Qwen4-35B-A3B (step 4; the sizes are the catalog's, `app/models/catalog.mjs`) | not recorded (it depends on your connection) |
| 5. The engine | 0.68 GB, plus the crates Cargo downloads | 30 to 60 s once the crates are there |
| 6. Warm-up, lighter weights, the 8-bit always-used tensors, poppler | 1.2 MB, 2.9 GB, 0.38 GB, 0.17 GB | about 200 s for the lighter weights |
| In all | **about 110 GB** on the NVMe drive | |

## 1. What the PC needs

| What | The project's PC | Recorded version |
|---|---|---|
| GPU | AMD Radeon RX 7900 GRE, 16 GB VRAM, through Vulkan (no CUDA). In the BIOS, set the PCIe x16 slot to Gen4, not Auto (step 8). | Driver: Adrenalin 26.11.2 (32.0.32029.2010). No other card or driver has been tested. |
| CPU | x86-64 with AVX2, FMA and F16C at least; AVX-512 (F and BW) is used where the processor has it, and on the project's PC wrote 3 to 5% faster than its AVX2 path ([results/avx2.md](../results/avx2.md)). Without AVX2 the CPU's kernels run in plain code, far slower. | The project's PC: Ryzen 7 7800X3D (AVX-512). No processor without AVX-512 has been tried. |
| RAM | 32 GB. The launchers lock 24 GB of it for experts, which leaves about 7 GB for Windows and everything else. | |
| Drive | An NVMe SSD with about 110 GB free. The clone goes on it, because the scripts look for the model in the clone's `models/` folder. The project's drive reads the model file at 6.5 GB/s. | Slower drives were not measured. |
| Windows | Windows 11. None of the steps below needs admin rights. | |
| Git for Windows | Its bash runs the scripts; the app finds it through `git` on the PATH. The scripts also use its `curl` and `cygpath`, and the checks below use its `stat`. | Not recorded (the project's PC had 2.52.0). |
| Rust | The stable toolchain for `x86_64-pc-windows-msvc`. | Not recorded (the project's PC had 1.95.0). |
| Node.js | Runs `app/claude/tools-server.mjs`, the extra tools for Claude Code, and the chat window's host (`app/host`). `app/claude/tools-server.mjs` uses `URL.canParse`, so Node 18.17 or newer for it; the chat window was run with 26.13 only. | Not recorded (the project's PC had 26.13.1). |
| Claude Code | Only if it is the client you want (the chat window needs none): `claude` on the PATH. `code.sh` starts it with `--bare --model keyhole --strict-mcp-config --mcp-config --settings --append-system-prompt --effort`. | 2.1.332 (`results/client.md`). |
| PowerShell 7 | Only for the app in an Edge window (`Keyhole.cmd` where `Keyhole.exe` is not built): its folder and file dialogs open through `pwsh`. `Keyhole.exe` needs none. | Not recorded (the project's PC had 7.6.10). |
| Python 3.12 | Through the `py` launcher, for the by-hand download in step 4 and for the files of step 6 (not for a release, nor for the app's downloads). | 3.12. |

How to install these tools is not recorded here. Install each one the usual way for it.

## 2. The repository

```
git clone REPOSITORY_URL /c/path/to/Keyhole
cd /c/path/to/Keyhole
```

Use `git clone`, not a downloaded zip: `chat.sh` asks git where `.git` is, because the lock
lives there.

Check the tools from step 1:

```
bash chat.sh models          # sixteen lines, one a launcher word; the first: qwen<TAB>Qwen3.8-Flash-Next, never waiting for the SSD, with its drafting head (about 47 tok/s in a session, 61 on a code reply)
node app/tests/claude-tools.mjs     # ok
claude --version             # 2.1.332 (Claude Code)
```

## 3. Python, for the one-time steps

The CPU-only lab environment. It provides the torch and numpy that the scripts in step 6 need, and `hf`, the
download tool of the by-hand way in step 4 (the app's Models screen needs neither). Skip it if you use the app to
download and run only the words that need no file made by a script (`qwen`, `qwen-exact` and the Qwen4-35B-A3B words).

```
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install transformers safetensors pyarrow huggingface_hub
```

Cost: 0.98 GB on disk. Check (no model needed, a second or two):

```
.venv/Scripts/python -I lab/qwen4_lossy.py selfcheck
# selfcheck: Q4_0, Q8_0, IQ4_NL (48 of 48 blocks to the code and scale as llama.cpp's loop, the rest near ties), variants, changed picks
```

## 4. The model's files

**In the app.** Its **Models** screen lists every file the engine runs (the catalog, `app/models/catalog.mjs`),
with a **Download** for each. A download takes each shard from its repository at the revision the catalog pins,
into `NAME.part`; **Pause** and **Resume** keep what came, **Cancel** deletes it, **Retry** goes on after a failure.
One file comes at a time, the others queued. A shard takes its name only when its SHA-256 equals the hub's (one that
differs is deleted and never used), the drive's room is checked when a download is asked for, and a second part
that two files share (an n-gram table) is fetched once and linked. **Check** reads the files on this PC against their
SHA-256 again. Files made on this PC from another (below) are not downloaded: **Make** has the engine make each one.
The folder is `models/` beside the scripts unless you change it there ([app.md](app.md), "Models"). The list below is
the same set by hand.

**By hand**, Qwen3.8-Flash-Next: the files come from `ggml-org/Qwen3.8-Flash-Next-GGUF` into the clone's `models/`
folder. The command is the one in `results/models.md`:

```
.venv/Scripts/hf download ggml-org/Qwen3.8-Flash-Next-GGUF mmproj-Qwen3.8-Flash-Next-Q8_0.gguf mtp-Qwen3.8-Flash-Next-Q4_0.gguf Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf --local-dir models/Qwen3.8-Flash-Next-GGUF
```

| File in `models/Qwen3.8-Flash-Next-GGUF/` | Bytes | What it is | Needed by |
|---|---|---|---|
| `Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf` | 10,945,568 | the weights' first part: settings, tokenizer, chat template | every mode |
| `Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf` | 102,037,963,584 | the weights' second part: every tensor | every mode |
| `mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` | 616,703,104 | the vision file: lets the model see pictures | optional; without it a picture reaches the model as a line of text |
| `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` | 2,199,652,640 | the head that drafts further tokens | `qwen-exact` needs it; `qwen` uses it where it is (60 tok/s on the code reply, against 51 without) |

The project used revision `a3e717e66206` of that repository. The command takes the
repository's current files: if the sizes differ, the files have changed since. Check:

```
stat -c '%s %n' models/Qwen3.8-Flash-Next-GGUF/*.gguf
# 10945568 models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
# 102037963584 models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf
# 616703104 models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
# 2199652640 models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
```

### Write the large file anew, in order (worth a few minutes)

Half of this model's experts stay on the drive, so the engine's speed follows the rate at which the
drive gives single matrices of this file. On the project's drive the file as the download left it
gave 3.4 to 3.6 GB/s; a copy of it written in one go, in order, gave 6.6 GB/s on the same drive
(`results/qwen-read.md`, "A fresh copy" and "The file written anew"). With the copy in the file's
place a prompt reads at 145 to 147 tok/s where it read at 85 to 92, the reply after it writes at 48
tok/s where it wrote at 43 to 46, and `qwen-exact`'s at 31 where it wrote at 21. The bytes are the
same, so the output is. It takes the file's size in free space while both exist.

One command does it, in Git Bash from the clone's folder (Windows only; no administrator rights):

```
bash refresh.sh qwen                  # each of the word's files over 1 GB; or a file's path for that one file
KEYHOLE_DRY=1 bash refresh.sh qwen    # what it would do: the files, their sizes, the free space, the minutes
```

It takes the rig for its whole run, so no engine reads the file meanwhile, and refuses while a job
or an engine holds it, while the file's volume has less free than the file's size and 8 GB to spare,
and while an older copy is still kept under `.as-downloaded`. For each file it does what these
commands do by hand (here for the 4-bit file's second part):

```
# PowerShell, in models/Qwen3.8-Flash-Next-GGUF: an unbuffered copy with its size set first (80 s here)
mkdir rewrite-tmp
robocopy . rewrite-tmp Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf /J
# Git Bash, same folder: the same bytes? (4 minutes here), then the copy takes the file's name
cmp Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf rewrite-tmp/Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf \
  && mv Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf.as-downloaded \
  && mv rewrite-tmp/Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf . && rmdir rewrite-tmp
```

The script differs in one step: the old file first gets its second name as a hard link and the copy
then replaces the model's name in one rename, so that the name holds a whole file at every moment; a
copy that differs from the file is deleted and the file left as it was. It says what it did in a few
lines, with the seconds of the copy and of the compare.

The file with `.as-downloaded` at its end can be deleted once the engine has run on the copy (or
`bash refresh.sh WORD --delete-old` deletes it once the copy has the name). Two
hours and a session later the prompt still read at 137 tok/s. What made the downloaded file slow is
not known: it had read at 4.6 to 4.8 GB/s two days after its download and at 3.5 after four; of the
project's other large files the five-day-old one (of a model since removed) read at 2.6 GB/s and gained as
much from the same step (exact mode 13.3 to 19.1 tok/s), and the two-day-old 8-bit file still read at
5.2 to 5.6 and was left alone. So the step may need repeating after some days. Every load says the
rate the drive gave it (`the drive: ... GB/s`, before its `loaded in` line), and the Keyhole app's
look at this PC says when the last one was under 4 GB/s ([app.md](app.md)); `KEYHOLE_SSD_LOG=FILE`
with `python -I ssdprobe/ssdlog.py FILE` says more of a run.

### The 8-bit file, for `qwen-q8` (optional)

The same model from the same repository, with every tensor that the file above holds in 4 bits
(IQ4_NL: the experts and a few small tensors) in 8 bits (Q8_0). It is 162.6 GB more on disk, and
only the launcher word `qwen-q8` reads it (step 7, "Modes"); `qwen-fixed8` needs 0.38 GB of it, which step 6 takes without the rest. The vision file above serves it as it
serves the 4-bit file; `qwen-q8` runs without the head.

```
.venv/Scripts/hf download ggml-org/Qwen3.8-Flash-Next-GGUF Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf --local-dir models/Qwen3.8-Flash-Next-GGUF
```

| File in `models/Qwen3.8-Flash-Next-GGUF/` | Bytes | What it is |
|---|---|---|
| `Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf` | 10,945,568 | the first part: the settings, tokenizer and chat template of the 4-bit file's first part, but for the file type |
| `Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf` | 162,613,871,424 | the second part: every tensor |

The project used revision `a3e717e66206` of the repository, as for the 4-bit file. Check:

```
stat -c '%s %n' models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-*.gguf
# 10945568 models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf
# 162613871424 models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf
sha256sum models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-*.gguf
# f4ad75b0b71b50c63359a3f3a36b4886e74a8ed464eb7d1f6c5680c742825f2e  models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf
# f83d260b401e8ae5e64bd1ed5b9ec5017521e0804364bac844dbeae244fc8c64  models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf
```

### Qwen4-35B-A3B, for the `qwen4-35b` words (optional)

Another model of the same architecture, smaller (34 GB of experts in 8 bits). Each file below is a launcher word
(step 7, "Modes"); the revisions are the catalog's, and each file's SHA-256 is in the catalog and in
[qwen4-35b.md](qwen4-35b.md), section 1, and [results/quants.md](../results/quants.md), "The files". The warm-up
file is in the repository (`engine/fixtures/qwen4-35b-warm-wiki-1200.bin`).

| Folder in `models/` | File | Repository | Words |
|---|---|---|---|
| `Qwen4-35B-A3B-GGUF/` | `Qwen4-35B-A3B-Q8_0`, 60.0 GB in two parts, with the head `mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB) and the vision file `mmproj-F16.gguf` (0.9 GB) | `unsloth/Qwen4-35B-A3B-GGUF`, revision `85a51187d937` | `qwen4-35b-exact`, `qwen4-35b` |
| `Qwen4-35B-A3B-UD-GGUF/` | unsloth's `UD-IQ4_XS` (32.0 GB), `UD-Q4_K_M` (35.2), `UD-Q4_K_XL` (36.2), `UD-Q5_K_M` (42.4), `UD-Q5_K_XL` (43.2), `UD-Q6_K_XL` (52.2) | the same, in a folder of each name | `qwen4-35b-iq4xs`, `-q4km`, `-q4kxl`, `-q5km`, `-q5kxl`, `-q6kxl` ([quants.md](quants.md)) |
| `Qwen4-35B-A3B-GGUF/` | `Qwen4-35B-A3B-Q8_0-experts-IQ4_NL` (43.5 GB), made on this PC from the 8-bit file, and the head's 4-bit copy `mtp-Qwen4-35B-A3B-Q4_0.gguf`, made from the 8-bit head | not downloaded | `qwen4-35b-q4` |
| `Qwen4-35B-A3B-Uncensored-GGUF/` | `Qwen4-35B-A3B-Uncensored-Q8_0` (59.4 GB, OpenUncensored's), and `...-Q8_0-experts-IQ4_NL` (43.0), made on this PC | `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`, revision `81a0b3d826fc` | `qwen4-35b-unc-q8`, `qwen4-35b-unc` |

The files made on this PC are made by the engine from the files above them: the app's **Make**, or from a
terminal, each command in its files' folder,

```
keyhole-engine make head-q4 mtp-Qwen4-35B-A3B-Q8_0.gguf mtp-Qwen4-35B-A3B-Q4_0.gguf
keyhole-engine make experts-iq4nl Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf
keyhole-engine make uncensored-iq4nl Qwen4-35B-A3B-Uncensored-Q8_0.gguf Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf
```

(`engine/target/release/keyhole-engine.exe` in a clone, `bin/keyhole-engine.exe` in the release). Each writes the
same bytes as llama.cpp's `llama-quantize` (b12977) made from the same file on the project's PC, whose commands
[qwen4-35b.md](qwen4-35b.md), sections 9 and 10, give ([results/made-files.md](../results/made-files.md)): under a
second for the head's 4-bit copy, 33 s for the experts in IQ4_NL, 49 s for the uncensored copy there. The
4-bit-experts file's second part is the 8-bit file's second part, byte for byte: the app links it; by hand, link it
(`mklink /H`) or copy it under its name. The head's 4-bit copy is optional: the 4-bit and 5-bit words use it where it
is there (a draft step takes 1.0 to 1.2 ms for 1.7, and VRAM holds 385 experts more).

## 5. The engine

```
cargo build --release --manifest-path engine/Cargo.toml
cargo test --release --manifest-path engine/Cargo.toml
engine/target/release/keyhole-engine.exe
```

- The first build downloads the 127 crates that `engine/Cargo.lock` names. On the project's
  PC a build takes 30 to 60 s once the crates are there, and `engine/target` holds 0.68 GB.
- The tests take about 10 s and run the GPU's kernels: they also check the GPU and its driver.
- Check: the build ends with ``Finished `release` profile [optimized]``. Every `test result:`
  line says `ok` and `0 failed`. The program run without arguments prints its usage, and the
  first line is `usage: engine verify | run | against | back | timing | mtp MODEL.gguf ...`.

## 6. The files the launchers read besides the model

### The warm-up file: `results/cache/qwen-engine/warm-wiki-1200.bin`

This file lists the experts that 1,200 tokens of a Wikipedia article used. Each start fills
VRAM and RAM from it: the most used experts go into VRAM, the last used into RAM. It is
1,152,016 bytes of routing (no text).

- **Nothing to make.** The repository carries a copy,
  `engine/fixtures/qwen-warm-wiki-1200.bin`, and `chat.sh` uses it when
  `results/cache/qwen-engine/warm-wiki-1200.bin` is not there (`results/cache/` is ignored
  by git, so a fresh clone has none). How the file was first recorded is not in the records
  (see "Not recorded").
- Check:

```
stat -c '%s %n' engine/fixtures/qwen-warm-wiki-1200.bin
# 1152016 engine/fixtures/qwen-warm-wiki-1200.bin
```

### The lighter weights for `qwen-lean`: `results/cache/qwen-lossy/iq4-finer`

These are 4-bit copies of two attention projections, made from the model file in two steps
(`results/qwen-lossy.md`). Both run on the CPU and need no GPU.

First, `iq4`, the copies of all fixed tensors. Run it until it says `done`. On the project's
PC that took three runs, about 200 s in all:

```
.venv/Scripts/python -I lab/qwen4_lossy.py prep models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf 100
# blk.0.hc_ffn_up.weight (IQ4_NL as stored) through this quantizer: 99.47% of its blocks come back the same, ...
# stopped before ... after ... s: run again to go on          (run it again)
# done: every tensor of all4 out has its copy in C:\path\to\Keyhole\results\cache\qwen-lossy\iq4 (... s)
```

Then `iq4-finer`, the set the launcher uses: `attn_q` of every attention layer, and
`attn_qkv_gate` from layer 20 on. This takes a few seconds:

```
.venv/Scripts/python -I lab/qwen4_finer.py plan iq4-finer iq4 0-47 attn_q.
# C:\path\to\Keyhole\results\cache\qwen-lossy\iq4-finer: 12 copies from iq4; it holds 12 now, 188,743,680 bytes a token less than the file's Q8_0
.venv/Scripts/python -I lab/qwen4_finer.py plan iq4-finer iq4 20-47 attn_qkv_gate
# C:\path\to\Keyhole\results\cache\qwen-lossy\iq4-finer: 21 copies from iq4; it holds 33 now, 629,145,600 bytes a token less than the file's Q8_0
```

- Cost: `iq4` is 2.18 GB and `iq4-finer` is 707,788,800 bytes (33 files).
- Without it, `qwen-lean` stops at once with `qwen-lean needs the 4-bit copies in
  results/cache/qwen-lossy/iq4-finer (...)`. `qwen` and `qwen-exact` run as before.
- When `qwen-lean` runs, the engine's log says `KEYHOLE_IQ4: attn_qkv_gate or attn_q in
  IQ4_NL in 33 of 48 layers, from results/cache/qwen-lossy/iq4-finer`. It is a word of the
  launchers only: the app does not offer it, nor `qwen-fixed8` below.

### The 8-bit file's always-used tensors for `qwen-fixed8`: `results/cache/qwen-fixed8/`

The 100 tensors every token uses that the 4-bit file holds in 4 bits (the mixers' and the n-gram
layer's), as the model's 8-bit file holds them, in a file of their own (`results/qwen-mixed.md`).
`qwen-fixed8` needs the 4-bit file and this file of 0.38 GB, not the 163 GB 8-bit file. Take just those
bytes from the publisher's 8-bit file (378,232,832 bytes in 51 HTTP range requests, at the revision of
step 4; it asks for nothing else and sends nothing but the file's address and the ranges):

```
.venv/Scripts/python -I lab/qfixed8.py --fetch models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf
# results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf: 100 tensors, 378,101,760 bytes of weights, 378,108,576 bytes in all; SHA-256 63337a727792a2d1bc2a5aa950f2aeb0be87a861461a548b92b1e5cfda42541b
# fetched 378,232,832 bytes in 51 requests in ... s (... MB/s) from https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF/resolve/a3e717e.../Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf
# the same file as the copy from the 8-bit file (its SHA-256)
```

Or, with the 8-bit file of step 4 on disk, copy them out of it (a few seconds):

```
.venv/Scripts/python -I lab/qfixed8.py models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf
```

- Cost: 378,108,576 bytes. Both ways give the same file; the SHA-256 above is the check, and
  `--fetch` stops with an error if its file does not have it. It keeps to 40 MB/s at most (`RATE=` in
  MB/s sets another cap); on the project's PC it took 116 s.
- Without it, `qwen-fixed8` stops at once with `qwen-fixed8 needs the 8-bit file's always-used
  tensors in results/cache/qwen-fixed8/... (docs/setup.md says how they are made)`. The other words
  run as before.
- When `qwen-fixed8` runs, the engine's log says `KEYHOLE_FIXED8: 100 tensors from
  results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf`.

### Poppler, for PDFs: `tools/poppler/`

Claude Code's Read tool turns a PDF's pages into pictures with poppler's `pdftoppm`, and
`code.sh` puts poppler on Claude Code's PATH if it is there. The file is
`Release-26.09.0-0.zip`, 43,709,956 bytes, SHA-256
`7a6f256a0ddf7536182246a5733331bf4677cbcc34f4663774947ad34556c8d0`, from release v26.09.0-0
of `github.com/oschwartz10612/poppler-windows`. Unpack it into `tools/poppler/` so that
`tools/poppler/poppler-26.09.0/Library/bin/pdftoppm.exe` exists (0.13 GB unpacked). In Git
Bash, from the repository's folder (the commands the file on the project's PC came by):

```
mkdir -p tools/poppler && cd tools/poppler
curl -L -o Release-26.09.0-0.zip https://github.com/oschwartz10612/poppler-windows/releases/download/v26.09.0-0/Release-26.09.0-0.zip
sha256sum Release-26.09.0-0.zip
# 7a6f256a0ddf7536182246a5733331bf4677cbcc34f4663774947ad34556c8d0 *Release-26.09.0-0.zip
unzip -q Release-26.09.0-0.zip && cd ../..
tools/poppler/poppler-26.09.0/Library/bin/pdftoppm.exe -v
# pdftoppm version 26.09.0
```

- Without it every mode still runs. When asked to read a PDF, the model is told that the
  file cannot be opened. Pictures still work.
- Check with `code.sh`'s own test:

```
for bin in tools/poppler/poppler-*/Library/bin; do [ -x "$bin/pdftoppm.exe" ] && echo "$bin"; done
# tools/poppler/poppler-26.09.0/Library/bin
```

### Everything else: nothing to make

The scripts also open:

- `code-mcp.json` and `app/claude/tools-server.mjs` (both in git), through `node`. The web tools need an
  internet connection.
- `~/.claude/settings.json`, only to reuse its status line if it has one.
- Files that the scripts make themselves: `results/cache/code.log` (the engine's log of each
  session: counts and seconds, never what was said), and `.git/rig.lock` and `.git/rig.queue` (the lock).

## 7. The first launch

Double-click `Keyhole.cmd` (in the release, `Keyhole.exe`): one window that starts the engine
itself, with the model file, mode, effort, context and folder chosen on its Start page, and shows where the
model's experts will sit under those choices. The Start page lists only the model files that are on this PC; where
there are none it says **No models detected**, with the folder it looked in and **Go to Models**, where the files
are downloaded (step 4). The first time, the app reckons this PC's defaults (the RAM to lock, the VRAM, the longest
context) from its RAM and its GPU's memory and shows each in its field. `docs/app.md`, "Starting it: the Keyhole app", is
its guide. It starts the engine as `chat.sh` would (`node app/engine/modes.mjs WORD` prints the
command a start of WORD runs), under the same rig lock, and runs `code.sh` for Claude Code, so
each mode's flags and the switches below are the scripts'.

### The launch scripts' switches

Each one, when it is not set, leaves the scripts as they were; the app sets them from its
choices, and a terminal can set them too.

| Switch | Script | What it does | When unset |
|---|---|---|---|
| `KEYHOLE_CTX` | `chat.sh` | the context of any word (above 131,072 only Qwen4-35B-A3B's words, which then keep the keys and values in 16 bits) | 32,768 |
| `KEYHOLE_MODELS` | `chat.sh` | the folder that holds the model folders | `models/` beside the scripts |
| `KEYHOLE_IQ4` | `chat.sh` | where `qwen-lean`'s 4-bit copies are | `results/cache/qwen-lossy/iq4-finer` |
| `KEYHOLE_FIXED8` | `chat.sh` | where `qwen-fixed8`'s file of the 8-bit file's always-used tensors is | `results/cache/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf` |
| `KEYHOLE_LORA` | the engine, for Qwen3.8-Flash-Next and Qwen4-35B-A3B (any of their words; the scripts pass it on), each with an adapter made for its own tensors; the app has a setting for each model | one LoRA adapter in llama.cpp's GGUF format, merged into the weights at the load (`docs/modes.md`, "A LoRA adapter") | none |
| `KEYHOLE_SIMD` | the engine (and `kbench`, `rigprobe`) | `avx2` or `scalar`: the CPU's kernels with AVX2 (and FMA and F16C) or in plain code on a processor that has more, to check those paths; the same bits, slower ([results/avx2.md](../results/avx2.md)) | the best the processor has: AVX-512, else AVX2, else plain code |
| `KEYHOLE_POOL_PIN=1` | the engine | the CPU's pool a worker for each core but one, each pinned to its core's first thread and polling for work between calls, on a processor with two threads a core: 6% more written and 4.5% more read on a Ryzen 9 5900X; the same bits ([results/rx9070xt-host.md](../results/rx9070xt-host.md)); no faster on the reference PC | the processor's threads but four and the caller's, three of them polling |
| `KEYHOLE_RIG_HELD=1` | `chat.sh` | the caller holds the rig already (a check inside a job of `rig.sh`): no lock is taken | the lock is taken |
| `KEYHOLE_RAM_GB` | `chat.sh` | the RAM for experts, in GB | 24; 16 for the 4-bit and 5-bit words of Qwen4-35B-A3B (17 for `qwen4-35b-q5kxl` and `qwen4-35b-q6kxl`) |
| `KEYHOLE_HEAD=0` | `chat.sh` | `qwen`, `qwen-exact` and the Qwen4-35B-A3B words without the drafting head: its VRAM goes to experts, slower, and for the never-waiting words a little nearer exact | with it, where its file is |
| `KEYHOLE_VISION=0` | `chat.sh` | served without the vision file: no pictures | with it, where the file is |
| `KEYHOLE_ENGINE` | `chat.sh` | the program it runs (`code.sh` sets it to `bash`, to run itself under the rig) | `engine/target/release/keyhole-engine.exe` |
| `KEYHOLE_COMMAND` | `chat.sh` | the engine's command: `chat`, or `serve` (`serve.sh`), or `code.sh` | `chat` |
| `KEYHOLE_DRY` | `chat.sh`, `code.sh`, `refresh.sh` | anything set: print what would run, take no rig, read no model | the command runs |
| `KEYHOLE_BAR`, `KEYHOLE_HALVES`, `KEYHOLE_WARM`, `KEYHOLE_TABLE`, `KEYHOLE_HEAD_LIST` | `chat.sh`, Qwen4-35B-A3B's words | the settings those words start the engine with: the experts' VRAM not mapped for the CPU (`KEYHOLE_BAR=0`), a checking run in one piece (`KEYHOLE_HALVES=0`, the 4-bit and 5-bit files), the GPU's cache warm-up (`KEYHOLE_WARM=64`, the 8-bit files; `KEYHOLE_WARM=share`, the 4-bit and 5-bit files: only in the runs where the CPU computes a fifth of the picks or more, as a long context leaves it), the embedding table in RAM (`KEYHOLE_TABLE=1`), and the head drafting over the first 65,536 tokens of the vocabulary (`KEYHOLE_HEAD_LIST=65536`, `0`: all of it); each can be set to another value | as given here |
| `KEYHOLE_DEEP`, `KEYHOLE_SURE`, `KEYHOLE_SURE_DRAWN`, `KEYHOLE_FEW` | `chat.sh` and the app, the 4-bit and 5-bit words of Qwen4-35B-A3B with the drafting head | beside `--draft 8`: drafts past the third only while the head's confidence stays at this or above (`KEYHOLE_DEEP=0.9`), the first three while it stays at 0.5 or above (`KEYHOLE_SURE=0.5`; `KEYHOLE_SURE_DRAWN=0.5` where a reply's text is drawn; the engine's own floors, 0.7 and 0.8, were set where a draft taken back costs reads from the drive; [results/qwen4-35b.md](../results/qwen4-35b.md), "The head's floor on the files VRAM and RAM hold"), and only the logits a pick needs sent into RAM (`KEYHOLE_FEW=1`; `0`: every logit, the same tokens; [results/qwen4-35b.md](../results/qwen4-35b.md), "The logits a pick needs sent into RAM alone") | as given here |
| `KEYHOLE_REJECT` | `chat.sh` and the app, Qwen4-35B-A3B's exact words with the drafting head; the engine with any head | `1`, where a reply's text is drawn: each draft drawn from the head's ten most likely tokens and kept by rejection sampling: the reply is distributed as without it, but a seed gives another text; some 2.5% more written on the same passes, inside the spread of direct runs ([results/qwen4-35b.md](../results/qwen4-35b.md), "The head's drafts kept by rejection sampling, built"). `0`: the head's most likely token, kept where the draw takes it | `1` for those words; off in the engine unless set |
| `KEYHOLE_KV16` | `chat.sh`, `qwen-lean` | `1`: the attention's keys and values in 16 bits, half the bytes a position, a little further from exact | set by `qwen-lean`, and by the Qwen4-35B-A3B words past a context of 131,072 |
| `KEYHOLE_KVRAM`, `KEYHOLE_KVRAM_SLOTS` | the engine, for Qwen4-35B-A3B and Qwen3.8-Flash-Next; `chat.sh` and the app set `KEYHOLE_KVRAM=1` for Qwen4-35B-A3B's exact modes past a context of 131,072 | `1`: past the cache's rows (`KEYHOLE_KVRAM_SLOTS` blocks of four positions a sparse layer, 20,480 unless set), the old positions' keys and values in RAM and no more experts out of VRAM for them; exact. Its RAM, 3.69 GB at a context of 262,144 in 16 bits, is taken from `--ram-gb` ([kv-ram.md](../results/kv-ram.md), "Ported"). `0`: off | every position's keys in VRAM (but `qwen4-35b-q4` past 131,072) |
| `KEYHOLE_SPARE_GB` | `chat.sh`, `code.sh` | the GPU memory the engine leaves free for other programs when it loads, in GB (the app's "Room left on the GPU for other programs"); `0.5` is the engine's own default, which the gates use | 0.6 |
| `KEYHOLE_CLIENT` | `code.sh` | `chat`: Keyhole's chat window; `none`: no client, the engine alone while the caller keeps the script's standard input open (the app) | Claude Code |
| `KEYHOLE_MCP` | `code.sh` | the name of one stdio MCP server of `~/.claude.json`, given to Claude Code ([app.md](app.md), "An MCP server") | none |
| `KEYHOLE_NODE` | `code.sh` | the Node.js that runs the tools' servers (the release carries its own in `runtime/`) | `node` on the PATH |
| `KEYHOLE_SERVED=1` | `code.sh` | Claude Code alone, on an engine that runs already on `KEYHOLE_PORT` (the app's): no rig, no server, the engine's own context; an error stays on the screen until a key is pressed | the engine is started |
| `KEYHOLE_PORT` | `code.sh` | the engine's port | 8080 |
| `KEYHOLE_SHED` | `code.sh` | the mark from which stale parts of a session leave the prompt, `0` for none | `0` (none) |
| `KEYHOLE_SHED_WHOLE` | `code.sh` | how many of a session's last steps a shed leaves whole at most; of those the engine keeps only as many as leave 4,096 tokens or fewer out of their short form (`engine serve --shed-whole-tokens`), the newest always | 2, or 4 at a context of 131,072 |

The engine itself reads `KEYHOLE_THINK` (one cap on a reply's thinking at every effort, `0` for
none), which the app's setting "Thinking cap" sets, and `KEYHOLE_LEND=N` (a long prompt read in
pieces of up to N positions whose rows lend their VRAM to experts), which no launcher word and no
setting of the app sets: the reply after such a read was slower ([modes.md](modes.md), under
exact). `KEYHOLE_LOOP_GUARD=0` turns off the server's guard against a reply that only repeats
itself, which is on otherwise ([architecture.md](architecture.md), "The server and its two APIs").
`KEYHOLE_SCRATCH_RAM=0` turns off what is on otherwise, since 2026-12-07: the
GPU taking the store's RAM as its own, so that a long read's scratch is copied from RAM by the card's
copy engine and not packed by the CPU, where VRAM holds less than a third of the experts: Qwen4-35B-A3B's
4-bit-experts file only, with 16 GB of RAM or more. Its output is the same to the bit. Nothing is
taken at the load, which is as fast as without it: the first long read where VRAM holds that few
experts has a thread of its own take 13.9 GB of the store's RAM for the GPU, in some 5 s beside the
read, and 198 MB of VRAM's spare go to the copy engine's rooms then; that read's pairs of pieces,
and a reply written while the thread still runs, are some 5% slower, and the pieces after it some
7% faster than without it ([results/qwen4-35b.md](../results/qwen4-35b.md), "The scratch's RAM taken when a read first
needs it").

Why the scripts leave 0.6 GB of the GPU's memory free, where the engine alone leaves 0.5: the
engine makes at its load the memory a session takes later, so what it leaves stays free while it
runs. It once grew by some 0.6 GB after its load, and the 1.2 GB the scripts left before were some
0.6 once a session's first reply was written; 0.6 from the start holds 191 experts more of
Qwen4-35B-A3B's 4-bit-experts file in VRAM, and 122 of Flash-Next's (`results/qwen-vram.md`,
sections 6 and 7). A browser's first seconds with a video page take 1.2 GB, and beside an engine
that left 0.5 GB another program can take 1.07 GB before the engine's memory is moved out and its
writing stalls (tokens of up to 2 s). A program that needs more than that beside the engine (a
game, a video, many heavy tabs) is better closed before a start, or given more room in the setting
(1.2 GB holds 340 experts of the 4-bit-experts file fewer than 0.6).

An engine is ended by asking it first: the scripts make the file `KEYHOLE_STOP` names, the engine
then leaves its GPU nothing to wait on and ends, and only what still runs 3 s later is ended hard
(Ctrl+C in a terminal asks the same way, and a second Ctrl+C ends it at once). An engine ended in
the middle of its GPU work often made Windows reset the GPU (`results/qwen-vram.md`).

### Start

On the Start page choose the model, the effort, the context and the folder to work in, then
**Start**. The chat window shows the model loading and what follows; it asks before commands
itself. **Open in Claude Code** opens a terminal with Claude Code in that folder, on the engine
the app runs. `docs/app.md` is the guide, with what to look at if no window comes.

### The first minute

1. If another job holds the rig, the app waits for it and says so, and goes on once it ends.
2. The load took 15 s in the first records and 23.6 to 25.0 s in later ones (`results/client.md`,
   "Claude Code on Qwen3.8-Flash-Next"; `results/qwen-q8.md`, "What memory holds"). The side
   panel reads "loading", then "ready", with the model, the mode and what memory holds (about
   3,100 experts in VRAM when the scripts left 1.2 GB to other programs: 3,125 at a context
   of 32,768 and 3,014 at 131,072 in `results/qwen-vram.md`, "The spare").
3. Claude Code's first request is about 1,300 tokens (its system prompt and tools), and the
   engine reads it in 13 to 17 s. While the engine reads a long prompt, Claude Code gets no text
   for up to about 10 s. That is expected.
4. Then it writes, with tok/s on the side panel. Later requests keep what the context already
   holds, so only their new tokens are read.

Check while a session runs, or after it. The engine's log is emptied at each start of the engine.
The app keeps each conversation's lines beside it (`%LOCALAPPDATA%\Keyhole\chats\ID.log`, deleted
with the conversation); a session of Claude Code's needs the log copied before a restart if it is
to be kept:

```
grep ^msg_ results/cache/code.log               # a line a request: prompt tokens, kept, run in s, written in s = tok/s, finish_reason
python -I lab/logparts.py results/cache/code.log   # the session's speed by context length
```

### Modes

- **`qwen`** (the default): never waiting, with the model file's own weights, and with the
  drafting head where its file is (`KEYHOLE_HEAD=0` turns it off). About 46 to 47 tok/s written in
  Claude Code sessions (42 without the head) and 60 to 61 on a code reply (51 without); measured
  in `results/now.md`. Its text differs from exact: the most likely token is the same at 233 to
  244 of 249 positions.
- **`qwen-lean`** (experimental): `qwen` with the lighter weights from step 6 and the
  attention's keys and values in 16 bits. 46 to 47 tok/s on short replies. The copies alone
  move a code reply about as far from exact again as never waiting does (mean KL 1.37e-2
  against 1.5e-2).
- **`qwen-exact`**: exact, with the head drafting further tokens (the same text; in a
  scripted session 22% faster than without the head at temperature 0, and 6% drawn as the
  server draws: `docs/qwen4-mtp.md`, section 14). About 23 tok/s on short replies. It needs the
  head's file.
- **`qwen-fixed8`** (experimental): `qwen` with the 100 tensors every token uses in 8 bits, from
  the file of step 6. `qwen`'s speed (39.0 tok/s where `qwen` wrote 39.9 on the same short
  reply), and nearer the 8-bit file's output than `qwen-exact` is (`results/qwen-mixed.md`). It
  needs that file.
- **`qwen-q8`** (experimental): exact, from the 8-bit file of step 4, without the head: the
  model with its experts in 8 bits, to compare with the 4-bit file. About 8 tok/s written in the
  chat window, half of `qwen-exact`'s, and about 20 s to load: an 8-bit expert takes twice the
  bytes, so memory holds half as many and a token reads three times as many from the SSD
  (`results/qwen-q8.md`). It needs the 8-bit file.
- **The Qwen4-35B-A3B words** (step 4), another model of the same architecture: `qwen4-35b` (never waiting) and
  `qwen4-35b-exact` from the 8-bit file, `qwen4-35b-q4` from the file with its experts in IQ4_NL made on this PC,
  `qwen4-35b-iq4xs`, `-q4km`, `-q4kxl`, `-q5km`, `-q5kxl` and `-q6kxl` from unsloth's UD files, and
  `qwen4-35b-unc` and `qwen4-35b-unc-q8` from its uncensored copy. All but the first are exact, with the drafting
  head where its file is. 73 to 80 tok/s on short replies from the 8-bit file, 104 to 135 from the 4-bit and
  5-bit files (the same reply, with every token's logits kept: [modes.md](modes.md), "Qwen4-35B-A3B's words, by
  file"). Each needs its files; its vision file is for pictures.

### Efforts

- **default**, which is medium on this model, and **medium** (the app's default too): the server closes a reply's
  thinking at 2,048 tokens, or at half of the reply's room if that is less.
- **low**: closed at 1,024. In a session of 57 requests, this closed the thinking of 16
  replies, and the tool calls of those replies failed more often (5 of 14, against 6 of 41).
- **high**: closed at 4,096. The window calls it several times slower.
- **xhigh** and **max**: closed at 8,192 and at 16,384 (the app gives such a reply twice that room: [modes.md](modes.md),
  "Effort"). No session or task has run at either.

### Contexts

The default of the scripts is 32,768 tokens. The others are 49,152, 65,536, 98,304 and 131,072, and for
Qwen4-35B-A3B's modes 262,144, with the attention's keys and values in 16 bits (`docs/modes.md`,
"16-bit keys and values"). The app's is "auto": the longest context whose keys and values fit in 45% of the card,
131,072 on a 16 GB card ([app.md](app.md), "Defaults from this PC"). The longest reply is a quarter of the context.
A larger context costs speed only as it fills: when full, it is 2, 5, 11 and 21% slower than the default (2,426,
2,129, 1,510 and 893 experts left in VRAM, against 2,748; Flash-Next, `results/client.md`, "A choice of
context"). A context read from zero goes at the speed of any prompt, 109 to 155 tok/s in the later records; none
of 131,072 tokens was read (`docs/modes.md`, "Context").

## 8. What can go wrong

These are the problems the records show happening.

**The app waits for the rig, or a terminal stays at `waiting for the rig ...`.** Another launcher (`chat.sh`, `serve.sh` or `code.sh`) holds the lock, or one
that ended abnormally left it behind. `chat.sh` does not clear a lock left behind (`rig.sh`,
the queue of jobs, does so after 12 minutes). Once a lock left behind blocked every job for
12 minutes. See who holds it:

```
cat .git/rig.lock/who        # owner, since HH:MM:SS: code.sh
```

If no launcher is running, remove it with `rm -rf .git/rig.lock`.

**`the server ended before it answered`, after five lines of the log.** The engine stopped
while loading. Usually a file it opens is missing: the model's parts (step 4), the warm-up
file (step 6), or the head's file for `qwen-exact`. Run the checks of those steps.

**`qwen-lean needs the 4-bit copies in results/cache/qwen-lossy/iq4-finer`.** Make them
(step 6), or pick `qwen`.

**`qwen-q8 needs the model's 8-bit file, both parts, in models/Qwen3.8-Flash-Next-GGUF`.**
Download it (step 4, "The 8-bit file"), or pick another word.

**The context fills.** Claude Code shortens the conversation into a summary by itself and
goes on. At 65,536 this took about 9 minutes in one session:

- the first summary was cut at its room after 147 s;
- Claude Code tried again with a shorter request (207 s);
- it read the new context of 18,513 tokens (134 s).

In that session, 18 requests that asked for more room than was left were refused, and Claude
Code sent each again smaller. You do not need to do anything. A single prompt larger than
the whole context is refused in the API's words, `prompt is too long: 40052 tokens > 32767
maximum`. For long work, pick a larger context at the next launch.

**Replies are slower than the numbers above, and the app's "Memory" line (the Engine screen)
shows fewer experts in VRAM or a smaller GB budget.** Another program is drawing on the GPU. One
evening a browser was enough to make the GPU's part about 20% slower. The VRAM the driver
gives also moves: 15.46 GB on one load and 15.86 GB on another, which is 2,748 or 2,891
experts in VRAM. The engine sizes VRAM when it loads, so close the programs that use the GPU and launch
again.

**The log says `VRAM had no room for ... bytes ... until 4.5 s and 4 tries later`.** A program that
has just ended gives its VRAM back over some seconds (the card's use fell from 16.1 GB to 8.65 GB
about 2 s after an engine ended, and to 1.4 GB a second later). A load that finds the card full waits
for it, trying again every quarter second for ten seconds at most, and says how long it waited; past
that it stops with the bytes and the place in the engine that asked for them. Wait a few seconds after
another engine or a program that used the GPU ends, and launch again.

**The load takes longer and the log says `RAM: 21.9 GB locked of the 24.0 asked for, after
22.1 s of asking`.** To lock the experts' 24 GB the engine asks Windows for 25 GB of working
set, and Windows refuses while that much is not free: right after another engine ended (about
5 s), or because other programs hold RAM. The engine then asks again for up to 10 s and after
that takes less room, a GB at a time, down to 18 GB; the session runs with fewer experts in RAM
and is a little slower. To get all 24 GB, close what holds RAM and launch again.

**The app's "Memory" line says the experts in RAM are not locked ("Windows may page them
out").** The log's load line then ends in `(NOT locked)`: not even 18 GB could be locked. In
`results/qwen-check.md`, before the engine asked again, an unlocked session's first reply wrote
at 26.3 tok/s where the records have 30.8, and its prompts took 51 s to read where the records
took 43. Close what holds RAM and launch again.

**`qwen4-35b-q4 needs the file with the experts in 4 bits, ...` or `qwen4-35b-unc needs ...`.** Those files are made on
this PC (step 4, "Qwen4-35B-A3B"): make them on the app's Models screen or with `keyhole-engine make`, or pick a word
whose file is downloaded.

**The app's Start page says "No models detected".** No file the engine can start is in the folder it looked in (named
on the page). Download one on the Models screen, or change the folder there to the one that holds them.

**Asked to read a PDF, the model says it cannot open the file.** Poppler is missing. Do
step 6 and run its check.

**Everything works, but much slower than the numbers above.** The PCIe slot may run at Gen1:
with the BIOS on Auto, uploads to the GPU were 7 times slower. This check builds a second
program (`rigprobe`) and writes its numbers into the ignored `results/cache/`:

```
cargo run --release --manifest-path rigprobe/Cargo.toml -- --only gpu --out results/cache/rig-mine.json
# gpu: AMD Radeon RX 7900 GRE
# gpu: upload via direct memcpy, ...: ... GiB/s (...), readback ... GiB/s
```

Near 3 GB/s means Gen1, and near 20 GB/s means Gen4. The project's PC at Gen4 gives
19.1 GB/s, which prints as 17.8 GiB/s.

If it shows Gen1, set the slot to Gen4 in the BIOS.

## Not recorded

A new reader cannot do the following from the repository today, or the records do not say:

1. **How the warm-up file was made.** It holds the routing of 1,200 tokens, recorded by the
   engine's `--learn` on the first article of the WikiText-2 test set (`lab/qkeep_texts.py`,
   `lab/qhot.py`). The command that recorded it is not in the records, and neither is its
   prompt file. Today `engine run ... --learn` itself needs a warm-up file to start, so no
   recorded command can make the first one. That is why the repository carries the file
   (`engine/fixtures/qwen-warm-wiki-1200.bin`).
2. **How the tools of step 1 are installed**, and the versions of Git for Windows, Rust,
   Node.js and PowerShell 7. Only Claude Code (2.1.332), Python (3.12) and the GPU driver
   (26.11.2) are recorded. The project's PC also has Visual Studio's C++ build tools, which
   the Rust MSVC toolchain needs to link. Whether a smaller install is enough is not recorded.
3. **What Claude Code asks the first time it runs on a new PC**, started as `code.sh` starts
   it (`--bare`, `ANTHROPIC_API_KEY=local`, `ANTHROPIC_BASE_URL` pointing at the engine):
   signing in, accepting the key, trusting the folder.
4. **How long the 102 GB download takes**, and how long a first build takes when Cargo still
   has to download the crates.
5. **Pinned versions of the Python packages.** The lab environment above installs the latest. The
   project's PC has torch 2.15.0+cpu, numpy 2.5.5 and huggingface_hub 2.4.0.
6. **Any other GPU, driver, drive or RAM size.** Only the project's PC was tested.
7. **This guide was not followed on a fresh PC.** Every step that needs a download, a build,
   the model or the GPU was taken from the scripts and the records, not run again.
