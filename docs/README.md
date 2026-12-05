# The documentation

What each page is for, and whether it says how things are now or how they came to be. Numbers of
the day are in [results/now.md](../results/now.md); a page here that disagrees with it is out of
date there.

| Page | For | Kind |
|---|---|---|
| [setup.md](setup.md) | Installing, downloading the models, building, the first run, every launcher variable | how things are |
| [app.md](app.md) | The app and the chat window: what each screen and setting does | how things are |
| [modes.md](modes.md) | The modes (`qwen`, `qwen-exact`, `qwen-lean`, ...): what each does to speed and to the output | how things are |
| [architecture.md](architecture.md) | How a token is computed, GPU, CPU and drive, with the file that does each part | how things are |
| [benchmarks.md](benchmarks.md) | The numbers of record with their commands and inputs | how things are |
| [limits.md](limits.md) | What it cannot do, and what was never tried | how things are |
| [negative-results.md](negative-results.md) | What was tried and did not pay, with numbers: read it before proposing an idea | record |
| [qwen4exp.md](qwen4exp.md) | Qwen3.8-Flash-Next's architecture as the engine reads it | reference |
| [qwen4-mtp.md](qwen4-mtp.md) | The drafting head: its layer, the checking run, what was measured | reference, long |
| [qwen4-vision.md](qwen4-vision.md) | Pictures: the vision part and how its rows join the text | reference, long |
| [qwen4-35b.md](qwen4-35b.md) | Qwen4-35B-A3B, Flash-Next's architecture smaller: what differs, its chat format, its gate | reference |
| [quants.md](quants.md) | unsloth's GGUF files of Qwen4-35B-A3B (UD-IQ4_XS, UD-Q4_K_M and _XL, UD-Q5_K_M and _XL, UD-Q6_K_XL): what they hold, how close and how fast each is, how to run them | how things are |
| [check-links.mjs](check-links.mjs) | `node docs/check-links.mjs`: checks every relative link and anchor of the tracked Markdown files as GitHub reads them; run it after changing a page | tool |
| [prior-art.md](prior-art.md) | Who had each idea first, with sources | reference, very long: search it |

Outside this folder: [README.md](../README.md) (the front page), [AGENTS.md](../AGENTS.md) (where
to start working on it), [CONTRIBUTING.md](../CONTRIBUTING.md) (the rules and the gates),
[results/README.md](../results/README.md) (how the records are written and repeated),
[results/archive/](../results/archive/README.md) (the records of models the engine no longer runs:
gpt-oss, Ornith-1.5 and the first OLMoE studies, kept as written; their scripts are in
[lab/archive/](../lab/archive/README.md)).
