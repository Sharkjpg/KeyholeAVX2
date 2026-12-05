# The archive of lab scripts

Scripts of models the engine no longer runs, and of the first studies. The engine today runs
Qwen3.8-Flash-Next and Qwen4-35B-A3B (with its uncensored copy) only. Nothing current imports or
runs these files. They are kept as they were: the commands and paths in them (and in the records
of [../../results/archive/](../../results/archive/README.md) that cite them) name the layout of
their time and may no longer work. For example, `lab.py` finds the repository's root as its own
folder's parent, which is now one level too high.

| Script | Model | What it does |
|---|---|---|
| `lab.py` | OLMoE-1B-7B | the first harness: a trick that reads fewer weights, scored against exact OLMoE-1B-7B |
| `tricks.py` | OLMoE-1B-7B | the tricks `lab.py` scores, one class an idea |
| `frontier.py` | OLMoE-1B-7B | the sweep of bytes read a token against how far the output moves (`results/archive/frontier.csv`) |
| `routing_stats.py` | OLMoE-1B-7B | how OLMoE spreads its routing weight, and how concentrated its expert use is |
| `memfit.py` | gpt-oss-120b | whether this PC really gives the memory a tier simulation assumes (13.2 GB of VRAM was gpt-oss-120b's hot set and fixed weights) |
| `qwen27-mtp.sh` | Qwen3.8-27B | the 27B in VRAM on llama.cpp, with and without its own drafting head |

Three scripts about gpt-oss stay in [..](..) because current scripts read them as text:
`sim.py` and `tiersim.py` (the tier rules; `qkeep_texts.py` and `qquality.py` use them as sample
files) and `same.py` (`qkeep_texts.py`).
