# Chats kept on the drive (`KEYHOLE_SAVED=DIR`, off unless set)

What the engine has read of a conversation (each position's keys and values, the recurrent layers' state) lives in the
GPU's memory and is gone once the engine ends or other conversations take its place. The chat is then read again: 62 s
for the 125,000 tokens below on the reference PC. With `KEYHOLE_SAVED` the engine writes it to the drive, and takes it
back when the chat goes on. The app has it as a setting, **Keep long chats ready**, off by default
([docs/app.md](../docs/app.md), "Long chats kept ready").

Measured on 2026-12-23 on the reference PC (`results/rig.json`), with the files on its Fanxiang S790 2TB drive (PCIe 4,
NTFS), UD-IQ4_XS in exact mode with its drafting head and the app's switches.

## What it does

- **Which chats.** A request names its chat with `keyhole_chat`, up to 64 letters, digits and hyphens, as the app's own
  requests do. A conversation without a name (another program's) is never written. A chat that would be read again in some
  3 s (2,048 to 8,192 tokens, by the speed of the last long read) is not written either. One entry more holds what every
  chat begins with, the tools and the system text, where no other entry has it.
- **When.** After two minutes without a request, before the context is given to another chat, and as the engine ends (20 s
  at most). Only what the drive lacks is written: the positions since the last save, and the states it has not. A save
  gives way to a request that comes meanwhile, and goes on at the next.
- **Taken back** where a prompt goes on from the entry 1,024 tokens further than from what the engine still holds, up to
  the last state at or before the place where the two part. So a chat whose last message was changed is taken back too,
  up to that message. An entry also says which model files and which layout it is of, by the files' lengths and a hash of
  4 KB at 64 places of each: another file's entry is never taken.
- **Room.** `KEYHOLE_SAVED_GB` (20) at most, and 10 GB of the drive stay free; the entries used longest ago leave first.
  An entry's index is written last and taken away first, so files cut short by a power failure are cleared at the next
  start.
- **While it runs.** `POST /keyhole/saved {"gb": N}` sets the room, or with 0 stops keeping, with the context as it is;
  `POST /keyhole/forget {"chat": ID}` drops one. Both answer this PC's own programs alone.

`engine/src/qwen4/saved.rs` has a context as bytes of files and back, `engine/src/server/saved.rs` the entries.

## Size

| Model, context | keys and values | 100,000 tokens |
|---|---|---:|
| Qwen4-35B-A3B, past 131,072 | 16 bits | 2.7 GB |
| Qwen4-35B-A3B, up to 131,072 | 32 bits | 5.0 GB |
| Qwen3.8-Flash-Next, 32,768 | 32 bits | 6.1 GB |

These are the engine's own figures at its start (its log's line "chats are kept on the drive"), five states of 66 MB
(Qwen4-35B-A3B) among them.

## Time

**At the app's settings** (a context of 262,144, 14 GB of RAM for experts, the VRAM the driver gives, experts moving), a chat
of 125,193 tokens, the documents of this repository: read in 62.0 s; the engine stopped and started; taken back in 0.91 s,
the next message answered 2.12 s after it was sent; once more, 1.00 and 1.86 s.

The same chat, a little later (125,489 tokens), with 5 GB of VRAM for experts and none moving (`--still --vram-gb 5`), so
that two runs of the same text can be compared; the engine is stopped and started between the chat's messages:

| | One engine | Stopped and started before each message |
|---|---:|---:|
| the first message, 125,489 tokens read | 74.9 s | 75.5 s |
| the second (125,571 tokens), at the client | 0.69 s | 2.09 s, of which 1.00 s for 3.15 GB from the drive |
| the third (125,656 tokens) | 0.58 s | 1.91 s, of which 0.99 s |
| the engine's end, the chat written | 1.1 s | 9.8 s the first time (3.15 GB in 8.60 s), then 1.6 and 1.5 s (0.16 GB in 0.6 s) |

The three replies are the same in both, word for word. A chat of 24,382 tokens at the same settings: 0.72 GB written in
0.25 s, taken back in 0.20 s.

**Pictures are not encoded again.** A request carries all of a chat's pictures, and the server encoded each one that was
new to it, 0.43 s for one of 988 tokens, before it looked at what it held: after a start, all of them. Now only a picture
that the read comes to is encoded (`Server::rows_from`, `engine/src/server/pictures.rs`). A chat with eight pictures (7,904
of its 10,833 tokens, a context of 65,536) was answered 4.69 and 4.58 s after a start before, 3.8 s of them the pictures',
and 1.23 and 0.78 s since; its six replies are one engine's, also where the last message was changed for one with a ninth
picture, and where the chat's file was deleted under the running engine, which then read the chat and encoded all nine.

**The first save of a long chat is as fast as the drive.** This drive writes slowly after a pause: the same 3.2 GB in the
same pieces, from memory with no engine, took 6.97 s (0.3 to 0.7 GB/s), and 1.81 s right after (5.1 to 5.8 GB/s past its
first 0.8 GB).

**Two things that made it slow, mended.** Written through the system's file cache, the chat of 24,000 tokens took 3.48 s
(1.27 GB, a context of 65,536): on this drive the cache gave 0.6 to 2.3 GB/s where unbuffered writes of 4 MB by several
threads gave 5.1 to 5.6. And past the 81,920 positions whose keys the GPU's cache holds (`KEYHOLE_KVRAM`), each block of four
positions was copied by a command of its own from wherever it lay: 13,000 tokens took 1.23 s, and 0.23 s now that one kernel
gathers a chunk's blocks (`k::save`, `qwen4_kernels/kvram.rs`).

## The same bits

- **Inside one run** (`engine run` with `KEYHOLE_SAVED_PROBE=1` and `KEYHOLE_PARK_PROBE=FILE`: the context after the prompt
  written out, another conversation read in its place, then the first taken back; `--still --vram-gb 9`, the 200 tokens
  after forced to the same text). The logits of all 200, 198,678,012 bytes, are those of a run that kept its context: after
  1,354 positions, and after 5,300 with a cache of 1,024 blocks (`KEYHOLE_KVRAM_SLOTS=1024`), so past it.
- **Served, with the engine stopped and started before every message** (24,375 tokens, a context of 65,536): four replies of
  four the same as one engine's.
- **Every way back** (chats of 12,600 to 13,700 tokens with four tools, at a context of 65,536, and at 262,144 with a cache of
  2,048 blocks, so past it): after another chat took the context, with a picture in the chat, after the last message was
  changed, after a start, and five replies of five were those of the same chat alone, in both. A new chat went on from
  another's tools and system text (905 of its 938 tokens). A deleted chat's files were gone at once and did not come back.
- **After a compaction** (a chat of 24,843 tokens whose older part a summary replaces, 8,780 tokens then, as the app makes
  room; a context of 131,072): the copy on the drive went from 1.39 GB to 0.63 at the next save, the chat was taken back after
  another one and after a start in 0.16 and 0.17 s, and five replies of five were those of one engine that kept nothing. In the
  app a chat of 122,641 tokens was made one of 10,795 in 21.0 s with the setting on, went on, and was kept as it then was.
- **Switched on in the middle of a chat** (35,718 tokens): the save began two minutes later, a message came while it was
  under way and was answered in 0.20 s, as without a save, the rest was written as the engine ended, and the next engine
  went on from it: four replies of four the same.
- **Qwen3.8-Flash-Next**, exact with its drafting head (3,478 tokens): both replies the same, 0.46 GB taken back in 0.20 s,
  the message answered after 1.71 s where the read took 15.8.

## Not checked

Linux beyond the build and the unit tests; a drive that is not an SSD; a chat of a full context of 262,144 (some 6.6 GB);
the drive running full in the middle of a save (the room is looked at before, and a write that fails drops the entry and
says so in the log).
