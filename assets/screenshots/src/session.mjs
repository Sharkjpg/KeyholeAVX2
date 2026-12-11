// The lines of a real session's log that the app's panels read, for the README's pictures (capture.mjs, which has the
// scripted engine say them: app/tests/fake.mjs, FAKE_LOG): the load's (the experts in VRAM and RAM, the VRAM used, the
// RAM locked, the drive's rate, the drafting head) and each request's (its line of record, its writing by kind, the
// tiers its picks came from and the head's passes). They are counts and timings: the engine's log holds no word of a
// conversation.
//
//   node assets/screenshots/src/session.mjs LOG > assets/screenshots/src/session.log
import fs from "node:fs";

const KEPT = [/^loaded in [\d.]+ s: \d+ experts in VRAM/, /^\s*VRAM: [\d.]+ GB used of a budget/, /^\s*RAM: [\d.]+ GB locked/, /^\s*the drive: [\d.]+ GB read/,
    /^\s*writing with the head: at most \d+ drafts a pass/, /^serving \S+ on /, /^msg_\d+: \d+ prompt tokens, /, /^\s+msg_\d+: written by kind: /,
    /^\s*the \d+ tokens written before this prompt: /, /^msg_\d+: the thinking reached its cap/];
const lines = fs.readFileSync(process.argv[2], "utf8").split(/\r?\n/).filter(line => KEPT.some(kind => kind.test(line)));
// One engine's session: from its last load on.
const from = lines.findLastIndex(line => line.startsWith("loaded in "));
process.stdout.write(lines.slice(Math.max(from, 0)).join("\n") + "\n");
