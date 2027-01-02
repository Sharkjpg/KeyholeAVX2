// An engine that says what a script says, for the checks of the chat window that need no model: the host's
// self-check (app/tests/host.mjs) and the page's (app/tests/page.mjs). It speaks the part of the engine's Messages
// API that the host uses, on 127.0.0.1.
import http from "node:http";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

/** Starts it. A reply in `script` is its blocks ({thinking}, {text}, or a call: {name, input}, or {name, json} for
 *  arguments as written), with `stop` if that is not the usual one, `slow` (ms before each block and between the
 *  pieces of a text), `tokens` (what its usage says it wrote, 10 unless it is set) or `refuse` (the words of a
 *  refusal). A request for a summary is answered with `summary`, a reply of the same kind ("THE SUMMARY" unless
 *  it is set). A reply's stream carries the id `msg_N`, N the number of requests served so far, as the engine's
 *  does and as its log names the request. A check that must see a state for as long as it looks holds it with a
 *  promise: a reply's `wait` before its first block (the prompt still being read), a block's `hold` before the
 *  block ends (a thinking, a call, a text still being written).
 *  `says` is what it tells of itself (its context, whether it sees pictures), as the engine does. It counts a
 *  prompt as a quarter of its characters, keeps every request it was sent (`seen`), and refuses what the real
 *  engine refuses: a request that names an Origin, or comes under another Host.
 *  `shed`, set to { mark, to }, is the engine started with `--shed MARK`: a prompt that holds `mark` tokens or
 *  more, and a quarter of `mark` more than the last shed left, is taken as the share `to` of its tokens from
 *  then on, and the count and the reply's usage say so (`keyhole_shed`: steps, from, to). A count changes
 *  nothing; a request that is served does. `drops`: how many of the next POSTs lose their connection with no answer.
 *  `loads`: its model's load, until whose end GET /health says 503 and "loading"
 *  and GET /v1/models waits, as the engine's door has it (engine/src/server/door.rs). */
export async function engine(at = 0, loads = null) {
    let loading = !!loads;
    loads?.then(() => (loading = false));
    const script = [], seen = [], says = { context: 32768, pictures: false };
    let edge = { head: "", cut: 0, left: 0 }; // of the conversation last served: how many tokens its sheds took, and what the last one left
    const server = http.createServer((req, res) => {
        let raw = "";
        req.on("data", chunk => (raw += chunk)).on("end", async () => {
            if (req.headers.origin || req.headers.host !== `127.0.0.1:${server.address().port}`) return res.writeHead(403).end();
            if (req.method === "POST" && api.drops > 0) { api.drops--; return req.socket.destroy(); }
            if (req.url === "/health") return res.writeHead(loading ? 503 : 200).end(JSON.stringify(loading ? { status: "loading" } : { status: "ok", busy: false }));
            if (req.url === "/v1/models") await loads;
            if (req.url === "/v1/models") return res.end(JSON.stringify({ object: "list", data: [{ id: "scripted", object: "model", created: 0, owned_by: "keyhole", keyhole: says }] }));
            // The network's other devices let in or shut out while it runs (engine/src/server/door.rs, POST /keyhole/lan): the
            // key is kept, and said in the log as the engine says it, without the key. Each such request is a JSON line of
            // the file FAKE_LAN names, for the check to read: whether a key came, and the addresses.
            if (req.method === "POST" && req.url === "/keyhole/lan") {
                const { key = null, at: where = [] } = JSON.parse(raw || "{}");
                if (typeof key !== "string" || (key && key.length < 16)) return res.writeHead(400).end(JSON.stringify({ error: { message: "the key has 16 characters or more" } }));
                if (process.env.FAKE_LAN) (await import("node:fs")).appendFileSync(process.env.FAKE_LAN, JSON.stringify({ key: !!key, at: where }) + "\n");
                console.error(key ? `other devices of the network: let in on ${where.length} of this PC's addresses at port ${server.address().port}, with the key` : "other devices of the network: shut out");
                return res.end(JSON.stringify({ lan: !!key, at: where.map(a => `${a}:${server.address().port}`), refused: [] }));
            }
            // The chats kept on the drive switched on, off or to another room, and a chat deleted (engine/src/server/saved.rs, POST
            // /keyhole/saved and /keyhole/forget): each such request is a JSON line of the file FAKE_SAVED names.
            if (req.method === "POST" && ["/keyhole/saved", "/keyhole/forget"].includes(req.url)) {
                if (process.env.FAKE_SAVED) (await import("node:fs")).appendFileSync(process.env.FAKE_SAVED, raw + "\n");
                return res.end(JSON.stringify(req.url === "/keyhole/saved" ? { saved: JSON.parse(raw).gb > 0 } : { forgotten: true }));
            }
            const body = JSON.parse(raw), whole = Math.ceil(JSON.stringify([body.system, body.tools, body.messages]).length / 4);
            const head = JSON.stringify(body.messages[0]), held = head === edge.head ? edge : { head, cut: 0, left: 0 }; // another start: nothing of it is in a short form
            let tokens = whole - held.cut, made;
            if (api.shed && tokens >= api.shed.mark && tokens >= held.left + api.shed.mark / 4) {
                made = { steps: body.messages.length >> 1, from: tokens, to: Math.round(tokens * api.shed.to) };
                tokens = made.to;
            }
            const usage = { input_tokens: tokens, cache_read_input_tokens: 0, ...(made && { keyhole_shed: made }) };
            if (req.url === "/v1/messages/count_tokens") return res.end(JSON.stringify({ input_tokens: tokens, ...(made && { keyhole_shed: made }) }));
            edge = { head, cut: whole - tokens, left: made ? made.to : held.left };
            seen.push(body);
            if (process.env.FAKE_EFFORTS) (await import("node:fs")).appendFileSync(process.env.FAKE_EFFORTS, `${body.output_config?.effort}\n`); // each request's effort, a line each
            if (process.env.FAKE_TOOLS) (await import("node:fs")).appendFileSync(process.env.FAKE_TOOLS, JSON.stringify([body.tools.map(t => t.name).join(), body.system]) + "\n"); // and its tools and system text
            const asked = body.messages.at(-1).content.at(-1).text ?? "";
            const reply = asked.includes("replaced by your summary") ? api.summary : script.shift() ?? { blocks: [{ text: "(the script is over)" }] };
            if (reply.refuse) return res.writeHead(400).end(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: reply.refuse } }));
            res.writeHead(200, { "content-type": "text/event-stream" });
            const say = e => res.write(`event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`);
            const pieces = text => (reply.slow ? text.match(/[^]{1,12}/g) ?? [""] : [text.slice(0, text.length >> 1), text.slice(text.length >> 1)]); // as a stream brings them
            const block = async (index, content_block, deltas, last, hold) => {
                say({ type: "content_block_start", index, content_block });
                for (const delta of deltas) {
                    say({ type: "content_block_delta", index, delta });
                    if (reply.slow && deltas.length > 2) await sleep(reply.slow / 8);
                }
                await hold;
                if (last) say({ type: "content_block_delta", index, delta: last });
                say({ type: "content_block_stop", index });
            };
            say({ type: "message_start", message: { id: `msg_${seen.length}`, usage: { ...usage, output_tokens: 0 } } });
            api.broken?.();
            await reply.wait;
            for (const [index, b] of reply.blocks.entries()) {
                if (reply.slow) await sleep(reply.slow);
                if (b.thinking !== undefined) await block(index, { type: "thinking", thinking: "", signature: "" }, pieces(b.thinking).map(thinking => ({ type: "thinking_delta", thinking })), { type: "signature_delta", signature: "keyhole" }, b.hold);
                else if (b.text !== undefined) await block(index, { type: "text", text: "" }, pieces(b.text).map(text => ({ type: "text_delta", text })), undefined, b.hold);
                else await block(index, { type: "tool_use", id: `toolu_${seen.length}_${index}`, name: b.name, input: {} }, pieces(b.json ?? JSON.stringify(b.input)).map(partial_json => ({ type: "input_json_delta", partial_json })), undefined, b.hold);
            }
            say({ type: "message_delta", delta: { stop_reason: reply.stop ?? (reply.blocks.some(b => b.name) ? "tool_use" : "end_turn") }, usage: { ...usage, output_tokens: reply.tokens ?? 10 } });
            say({ type: "message_stop" });
            res.end();
        });
    });
    await new Promise((resolve, reject) => server.once("error", reject).listen(at, "127.0.0.1", resolve));
    const api = { script, seen, says, shed: null, drops: 0, summary: { blocks: [{ text: "THE SUMMARY" }] }, url: `http://127.0.0.1:${server.address().port}`, close: () => server.close() };
    return api;
}

/** FAKE_DEMO, for the page's pictures (app/tests/preview.mjs): a session's history in the log, as the engine writes it
 *  (24 requests, with their writing by kind, the head's passes and the tiers of their picks), and one task's replies, which read a file, edit
 *  another and run a command in the working folder. The figures are made up, near the records' (docs/benchmarks.md);
 *  with FAKE_LOG the history is that log's and none is made up. */
function demo(api) {
    const lines = [];
    for (let i = 1; i <= 24; i++) {
        const prompt = 3000 + i * 1900, written = 180 + ((i * 137) % 900), rate = 43 + ((i * 7) % 11) + (i % 5) * 0.7, seconds = written / rate, passes = Math.round(written / 3.1);
        // A file read in whole every fourth request, a command's few lines between: the prompt's new tokens, and how fast.
        const run = i % 4 === 1 ? 1100 + ((i * 331) % 2600) : 70 + ((i * 97) % 640), read = 140 + ((i * 53) % 90) + (run > 1000 ? 120 : 0);
        // The writing by kind: a third thinking a little slower, a call's share faster, the rest the answer's.
        const think = Math.round(written / 3), call = i % 3 ? Math.round(written / 2) : 0, text = written - think - call, slow = seconds / (think * 1.25 + text + call * 0.7);
        lines.push(`msg_${i}: ${prompt} prompt tokens, ${prompt - run} kept, ${run} run in ${(run / read).toFixed(2)} s = ${read.toFixed(1)} tok/s; ${written} written in ${seconds.toFixed(2)} s = ${rate.toFixed(1)} tok/s; finish_reason end_turn`,
            `  msg_${i}: written by kind: thinking ${think} in ${(think * 1.25 * slow).toFixed(2)} s, answers ${text} in ${(text * slow).toFixed(2)} s, calls ${call} in ${(call * 0.7 * slow).toFixed(2)} s`,
            `  the ${written} tokens written before this prompt: VRAM ${(58 - i * 0.5).toFixed(1)}%, RAM ${(41.6 + i * 0.5).toFixed(1)}%, SSD 0.4% of their picks; ${(4.1 + i * 0.12).toFixed(1)}% stood in for; `
                + `${passes} passes, ${Math.round(passes * 2.7)} drafts made, ${Math.round(passes * 2.7 * 0.79)} kept`);
    }
    if (!process.env.FAKE_LOG) console.log(lines.join("\n"));
    api.script.push(
        { tokens: 86, blocks: [{ thinking: "The settings page needs a three-way switch. I should read settings.html first to see where Appearance is." }, { text: "I'll add a three-way switch (System, Light, Dark) under Appearance, and save the pick." },
            { name: "Read", input: { file_path: "settings.html" } }] },
        { tokens: 64, blocks: [{ name: "Write", input: { file_path: "theme.js", content: THEME } },
            { name: "Edit", input: { file_path: "app.css", old_string: ":root {\n  --bg: #fff;\n}", new_string: ":root {\n  --bg: #fff;\n}\n:root[data-theme=\"dark\"] {\n  --bg: #0b0c0e;\n  --text: #e8e9ec;\n}" } }] },
        { tokens: 22, blocks: [{ name: "Bash", input: { command: "echo '24 passed'" } }] },
        { tokens: 240, blocks: [{ text: "Done. The switch sits under Appearance; the page follows the system's theme until a choice is saved:\n\n```js\nconst pick = localStorage.getItem(\"theme\") ?? \"system\";\n"
            + "applyTheme(pick);\ntoggle.addEventListener(\"change\", e => {\n  localStorage.setItem(\"theme\", e.target.value);\n  applyTheme(e.target.value);\n});\n```\n\nI did not check it in a browser." }] },
        // The next task: an edit of the file the pictures show being edited in the preview pane (app/tests/preview.mjs).
        { tokens: 30, blocks: [{ name: "Edit", input: { file_path: "theme.js", old_string: "?? \"system\"", new_string: "|| \"system\"" } }] },
        { tokens: 18, blocks: [{ text: "An empty choice now counts as none, so the page follows the system's theme." }] },
        // The third task: a badge for the shop as code blocks of a reply, which the pictures preview from it; and the shop's
        // data shown as what it is, one Show a reply.
        { tokens: 160, blocks: [{ text: "Here is the badge, and a page that shows it with the app's styles:\n\n```svg\n" + BADGE + "\n```\n\n```html\n" + BADGE_PAGE + "\n```\n\nNeither is saved yet: say so and I write them to files." }] },
        { tokens: 12, blocks: [{ name: "Show", input: { path: "orders.csv" } }] },
        { tokens: 12, blocks: [{ name: "Show", input: { path: "stock.json" } }] },
        { tokens: 12, blocks: [{ name: "Show", input: { path: "invoice.pdf" } }] },
        { tokens: 20, blocks: [{ text: "The orders, the stock and the invoice are beside the chat." }] });
}
const BADGE = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"220\" height=\"64\" viewBox=\"0 0 220 64\">\n  <rect width=\"220\" height=\"64\" rx=\"14\" fill=\"#0f766e\"/>\n"
    + "  <circle cx=\"34\" cy=\"32\" r=\"14\" fill=\"#ccfbf1\"/>\n  <text x=\"60\" y=\"40\" font-family=\"system-ui\" font-size=\"22\" fill=\"#ffffff\">Teal Shop</text>\n</svg>";
const BADGE_PAGE = "<!doctype html>\n<link rel=\"stylesheet\" href=\"app.css\">\n<style>body { margin: 0; display: grid; place-items: center; height: 100vh; font: 15px system-ui; }</style>\n"
    + "<main>\n  <p>Our badge:</p>\n  " + BADGE.replaceAll("\n", "") + "\n</main>";

/** A PDF of one page with `words` on it, made by hand: the shortest file a PDF viewer shows, for the checks' previews. */
export function pdfOf(words) {
    const stream = `BT /F1 20 Tf 28 110 Td (${words}) Tj ET`;
    const objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 420 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        `<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"];
    let text = "%PDF-1.4\n";
    const at = objects.map((object, i) => { const here = text.length; text += `${i + 1} 0 obj\n${object}\nendobj\n`; return here; });
    const xref = text.length;
    text += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n${at.map(n => `${String(n).padStart(10, "0")} 00000 n \n`).join("")}trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
    return Buffer.from(text, "latin1");
}
/** What the scripted `run` tells while it goes on, in the forms of the engine's (engine/src/progress.rs): its load by layer, VRAM's experts and then RAM's; its
 *  prompt, NemoChonk-Nano's in pieces of up to 16,384, layer by layer, Qwen4-35B-A3B's in pieces of up to 1,024, two at once; its reply, THEME's text over and over, 4.2 tokens a
 *  pass (1.8; a token, and no passes counted, without a drafting head). Ten lines a second of the time given, by the seconds that its last lines say (1.4 the prompt's, 12.0 the reply's); no time: a line of each.
 *  Muse Glimmer's (`whole`: the numbers of its own last lines) has no experts to tell of: nothing of its load, its prompt in parts of 512 and its reply, whose passes are counted without its draft model too. */
class Going {
    constructor({ nano, whole = null, drafts, tokens, written, batch, vram }) {
        const layers = nano ? 28 : 40, each = nano ? 512 : 256, shape = Array.from({ length: layers }, (_, l) => 1 + 0.13 * Math.sin(l * 0.42 + 0.6) + 0.07 * Math.sin(l * 1.3)), all = shape.reduce((a, b) => a + b);
        this.hold = process.env.FAKE_RUN_HOLD === (written >= 100 ? "write" : batch < tokens ? "tool" : tokens > 2000 ? "long" : "prompt") ? "run" : process.env.FAKE_RUN_HOLD === "load" ? "load" : "";
        const upTo = l => Math.round(vram * shape.slice(0, l).reduce((a, b) => a + b, 0) / all);
        Object.assign(this, { nano, whole, drafts, tokens, written, batch, vram, layers, each, tells: process.env.KEYHOLE_PROGRESS === "1" && !process.env.FAKE_NO_PROGRESS });
        this.held = { vram: shape.map((_, l) => upTo(l + 1) - upTo(l)), ram: [] };
        this.held.ram = this.held.vram.map(n => Math.floor((each - n) * (nano ? 0.9 : 1))); // the rest of NemoChonk-Nano's on the drive
        if (whole) this.held = { vram: [], ram: [] };
    }
    say(line) { if (this.tells) console.log(`progress ${JSON.stringify(line)}`); }
    async over(ms, each, part = "") {
        const held = !!part && this.hold === part, steps = held ? 5 : this.tells ? Math.max(1, Math.round(ms / 100)) : 1;
        for (let i = 0; i < steps; i++) { each(i / steps); await sleep(held && i === 2 ? 2e9 : held ? 120 : ms / steps); }
    }
    async load(ms) {
        if (this.whole) return this.over(ms, () => {}, "load");
        const { vram, ram } = this.held, { each } = this, sum = list => list.reduce((a, b) => a + b, 0), all = [sum(vram), sum(ram)];
        await this.over(ms, share => {
            let here = share * (all[0] + all[1]);
            const theirs = vram.map(n => { const got = Math.min(n, Math.max(0, Math.round(here))); here -= n; return got; });
            this.say({ at: "loading", each, vram: theirs, ram: ram.map(n => Math.round(n * Math.max(0, here) / all[1])), all });
        }, "load");
        this.say({ at: "loaded", each, picks: 8, ...this.held });
    }
    async run(ms) {
        const { nano, whole, tokens, written, batch, layers } = this, [readsIn, writesIn] = whole ? [whole.reads, whole.writes] : [1.4, 12], reads = whole ? {} : { ms: { gpu: 0.71, cpu: 0.22, drive: 0.18 }, from: { vram: 96.3, ram: 3.5, drive: 0.2 } };
        const piece = Math.min(batch, nano ? 16384 : whole ? 512 : 1024), together = nano || whole ? 1 : 2, times = Math.ceil(tokens / piece / together), reading = ms * (written < 100 ? 0.9 : 0.15);
        let told = -1;
        await this.over(reading, share => {
            const s = +(readsIn * share).toFixed(3), at = Math.floor(share * times), done = at * together * piece, rest = tokens - done;
            if (at > told) { told = at; this.say({ at: "reading", tokens: done, of: tokens, s, pieces: [Math.min(piece, rest), Math.min(piece, rest - piece)].slice(0, together).filter(n => n > 0), ...(at && reads) }); }
            if (nano) this.say({ at: "reading", layer: Math.floor((share * times - at) * layers), layers, s, ...(share && { from: reads.from }) });
        }, written < 100 ? "run" : "");
        this.say({ at: "read", tokens, of: tokens, s: readsIn, ...reads, ...this.held });
        const pass = nano ? 1.8 : whole ? whole.pass : 4.2, text = (from, to) => { let out = ""; for (let i = Math.round(from * 3.4); i < Math.round(to * 3.4); i++) out += THEME[i % THEME.length]; return out; };
        let before = 0;
        const write = (at, n) => {
            const passes = this.drafts || whole ? Math.round(n / pass) : 0, newest = Math.max(before, passes ? Math.round((passes - 1) * pass) : n - 1);
            this.say({ at, tokens: n, of: written, passes, s: +(writesIn * n / written).toFixed(3), text: text(before, newest), newest: text(newest, n), ...(!whole && { ms: { gpu: 3.04, cpu: 0.58, drive: 0.31 }, from: { vram: 96.1, ram: 3.8, drive: 0.1 } }), ...(at === "written" && this.held) });
            before = n;
        };
        await this.over(ms - reading, share => { const n = Math.round(Math.max(1, share * written)); if (n < written) write("writing", n); }, written < 100 ? "" : "run");
        write("written", written);
    }
}
const THEME = "// The page's look: the system's until someone picks one, then theirs, kept in localStorage.\nconst KEY = \"theme\";\nconst root = document.documentElement;\n\n"
    + "export function applyTheme(pick) {\n  if (pick === \"system\") delete root.dataset.theme;\n  else root.dataset.theme = pick;\n}\n\n"
    + "export function savedTheme() {\n  return localStorage.getItem(KEY) ?? \"system\";\n}\n\n"
    + "export function watchToggle(toggle) {\n  toggle.value = savedTheme();\n  toggle.addEventListener(\"change\", e => {\n    localStorage.setItem(KEY, e.target.value);\n    applyTheme(e.target.value);\n  });\n}\n\napplyTheme(savedTheme());\n";

// The tune of a card (engine/src/cli/tune.rs, crate::tune), for the checks of keyhole-cli's tune, the app's runner and its
// page: the tune file is the JSON file FAKE_TUNE names, which holds `untuned` (the state of a card without a tune: "none"
// for one of no known family, "built-in" for one of a family, the default), `driver` (the card's driver now), `card` and
// `entry` (the tune file's entry of the card and model, as the engine's file holds it, or null). With no FAKE_TUNE the card
// is the reference PC's, of a family. A model file whose text begins with "flash" is one a tune does not cover.
export const CARD = { name: "AMD Radeon RX 7900 GRE", vendor: 4098, device: 29772, subgroups: 0 };
async function tuneFile() {
    const fs = await import("node:fs"), file = process.env.FAKE_TUNE;
    const kept = file && fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : {};
    return { untuned: "built-in", driver: "AMD proprietary driver 26.12.1 (LLPC)", card: CARD, entry: null, ...kept };
}
/** The first bytes of a file, as text: enough to tell the scripted files apart without reading a sparse one whole. */
async function headOf(file) {
    const fs = await import("node:fs"), bytes = Buffer.alloc(64);
    try { const fd = fs.openSync(file, "r"); const n = fs.readSync(fd, bytes, 0, 64, 0); fs.closeSync(fd); return bytes.subarray(0, n).toString("utf8"); } catch { return ""; }
}
/** The state a load would say (tune::layered): built-in where a tune does not cover the file, the card's own without an
 *  entry, unverified where the entry's driver is not the card's, else the entry's. */
const tuneState = (t, covers) => (!covers ? "built-in" : !t.entry ? t.untuned : t.entry.driver !== t.driver ? "unverified" : t.entry.state);
/** The load's line of a tune, as the engine prints it: "" where it prints none. */
function tuneLine(t, covers) {
    const state = tuneState(t, covers), e = t.entry, v = e?.verdict ?? {}, p = x => `${x >= 0 ? "+" : ""}${(100 * x).toFixed(1)}%`;
    if (state === "none") return `tune: this card (${t.card.name}, driver ${t.driver}) has no tuned kernel shapes for this model; keyhole-cli tune (a few minutes) may make it faster`;
    if (state === "unverified") return `tune: the driver changed since this card was tuned (${e.driver} to ${t.driver}): the defaults run; keyhole-cli tune --check (under a minute) checks it again`;
    if (state === "tuned") return `  tune: this card's own kernel shapes, tuned ${e.date} (writing ${p(v.writes)}, reading ${p(v.reads)} of the GPU's time saved, the noise ${(100 * v.spread_writes).toFixed(1)}% and ${(100 * v.spread_reads).toFixed(1)}%; KEYHOLE_TUNED=0: the defaults)`;
    if (state === "checked") return `  tune: the defaults are best on this card, checked ${e.date} (KEYHOLE_TUNED=0: the file left out)`;
    return "";
}

// Run as a program, it stands in for `engine serve` in the app's check (app/tests/app.mjs), where a scratch copy of
// the launch scripts finds it in the engine's place: `serve MODEL WARM [flags]`. It writes the engine's lines of a
// load to its standard output, answers on --port with a context of --ctx, and keeps the arguments and the
// environment's KEYHOLE_ switches it was started with in the file FAKE_SEEN names, one JSON line a start, for the
// check to read. FAKE_LOAD_MS: how long its load takes (300), or FAKE_LOAD_FILE: until that file is there; FAKE_END_MS: it ends by itself that long after it
// answers, with an error line, as an engine that fails does (FAKE_END_SAYS: that line, else that the device was lost); FAKE_DOOR: it answers from its start, while it loads too. FAKE_BREAK16: an engine on a card that does
// not bear Faster reading (app/engine/faster.mjs): with KEYHOLE_READ16=1 it is gone without a word as it loads ("load"), or in a panic as it reads its first prompt ("read"); "any": as it loads, without it too.
if (process.argv[2] === "serve") {
    const args = process.argv.slice(3), flag = (name, otherwise) => (args.includes(name) ? args[args.indexOf(name) + 1] : otherwise);
    const env = Object.fromEntries(Object.entries(process.env).filter(([name]) => name.startsWith("KEYHOLE_") && name !== "KEYHOLE_ELSEWHERE")); // the check's own switch (scratch.mjs)
    if (process.env.FAKE_SEEN) (await import("node:fs")).appendFileSync(process.env.FAKE_SEEN, JSON.stringify({ args, env, pid: process.pid }) + "\n");
    const load = +(process.env.FAKE_LOAD_MS ?? 300), file = process.env.FAKE_LOAD_FILE;
    const breaks = process.env.FAKE_BREAK16 === "any" ? "load" : process.env.KEYHOLE_READ16 === "1" ? process.env.FAKE_BREAK16 : "";
    const loads = file ? (async () => { while (!(await import("node:fs")).existsSync(file)) await sleep(50); })() : sleep(load);
    if (!process.env.FAKE_DOOR) await loads;
    const api = await engine(+flag("--port", 8080), process.env.FAKE_DOOR ? loads : null);
    await loads;
    if (breaks === "load") process.exit(3);
    if (breaks === "read") api.broken = () => { console.error("\nthread 'main' panicked at src/sampling.rs:595:9:\nno score of the next token is a number: what the GPU computed is broken\nnote: run with `RUST_BACKTRACE=1`"); process.exit(101); };
    api.says.context = +flag("--ctx", 4096);
    // FAKE_STORY: a file whose text is the reply to every message, streamed in pieces of 12 characters, 5 ms apart.
    if (process.env.FAKE_STORY) for (let i = 0; i < 50; i++) api.script.push({ slow: 40, blocks: [{ text: (await import("node:fs")).readFileSync(process.env.FAKE_STORY, "utf8") }] });
    api.says.pictures = args.includes("--vision");
    // Its tune, as the load says it and /v1/models carries it (engine/src/server/door.rs).
    const tuned = await tuneFile(), covers = !(await headOf(args[0])).startsWith("flash"), told = tuneLine(tuned, covers);
    api.says.tune = tuneState(tuned, covers);
    if (told) console.log(told);
    // FAKE_DRIVE: the rate the drive gave the load, said as the engine says it before its "loaded in" (store.rs, `loaded`).
    if (process.env.FAKE_DRIVE) console.log(`  the drive: 28.91 GB read from the model's file of 102.04 GB in ${(28.91 / +process.env.FAKE_DRIVE).toFixed(2)} s of reading: ${(+process.env.FAKE_DRIVE).toFixed(2)} GB/s`);
    // FAKE_LOG: a file of lines of a real session's log (the load's and each request's, as app/host/status.mjs reads
    // them: counts and timings, no text). They are said in place of the made-up ones, the server's own address in the
    // line that says where it serves, so that a picture shows a session's own figures (assets/screenshots/src).
    const real = process.env.FAKE_LOG ? (await import("node:fs")).readFileSync(process.env.FAKE_LOG, "utf8").split(/\r?\n/).filter(Boolean) : [];
    const serving = real.findIndex(line => line.startsWith("serving "));
    if (serving >= 0) {
        console.log([...real.slice(0, serving), real[serving].replace(/ on \S+, a context of \d+ tokens/, ` on ${api.url}/v1, a context of ${api.says.context} tokens`), ...real.slice(serving + 1)].join("\n"));
    } else {
        console.log(`loaded in ${(load / 1000).toFixed(1)} s: 3589 experts in VRAM, room for 8642 in RAM (locked)${args.includes("--no-wait") ? "; a reply never waits for the SSD but for a layer's 1 heaviest missing experts" : ""}`);
        console.log(`  VRAM: 15.06 GB used of a budget of 15.55 GB, keys and values for ${api.says.context} positions, batches of up to 1024`);
        if (args.includes("--head")) console.log("  writing with the head: at most 3 drafts a pass, while its confidence in them stays at 0.3 or above");
        if (process.env.KEYHOLE_READ16 === "1") console.log("  long prompts are read in 16 bits, faster (KEYHOLE_READ16=1)");
        console.log(`serving ${args[0].split(/[\\/]/).pop().replace(/\.gguf$/, "")} on ${api.url}/v1, a context of ${api.says.context} tokens; unless a request says otherwise`);
    }
    if (process.env.FAKE_DEMO) demo(api);
    if (process.env.FAKE_END_MS) setTimeout(() => { console.log(process.env.FAKE_END_SAYS ?? "Error: the device was lost"); process.exit(1); }, +process.env.FAKE_END_MS);
    // A stop asked as the engine takes it (engine/src/gpu.rs, `stop`): the file KEYHOLE_STOP names appears.
    const { existsSync } = await import("node:fs"), stop = process.env.KEYHOLE_STOP;
    if (stop) setInterval(async () => {
        if (!existsSync(stop)) return;
        // FAKE_SAVES: the chat that its context holds, by its id, which it writes to the drive before it ends (engine/src/server/saved.rs), half a second later.
        if (process.env.FAKE_SAVES && process.env.KEYHOLE_SAVED) {
            const { mkdirSync, writeFileSync } = await import("node:fs"), at = `${process.env.KEYHOLE_SAVED}/${process.env.FAKE_SAVES}`;
            await sleep(500);
            mkdirSync(at, { recursive: true });
            for (const name of ["rows", "index"]) writeFileSync(`${at}/${name}`, "the chat's words");
        }
        console.error("the engine stops as asked, in 0 ms: nothing of the GPU's was left waiting");
        process.exit(0);
    }, 50);
}

// Run as `inspect MODEL [--ple FILE] [--mtp default|FILE | --no-mtp] [--vision default|FILE] --json`, it stands in for the
// engine's check of a model of one's own (engine/src/cli/inspect.rs) in app/tests/own.mjs: one JSON object of the
// engine's form, and status 1 where a start would stop. A model file whose text begins with "flash" is Flash-Next's, with "muse"
// Muse Glimmer's, with "llama" of a model that the engine does not run, any other Qwen4-35B-A3B's; one that begins with "no-table" has no n-gram table unless --ple gives one, and "not gguf"
// is none. `default` finds a drafting head (mtp-*), a draft model (dflash-*) or a vision file (mmproj*) as the engine does: in the model's folder, then in
// those of KEYHOLE_MODELS, one whose text begins with "head", "draft" or "eyes". FAKE_INSPECT_MS: how long it takes.
// The engine's `run` of a prompt file, for "Measure this PC" (app/bench.mjs, app/tests/bench.mjs, app-page.mjs): the lines
// the real engine's run prints that the app reads, for a prompt of the file's tokens (4 bytes each), --tokens written and
// --batch: a line of its load's on stderr as it begins, its line "loaded in" once loaded, and the rest at its end. With KEYHOLE_PROGRESS=1 it
// tells between them how far it is, as the real one does (`Going`, below); FAKE_NO_PROGRESS: it does not, as an engine of a release
// before that; FAKE_RUN_HOLD: it stands still at two fifths of the measurement's first load (load), its reply (write), its tool's result (tool) or its
// long prompt (long) until it is stopped. Its load's and its parts' lines are those of a run of
// UD-IQ4_XS on the reference PC, but for a long reply behind a prompt read in 16 bits, which repeats itself (7.90 tokens a pass; the drive, VRAM, the kernels' shapes; where a token's time went, where its experts' picks
// came from), so that "Measure this PC" says where the time goes and its verdict; FAKE_RUN_MS: how long it takes, half of it the load;
// FAKE_RUN_FAIL: it ends with status 1, as a load that fails does, with "silent" as one that crashes, without a word on why (issue #117), or with "panic" as a real one's panic in the midst of a run left it (issue #58: its last line is no
// cause). With KEYHOLE_READ16=1 the load says so, as the real one does, or with FAKE_NO_READ16 that this card cannot; with FAKE_BREAK16 the engine ends of it. A stop is taken as the engine takes it (the file
// KEYHOLE_STOP names appears: it ends with status 0), and said in the file FAKE_STOPPED names, where one is named, with
// this process's id.
// Muse Glimmer's run (engine/src/glimmer/commands.rs), which has no warm-up file: the lines and the speeds of one of its IQ3_XXS file on the reference PC; FAKE_ASIDE: with so many
// of its blocks in RAM, each of which takes every pass 5 ms more.
if (process.argv[2] === "run") {
    const args = process.argv.slice(3), flag = name => (args.includes(name) ? args[args.indexOf(name) + 1] : null), fs = await import("node:fs");
    const stop = process.env.KEYHOLE_STOP;
    if (stop) setInterval(() => {
        if (!fs.existsSync(stop)) return;
        if (process.env.FAKE_STOPPED) fs.appendFileSync(process.env.FAKE_STOPPED, `asked ${process.pid}\n`);
        console.error("the engine stops as asked, in 0 ms: nothing of the GPU's was left waiting");
        process.exit(0);
    }, 50).unref();
    if (process.env.FAKE_PIDS) fs.appendFileSync(process.env.FAKE_PIDS, `${process.pid}\n`);
    const muse = /Muse-Glimmer/.test(args[0]), nano = /NemoChonk/.test(args[0]);
    if (!muse) console.error("  RAM: 16.0 GB locked of the 16.0 asked for, after 3.1 s of asking: the PC had no more free at first");
    const tokens = Math.floor(fs.statSync(args[muse ? 1 : 2]).size / 4), written = +(flag("--tokens") ?? 20), batch = +(flag("--batch") ?? tokens), half = +(process.env.FAKE_RUN_MS ?? 0) / 2;
    const aside = +(process.env.FAKE_ASIDE ?? 0), pass = flag("--head") ? 4.64 : 1, model = 29.82 + 5 * aside, took = (flag("--head") ? 7.25 : 0) + model + 0.03;
    const whole = muse ? { pass, reads: +(tokens / (batch < tokens ? 379.6 : tokens > 2000 ? 355.3 : 337.2)).toFixed(3), writes: +(written / pass * took / 1000).toFixed(3) } : null;
    const going = new Going({ nano, whole, drafts: nano || !!flag("--head"), tokens, written, batch, vram: batch < tokens ? 6622 : 6305 });
    if (process.env.FAKE_RUN_FAIL) {
        await sleep(half);
        if (process.env.FAKE_RUN_FAIL === "panic") {
            console.error(["", "thread 'main' (4711) panicked at src\\sampling.rs:585:9:", "no score of the next token is a number: what the GPU computed is broken", "note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace",
                "reads waited for: 6701 moved to the front of the line, 1367 already taken by a thread", "read ahead: 3280 experts, 83 of them asked for while still in RAM"].join("\n"));
            process.exit(101);
        }
        if (process.env.FAKE_RUN_FAIL === "silent") {
            console.error("the matrix units: a run's products in the engine's own kernels");
            process.exit(3);
        }
        console.error("error: the model's file could not be read");
        process.exit(1);
    }
    await going.load(half);
    if (whole) {
        console.log(`loaded in 6.8 s: 52 blocks in VRAM, keys and values for 32768 positions${flag("--head") ? "; it writes with the draft model" : ""}${aside ? `; ${aside} of the blocks lie in RAM, ${(0.16 * aside).toFixed(1)} GB` : ""}`);
        if (process.env.KEYHOLE_READ16 === "1") console.log(`  long prompts are read in ${process.env.FAKE_BITS ?? 16} bits, faster (KEYHOLE_READ16=1)`); // 8 on a card without matrix units
        if ((process.env.KEYHOLE_WRITE16 ?? process.env.KEYHOLE_READ16) === "1" && flag("--head") && !process.env.FAKE_BITS) console.log("  replies are written in 16 bits, faster (KEYHOLE_WRITE16=0: without)");
        await going.run(half);
        const passes = Math.round(written / pass), made = flag("--head") ? 4027 : 0;
        console.log(`prompt, in batches of up to ${Math.min(batch, 32)}: ${tokens} tokens in ${whole.reads.toFixed(2)} s = ${(tokens / whole.reads).toFixed(1)} tok/s\nwritten: ${written - 1} tokens in ${whole.writes.toFixed(2)} s = ${(written / whole.writes).toFixed(1)} tok/s`);
        console.log(`  ${passes} passes, ${pass.toFixed(2)} tokens a pass; ${made} drafts made, ${made ? 2352 : 0} kept\n  ms a pass: ${took.toFixed(2)}, of it the drafts ${flag("--head") ? "7.25" : "0.00"}, the run ${model.toFixed(2)}, the picks 0.03\n[100, 101, 102]`);
        process.exit(0);
    }
    const told = tuneLine(await tuneFile(), !(await headOf(args[0])).startsWith("flash"));
    if (told) console.log(told);
    console.log("  the VRAM experts' kernels of this card's own shape (KEYHOLE_KQ_SHAPE=0: as built): gate and up in IQ4_XS 32x1g32, down in Q4_K 16x2");
    console.log("  the drive: 11.97 GB read from the model's file of 20.52 GB in 2.94 s of reading: 4.07 GB/s");
    (nano ? console.error : console.log)(`loaded in 1.0 s: ${going.vram} experts in VRAM, room for 9322 in RAM (locked)`); // as each model's run has it
    console.log(`  VRAM: 14.67 GB used of a budget of 15.24 GB, keys and values for 32768 positions, batches of up to ${Math.min(batch, tokens)}`);
    if (process.env.KEYHOLE_READ16 === "1" && process.env.FAKE_BREAK16) { console.error("error: the driver refused a kernel"); process.exit(1); }
    if (process.env.KEYHOLE_READ16 === "1") console.log(process.env.FAKE_NO_READ16 ? "  KEYHOLE_READ16=1 is not taken, and prompts are read in 32 bits: this card's matrix units hold their numbers in an order that its kernels are not written for"
        : "  long prompts are read in 16 bits, faster (KEYHOLE_READ16=1)");
    await going.run(half);
    console.log(`written: [${Array.from({ length: 3 }, (_, i) => 100 + i).join(", ")}]`);
    console.log(`prompt, in batches of up to ${Math.min(batch, tokens)}: ${tokens} tokens in 1.4 s = ${(tokens / 1.4).toFixed(2)} tok/s`);
    console.log("  expert reads: VRAM 96.3%, RAM 3.5%, SSD 0.2%\n  ms per token: GPU and hand-offs 0.7, SSD 0.2, CPU experts 0.2\n  per token: 0.7 picks of experts read from the SSD, 0.18 waited for while on their way");
    console.log(`written: ${written} tokens in 12.0 s = ${(written / 12).toFixed(2)} tok/s`);
    console.log(`  expert reads: VRAM 96.1%, RAM 3.8%, SSD 0.1%\n  ms per token: GPU and hand-offs 3.0, SSD ${process.env.FAKE_BENCH_DRIVE ? "5.5" : "0.3"}, CPU experts 0.6\n  per token: 0.3 picks of experts read from the SSD, 0.00 waited for while on their way`);
    if (nano) console.log(`  ${Math.round(written / 1.8)} passes, 1.80 tokens a pass; 10 drafts made, 8 kept; of these 2 copied from the context, 1 kept`);
    else if (flag("--head")) {
        const pass = process.env.KEYHOLE_READ16 === "1" && !process.env.FAKE_NO_READ16 ? 7.9 : 4.2;
        console.log(`  with the head: ${Math.round(written / pass)} passes, ${pass.toFixed(2)} tokens a pass; 10 drafts made, 8 kept`);
    }
    process.exit(0);
}
// `tune MODEL [--check | --forget] [--json] [flags]` (engine/src/cli/tune.rs): its JSON lines with --json (docs/other-tools.md),
// else the said lines on standard error; the search and the verdict over FAKE_TUNE_MS (400), each step's progress in five
// lines; the verdict FAKE_TUNE_VERDICT (tuned, the default; tuned-one: writing kept, reading undecided at its defaults;
// checked; none: could not tell; again: writing lost beside reading's gain, judged once more with reading's shapes alone, a
// step more, and kept), each with the engine's words of 0.1.20's verdict by intervals, written into the tune file (FAKE_TUNE) where it
// keeps something; FAKE_TUNE_FAIL: it fails with these words before its verdict; FAKE_TUNE_CRASH: it ends with status 3
// after its search and says nothing more, as a crash would; FAKE_TUNE_GROW: the verdict's total grows halfway, as one
// still undecided extends its session; FAKE_TUNE_SHAPES: so many shapes proposed and kept, as NemoChonk-Nano's packings have; FAKE_TUNE_ODD: a shape
// proposed and one of the defaults gave other bits: a load for the bits alone before the session, the shape left out and the
// default replaced; FAKE_TUNE_RAW: a blank line and a line that is not JSON among its lines, and its
// last line without its newline. A stop is taken as the engine takes it
// (the file KEYHOLE_STOP names appears): an error, `stopped`, nothing changed. Its arguments and switches are a line of
// the file FAKE_SEEN names, as a serve's are.
if (process.argv[2] === "tune") {
    const args = process.argv.slice(3), fs = await import("node:fs"), json = args.includes("--json"), model = args[0];
    if (process.env.FAKE_SEEN) fs.appendFileSync(process.env.FAKE_SEEN, JSON.stringify({ tune: args, env: Object.fromEntries(Object.entries(process.env).filter(([name]) => name.startsWith("KEYHOLE_"))), pid: process.pid }) + "\n");
    const t = await tuneFile(), card = { ...t.card, driver: t.driver }, name = model.split(/[\\/]/).pop().replace(/\.gguf$/, "").replace(/-\d{5}-of-\d{5}$/, "");
    const write = entry => fs.writeFileSync(process.env.FAKE_TUNE, JSON.stringify({ ...t, entry }));
    const out = e => (json ? console.log(JSON.stringify(e)) : e.said && console.error(`tune: ${e.said}`));
    const fail = (message, stopped = false) => { if (json) out({ event: "error", message, stopped, exit_code: 1 }); else console.error(`Error: ${message}`); process.exit(1); };
    if ((await headOf(model)).startsWith("flash")) fail(`${model}: a tune is of Qwen4-35B-A3B's files and NemoChonk-Nano's; this model takes the engine's own shapes`);
    if (args.includes("--forget")) {
        if (process.env.FAKE_TUNE) write(null);
        out({ event: "done", said: t.entry ? `this card's tune of ${name} is forgotten: the defaults run` : "this card had no tune of this model: nothing changed", state: "forgotten", exit_code: 0 });
        process.exit(0);
    }
    const check = args.includes("--check"), steps = check ? 1 : 2, stop = process.env.KEYHOLE_STOP;
    if (check && !t.entry) fail("this card has no tune of this model to check: keyhole-cli tune makes one");
    out({ event: "start", version: "0.1.20", model: name, card, mode: check ? "check" : "tune", step: 0, steps, said: `${name} (${card.name}, driver ${card.driver}) ${check ? "checks this card's tune again" : "searches this card's kernel shapes, then judges them in a session"}` });
    const ms = +(process.env.FAKE_TUNE_MS ?? 400);
    const twice = process.env.FAKE_TUNE_VERDICT === "again", parts = check ? [["deciding", "tokens", 14070, 1]] : [["searching", "kernels", 106, 1], ["deciding", "tokens", 14070, 2]];
    if (twice) parts.push(["deciding", "tokens", 14070, steps + 1, true]);
    const odd = process.env.FAKE_TUNE_ODD ? { left_out: ["q8:260x8192@4=2x2a2", "q8:260x8192@6=2x3a1"], odd_defaults: ["class:16x2=1a16e"] } : { left_out: [], odd_defaults: [] };
    if (process.env.FAKE_TUNE_ODD) parts.splice(-1, 0, ["deciding", "tokens", 972, steps, false, true]);
    for (const [event, unit, first, step, again, bits] of parts) {
        for (let i = 0; i <= 4; i++) {
            await sleep(ms / (parts.length * 5));
            if (stop && fs.existsSync(stop)) fail(`stopped during the ${event === "searching" ? "search" : "verdict"}: nothing changed`, true);
            const total = event === "deciding" && process.env.FAKE_TUNE_GROW && i >= 2 ? 20000 : first;
            out({ event, step, steps: Math.max(step, steps), unit, done: Math.round((total * i) / 4), total, ...(again && { again }), ...(bits && { bits }) });
        }
        if (event === "searching" && process.env.FAKE_TUNE_CRASH) process.exit(3);
        if (event === "searching" && process.env.FAKE_TUNE_RAW) process.stdout.write("\nnot a JSON line\n");
    }
    if (process.env.FAKE_TUNE_FAIL) fail(process.env.FAKE_TUNE_FAIL);
    const asked = process.env.FAKE_TUNE_VERDICT ?? "tuned", state = asked === "tuned-one" || twice ? "tuned" : asked;
    const proposed = Array.from({ length: +(process.env.FAKE_TUNE_SHAPES ?? 1) }, (_, i) => `q5k@${2048 + i}=1x1x16g128`), kept = state === "tuned" ? proposed : [];
    const extensions = process.env.FAKE_TUNE_GROW ? 1 : 0, went = extensions ? ", after one round more of the session" : "";
    const writes = { gain: twice ? 0.0008 : state === "tuned" ? 0.031 : -0.0012, noise: state === "none" ? 0.052 : 0.0029, runs: 134, kept: state === "tuned" && !twice, decided: state !== "none" };
    const reads = { gain: twice ? 0.265 : state === "tuned" ? 0.006 : -0.0139, noise: state === "none" ? 0.061 : 0.0043, runs: 18, kept: twice, decided: state !== "none" && asked !== "tuned-one" };
    const first = twice ? { writes: { gain: -0.041, noise: 0.009, runs: 134, kept: false, decided: true }, reads: { gain: 0.27, noise: 0.02, runs: 18, kept: true, decided: true }, long: null, extensions: 0, long_extensions: 0 } : null;
    const p = x => `${x >= 0 ? "+" : ""}${(100 * x).toFixed(1)}%`, gains = `writing ${p(writes.gain)} (noise ${(100 * writes.noise).toFixed(1)}%), reading ${p(reads.gain)} (noise ${(100 * reads.noise).toFixed(1)}%) of the GPU's time saved${went}`;
    const others = process.env.FAKE_TUNE_ODD ? ". The shapes of q8:260x8192 gave other bits in the session and were left out. The default shape of class:16x2 gives other last digits on this card than the kernel as built, and was replaced" : "";
    const said = (twice ? `kept: the shapes of reading alone, judged again: ${gains}; writing clearly lost with every shape in place (writing -4.1% (noise 0.9%), reading +27.0% (noise 2.0%)) and keeps its defaults` : asked === "tuned-one" ? `kept: ${gains}; reading could not be told from 2% and keeps its defaults` : state === "tuned" ? `kept: ${gains}` : state === "checked" ? `the defaults are best here: ${gains}`
        : `could not tell: writing ${p(writes.gain)} \u00b1 ${(100 * writes.noise).toFixed(1)}%, reading ${p(reads.gain)} \u00b1 ${(100 * reads.noise).toFixed(1)}% of the GPU's time saved: the interval spans 2%${went}; nothing changed. Other programs at work make it wider: close them and tune again`) + others;
    out({ event: "verdict", step: parts.at(-1)[3], steps: parts.at(-1)[3], state, writes, reads, long: null, extensions, long_extensions: 0, kept, said, searched: check ? null : { kernels: 285, seconds: 10.4, proposed }, first, ...odd });
    if (process.env.FAKE_TUNE && state !== "none") {
        const day = new Date().toISOString().slice(0, 10);
        write({ card: t.card, driver: t.driver, model: "0123456789abcdef", file: model.split(/[\\/]/).pop(), state, step: [], read: [], kq: kept.map(entry => ({ entry, source: "00" })), defaults: ["", "", ""],
            verdict: { writes: writes.gain, reads: reads.gain, spread_writes: writes.noise, spread_reads: reads.noise, passes: 421, pieces: 54 }, date: day, engine: "0.1.20", fresh: state === "tuned" });
    }
    if (json && process.env.FAKE_TUNE_RAW) process.stdout.write(JSON.stringify({ event: "done", state, said, exit_code: 0 }), () => process.exit(0));
    else { out({ event: "done", state, said, exit_code: 0 }); process.exit(0); }
}
// The engine's `watch PID [EVERY_MS]` (engine/src/cli/watch.rs), for the panels (app/pc.mjs): a line of JSON every
// EVERY_MS (500) until PID ends or its standard input closes, with made-up figures of an engine at work, the same on
// every PC: the GPU's load and the CPU's on slow waves, the drive's reads in bursts, the working set, the VRAM of the
// fake's load line (15.06 GB) and the card's (WATCH below, which app/tests/app.mjs checks). With FAKE_LOG, whose
// session's figures the panels show (assets/screenshots/src), every figure is null: none is that session's.
export const WATCH = { ram: 21474836480, vram: 15060000000, card: 15900000000 };
// `watch --users`: every process's dedicated GPU memory, once (engine/src/cli/watch.rs), for the look at this PC
// (app/checks.mjs): the process that asked, with 2 GB, so that the look names a program by its process.
if (process.argv[2] === "watch" && process.argv[3] === "--users") {
    process.stdout.write(JSON.stringify({ users: [{ pid: process.ppid, bytes: 2e9 }, { pid: 4, bytes: 5e7 }] }) + "\n");
    process.exit(0);
}
// The engine's `gpu` (engine/src/cli/tools.rs): the GPU it would open, its memory and the CPU's path, for the look at this
// PC (app/checks.mjs). FAKE_GPU: the JSON it prints in place of a 16 GB card's, with status 1 where it has an error. FAKE_GPU_MS: how long it takes.
export const GPU = { name: "AMD Radeon RX 7900 GRE", bytes: 17163091968, budget: 16911433728, integrated: false, faster_reading: true, simd: "avx512" };
if (process.argv[2] === "gpu") {
    const said = process.env.FAKE_GPU ? JSON.parse(process.env.FAKE_GPU) : GPU;
    await sleep(+(process.env.FAKE_GPU_MS ?? 0));
    process.stdout.write(JSON.stringify(said) + "\n");
    process.exit(said.error ? 1 : 0);
}
if (process.argv[2] === "watch") {
    const pid = +process.argv[3], every = +(process.argv[4] ?? 500), alive = () => { try { process.kill(pid, 0); return true; } catch { return false; } };
    process.stdin.on("end", () => process.exit(0)).on("error", () => process.exit(0)).resume();
    for (let n = 0; alive(); n++) {
        await sleep(every);
        const t = (n * every) / 1000, wave = (period, at) => Math.sin((2 * Math.PI * t) / period + at);
        const gpu = 62 + 30 * wave(11, 0) + 6 * wave(1.7, 1), cpu = 24 + 12 * wave(17, 2) + 4 * wave(2.3, 0), drive = n % 23 < 3 ? (1.6e9 * (1 + wave(5, 0))) / 2 : 0;
        const made = { gpu: +Math.max(0, Math.min(100, gpu)).toFixed(1), cpu: +Math.max(0, cpu).toFixed(1), drive: Math.round(drive), ...WATCH };
        process.stdout.write(JSON.stringify(process.env.FAKE_LOG ? Object.fromEntries(Object.keys(made).map(k => [k, null])) : made) + "\n");
    }
    process.exit(0);
}
// The engine's `make RECIPE IN OUT` (engine/src/make.rs): with FAKE_MAKE_MS set, three tensors' lines ("[i/3] NAME") over
// that many ms, as the engine says them while it makes a file, then OUT written with a few bytes that are not the file's,
// so that the check after the make fails as one from another source would. Without it, nothing is made.
if (process.argv[2] === "make" && process.env.FAKE_MAKE_MS) {
    const fs = await import("node:fs");
    for (let i = 1; i <= 3; i++) { await sleep(+process.env.FAKE_MAKE_MS / 3); console.log(`[${i}/3] blk.${i}.ffn_down_exps.weight`); }
    fs.writeFileSync(process.argv[5], "made by the scripted engine");
    console.log("made 3 tensors, 27 bytes");
    process.exit(0);
}
if (process.argv[2] === "inspect") {
    const args = process.argv.slice(3), flag = name => (args.includes(name) ? args[args.indexOf(name) + 1] : null), fs = await import("node:fs");
    await sleep(+(process.env.FAKE_INSPECT_MS ?? 0));
    const model = args[0], text = await headOf(model), name = model.split(/[\\/]/).pop().replace(/\.gguf$/, "");
    const tuned = await tuneFile();
    if (text.startsWith("not gguf")) { console.log(JSON.stringify({ ok: false, file: model, name, errors: [`${model}: it is not a GGUF file`], warnings: [] })); process.exit(1); }
    if (text.startsWith("llama")) { console.log(JSON.stringify({ ok: false, file: model, name, architecture: "llama", errors: ["this engine serves qwen4exp, nemochonk and muse-glimmer models, and this file is of llama"], warnings: [] })); process.exit(1); }
    const muse = text.startsWith("muse"), path = await import("node:path"), dir = path.dirname(model), all = process.env.KEYHOLE_MODELS;
    const folders = [dir, ...(all && fs.existsSync(all) ? fs.readdirSync(all, { withFileTypes: true }).filter(d => d.isDirectory()).map(d => path.join(all, d.name)).filter(d => d !== dir) : [])];
    /** The first file whose name begins with `named` and whose text with `is`. */
    const beside = async (named, is) => { for (const f of folders.flatMap(d => fs.readdirSync(d).filter(f => f.startsWith(named) && f.endsWith(".gguf")).map(f => path.join(d, f)))) if ((await headOf(f)).startsWith(is)) return f; return null; };
    const ple = flag("--ple") ? { status: "from --ple", file: flag("--ple"), type: "IQ4_NL" } : text.startsWith("no-table") ? { status: "missing" } : { status: "in the model's file", file: model, type: "Q8_0" };
    const asked = args.includes("--no-mtp") ? "off" : flag("--mtp") === "default" ? "default" : flag("--mtp") ? "custom" : "none", found = asked === "default" ? await beside(muse ? "dflash-" : "mtp-", muse ? "draft" : "head") : null;
    const mtp = { mode: asked, file: asked === "custom" ? flag("--mtp") : found, type: asked === "custom" || found ? "Q4_0" : null, own_layer: false, refused: asked === "default" && !found ? [{ file: model, why: "its head is Q4_K, where the head's kernels read Q4_0 or Q8_0" }] : [] };
    const sees = flag("--vision") && (flag("--vision") === "default" ? { mode: "default", file: await beside("mmproj", "eyes") } : { mode: "custom", file: flag("--vision") });
    const vision = sees && { ...sees, fits: !!sees.file, refused: [] };
    if (muse) {
        console.log(JSON.stringify({ ok: true, file: model, name, architecture: "muse-glimmer", general_name: name, types: { F32: 313, IQ3_XXS: 160, Q4_K: 80 }, gb: 11.14, packed: ["IQ3_XXS", "Q4_K"], shape: { width: 6656, layers: 52 }, family: "Muse-Glimmer-1.5-30B",
            vram: { blocks: Array(52).fill(200e6), output: 590e6 }, repacked_q8_0: [], mtp, ...(vision && { vision }), errors: [], warnings: [] }));
        process.exit(0);
    }
    const errors = ple.status === "missing" ? [`${model} has no per_layer_token_embd.weight, the model's n-gram (engram, PLE) table: give it with --ple FILE`] : [];
    const repacked = [{ tensors: "attn_q.weight", count: 1, from: ["Q4_K"] }, { tensors: "attn_q.weight", count: 1, from: ["Q6_K"] }];
    console.log(JSON.stringify({ ok: !errors.length, file: model, name, architecture: "qwen4exp", general_name: name, types: { Q4_K: 2 }, gb: 0.01, packed: ["IQ4_XS", "Q4_K"], shape: { width: 2048, layers: 40, experts: 256, used: 8 },
        ...(!text.startsWith("flash") && { vram: { experts: 10240, sizes: [[1703936, 1716224, 40]], rooms: false, beside: 2113e6 } }),
        family: text.startsWith("flash") ? "Qwen3.8-Flash-Next" : "Qwen4-35B-A3B", ple, repacked_q8_0: repacked, mtp, ...(vision && { vision }),
        tune: tuneState(tuned, !text.startsWith("flash")), tune_entry: text.startsWith("flash") ? null : tuned.entry, tune_covers: !text.startsWith("flash"), errors,
        warnings: ["repacked in Q8_0 as they load, 2 tensors the engine has no product for in their file's packing there: 2 attn_q.weight (Q4_K, Q6_K)",
            ...(/^tune: /.test(tuneLine(tuned, !text.startsWith("flash"))) ? [tuneLine(tuned, !text.startsWith("flash"))] : [])] }));
    process.exit(errors.length ? 1 : 0);
}
