// The keyboard as a terminal sends it: bytes in, keys out, each { key } by its name or { text } that was typed, and a paste in one piece ({ paste }).
const NAMES = { "\r": "enter", "\n": "newline", "\t": "tab", "\x7f": "back", "\b": "back", "\x1b": "esc", "\x03": "ctrl-c", "\x04": "ctrl-d", "\x01": "home", "\x05": "ctrl-e", "\x0b": "ctrl-k", "\x0c": "ctrl-l", "\x0e": "ctrl-n", "\x0f": "ctrl-o", "\x10": "ctrl-p", "\x15": "ctrl-u", "\x17": "ctrl-w" };
const ENDS = { A: "up", B: "down", C: "right", D: "left", H: "home", F: "end", Z: "back-tab" }, TILDES = { 1: "home", 3: "delete", 4: "end", 5: "page-up", 6: "page-down", 7: "home", 8: "end" };
const FROM = "\x1b[200~", TO = "\x1b[201~";

/** Gives each key to `on`. `feed` takes what the terminal sent, which may end inside a key: an Esc by itself is one once nothing has followed it for a moment. */
export function keys(on) {
    let held = "", timer = null;
    function read(last) {
        while (held) {
            if (held.startsWith(FROM)) {
                const end = held.indexOf(TO);
                if (end < 0) return;
                on({ paste: held.slice(FROM.length, end) });
                held = held.slice(end + TO.length);
                continue;
            }
            const code = /^\x1b(?:\[([0-9;?]*)([ -/]*[@-~])|O([A-Za-z]))/.exec(held);
            if (code) {
                held = held.slice(code[0].length);
                const [, given = "", end = "", other] = code, [first, more] = given.split(";"), name = other ? ENDS[other] : end === "~" ? TILDES[first] : ENDS[end], shift = { 2: "shift-", 3: "alt-", 5: "ctrl-" }[more] ?? "";
                if (name) on({ key: shift + name });
                continue;
            }
            if (/^\x1b(?:\[[0-9;?]*|O)?$/.test(held) && !last) return; // the rest may be on its way
            if (held[0] === "\x1b" && held.length > 1 && held[1] !== "\x1b" && held[1] !== "[") { on({ key: held[1] === "\r" ? "newline" : `alt-${held[1]}` }); held = held.slice(2); continue; }
            if (NAMES[held[0]]) { on({ key: NAMES[held[0]] }); held = held.slice(1); continue; }
            if (held[0] < " ") { held = held.slice(1); continue; }
            const typed = /^[^\x00-\x1f\x7f]+/.exec(held)[0];
            held = held.slice(typed.length);
            on({ text: typed });
        }
    }
    return { feed(text) { clearTimeout(timer); held += text; read(false); if (held && !held.startsWith(FROM)) timer = setTimeout(() => read(true), 40); } };
}
