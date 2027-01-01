// The terminal as a screen: its second one (what stood there is back when the program ends), rows written only where they changed, and never half a picture where the terminal can hold one back.
import { code } from "./theme.mjs";
import { pad } from "./text.mjs";

const ON = "\x1b[?1049h\x1b[?25l\x1b[?2004h\x1b[?1007h\x1b[2J", OFF = "\x1b[?2004l\x1b[?1007l\x1b[?25h\x1b[0m\x1b[?1049l"; // paste in one piece; the wheel as arrow keys

/** `out`: a stream with `columns` and `rows`. */
export function screen(out, depth) {
    let shown = [], open = false;
    const row = line => line.map(([words, style]) => code(style, depth) + words).join("");
    return {
        get width() { return Math.max(20, out.columns || 80); },
        get height() { return Math.max(8, out.rows || 24); },
        open() { open = true; shown = []; out.write(ON); },
        close() { if (open) out.write(OFF); open = false; },
        again() { shown = []; if (open) out.write("\x1b[2J"); },
        title(words) { if (open) out.write(`\x1b]0;${words}\x07`); },
        bell() { if (open) out.write("\x07"); },
        /** The whole picture: `lines`, and where the cursor stands (`at`: [row, column]) or null. */
        draw(lines, at) {
            if (!open) return;
            const rows = lines.slice(0, this.height).map(line => row(pad(line, this.width)));
            let text = "";
            rows.forEach((r, i) => { if (r !== shown[i]) text += `\x1b[${i + 1};1H${r}`; });
            shown = rows;
            out.write(`\x1b[?2026h\x1b[?25l${text}${at ? `\x1b[${at[0] + 1};${at[1] + 1}H\x1b[?25h` : ""}\x1b[?2026l`);
        },
    };
}
