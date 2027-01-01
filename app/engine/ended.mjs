// Why an engine ended, in its own words, from the last of what it wrote: for the app's page (app.mjs), the terminal (cli/serve.mjs) and a measurement
// (bench.mjs).

const linesOf = text => String(text).split(/\r?\n/).map(line => line.trim()).filter(Boolean);
/** The app's own line behind an engine's last (engine/serve.mjs): that it has ended, and no cause. */
const OVER = /^error: the engine has ended|^the engine was stopped/;

/** The lines that say a panic's cause, in one; "" where `text` holds none. The panic's own line names a source file, those under it the cause ("wgpu error:
 *  Validation Error; In Device::create_buffer; Not enough memory left."), up to the note that Rust ends them with: what comes behind it the engine says while
 *  it puts its things away ("read ahead: 3280 experts, 83 of them asked for while still in RAM"), and it is no cause. */
export function underPanic(text) {
    const lines = linesOf(text), at = lines.findLastIndex(line => / panicked at /.test(line));
    if (at < 0) return "";
    const under = lines.slice(at + 1), end = under.findIndex(line => /^(?:note: run with|stack backtrace:)/.test(line));
    return (end < 0 ? under : under.slice(0, end)).filter(line => !OVER.test(line) && line !== "Caused by:").join("; ").slice(0, 400);
}

/** The cause in `text`: what lies under a panic, else its last line of an error; "" where it gives none. */
export const cause = text => underPanic(text) || (linesOf(text).findLast(line => /^error/i.test(line) && !OVER.test(line)) ?? "").replace(/^error: /i, "");

/** A process's exit status, in words: of one that crashed Windows' own, in the form it is known by. */
export const status = code => (code >= 0xC0000000 ? `status 0x${code.toString(16).toUpperCase()} (a crash)` : `status ${code}`);

/** Why an engine ended by itself with the status `code`, from the last of what it wrote: its cause, else that it gave none, as one that crashes in the card's driver does not
 *  (issue #117), and its last line, which is no cause but says how far it was. */
export function whyEnded(text, code) {
    const last = linesOf(text).findLast(line => !OVER.test(line));
    return cause(text) || `the engine ended by itself, with ${status(code)}, and did not say why${last ? `; its last line was: ${last}` : ""}`;
}
