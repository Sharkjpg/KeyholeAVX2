// Why an engine ended, in its own words, from the last of what it wrote: for the app's page (app.mjs), the terminal (cli/serve.mjs) and a measurement
// (bench.mjs).

/** The lines that say a panic's cause, in one; "" where `text` holds none. The panic's own line names a source file, those under it the cause ("wgpu error:
 *  Validation Error; In Device::create_buffer; Not enough memory left."), up to the note that Rust ends them with: what comes behind it the engine says while
 *  it puts its things away ("read ahead: 3280 experts, 83 of them asked for while still in RAM"), and it is no cause. */
export function underPanic(text) {
    const lines = String(text).split(/\r?\n/).map(line => line.trim()).filter(Boolean), at = lines.findLastIndex(line => / panicked at /.test(line));
    if (at < 0) return "";
    const under = lines.slice(at + 1), end = under.findIndex(line => /^(?:note: run with|stack backtrace:)/.test(line));
    return (end < 0 ? under : under.slice(0, end)).filter(line => !/^error: the engine has ended|^the engine was stopped|^Caused by:$/.test(line)).join("; ").slice(0, 400);
}

/** The cause in `text`: what lies under a panic, else its last line of an error, else its last line; "" where there is none. */
export function cause(text) {
    const lines = String(text).split(/\r?\n/).map(line => line.trim()).filter(Boolean);
    return underPanic(text) || (lines.findLast(line => /^error/i.test(line)) ?? lines.at(-1) ?? "").replace(/^error: /i, "");
}
