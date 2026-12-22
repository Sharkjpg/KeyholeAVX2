// What keyhole-cli's commands print (app/cli.mjs, app/tune/command.mjs, app/host/update-command.mjs): their progress on
// one line of a terminal, and a failure as the JSON line that ends a command run with --json (docs/other-tools.md).

/** One line of the progress, over the last one on a terminal; elsewhere a line when the step changes and every 2 s. */
export function progress(out = process.stderr) {
    let last = "", at = 0;
    return (step, text) => {
        if (out.isTTY) out.write(`\r${text}\x1b[K`);
        else if (step !== last || Date.now() - at > 2000) { out.write(`${text}\n`); at = Date.now(); }
        last = step;
    };
}

/** The JSON line of a failure the command raises itself, where it runs with --json: a refusal (the rig held, an engine
 *  answering, the battery), a file that is not here, an engine that could not start or ended without its error line. None
 *  where the engine's own was passed on (`told`). `stopped`: a stop was asked. */
export function errorLine(e) {
    if (e.told) return;
    process.stdout.write(`${JSON.stringify({ event: "error", message: e.message, stopped: !!e.stopped, exit_code: 1 })}\n`);
}
