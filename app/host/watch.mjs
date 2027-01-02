// The folder the tools work in, watched for the preview pane: whatever changes a file there (the model's write or edit, a
// command it ran, the person's save, another program) is told to the page, which loads a live preview again and reads a
// file it shows anew. The system's own watch of the folder and what is under it (fs.watch, recursive: one call on
// Windows); its news are gathered for 150 ms after the last, and for 1 s at most, so that a burst of changes (a build, an
// install) is told once. Folders that hold no page of the person's (.git, node_modules, target and the like) are passed
// over, as the tools Glob and Grep pass over them. Where more changes at once than Windows can name (a branch checked out, an
// install), it says that something changed and not what: that is told too, once the burst is over, as `many`.
import fs from "node:fs";
import { fold, slash } from "../common.mjs";

const QUIET = 150, MOST = 1000;
const SKIP = /(^|\/)(\.git|node_modules|target|__pycache__|\.venv|dist|\.next)(\/|$)/i;
/** The name a file is written under for a moment before it takes its own (tools/files.mjs, `atomic`): no change of the
 *  person's folder, and the pane said that it was what had changed. */
const MOMENT = /(^|\/)\.[^/]+\.\d+\.[0-9a-z]+\.tmp$/;

/** The watch of the host's state `h` (start.mjs), told to the page through `tell`: a `changed` event with the files that
 *  changed (their paths in the folder; at most 200, `many` when there were more, or some without a name) and when. */
export function watcher(h, tell) {
    let watch = null, root = "", held = new Set(), timer = 0, first = 0, many = false;
    const flush = () => {
        clearTimeout(timer);
        timer = first = 0;
        if (!held.size && !many) return;
        tell.emit({ type: "changed", changed: { files: [...held], many, at: Date.now() } });
        [held, many] = [new Set(), false];
    };
    const heard = (kind, name) => {
        const rel = slash(String(name ?? ""));
        if (SKIP.test(rel) || MOMENT.test(rel)) return;
        if (rel && held.size < 200) held.add(rel); else many = true;
        const now = Date.now();
        first ||= now;
        clearTimeout(timer);
        timer = held.size && now - first >= MOST ? (flush(), 0) : setTimeout(flush, QUIET);
    };
    function stop() {
        clearTimeout(timer);
        [timer, first, held, many] = [0, 0, new Set(), false]; // what the last folder's watch still held is not the next one's
        watch?.close();
        watch = null;
    }
    /** Watches the folder the tools work in now, if it is not the one watched already. */
    function follow() {
        if (watch && fold(root) === fold(h.root)) return;
        stop();
        root = h.root;
        try {
            // `ignore`: on Linux Node.js goes into every folder to watch it, and those passed over it need not (30,000 files of a
            // node_modules held the host for 0.4 s at each start; on Windows one call watches all, and `heard` passes them over).
            watch = fs.watch(root, { recursive: true, ignore: name => SKIP.test(slash(String(name))) }, heard);
            watch.on("error", () => stop()); // the folder is gone, or the system's watch failed: nothing more is told
        } catch { watch = null; }
    }
    return { follow, stop };
}
