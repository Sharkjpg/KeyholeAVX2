// A file's SHA-256, read in pieces of 16 MB without holding up the host (a model's file is read at about 1.4 GB/s on
// the project's PC: 75 s for the 102 GB one), with its progress told as it goes and a stop that ends it.
import crypto from "node:crypto";
import fs from "node:fs";

/** The file's SHA-256 in hex. `progress(bytes)` hears how far it has read, `signal` stops it (it then throws). */
export function sha256(file, { progress = () => {}, signal } = {}) {
    return new Promise((resolve, reject) => {
        if (signal?.aborted) return reject(new Error("stopped")); // a signal stopped already fires no more
        const hash = crypto.createHash("sha256"), stream = fs.createReadStream(file, { highWaterMark: 16 << 20 });
        let done = 0;
        const stop = () => { stream.destroy(); reject(new Error("stopped")); };
        signal?.addEventListener("abort", stop, { once: true });
        stream.on("data", piece => { hash.update(piece); progress((done += piece.length)); });
        stream.on("error", e => { signal?.removeEventListener("abort", stop); reject(e); });
        stream.on("end", () => { signal?.removeEventListener("abort", stop); resolve(hash.digest("hex")); });
    });
}
