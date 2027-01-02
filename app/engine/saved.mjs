// Chats kept on the drive (the settings `saved` and `savedGb`): what the model has read of each long chat, which the
// engine writes and takes back (engine/src/server/saved.rs), so that a chat opened again is not read again. Here: the
// folder, beside the settings; what it takes, for the page; a chat deleted, which leaves the drive too; and the folder
// cleared once the setting is off. The chats themselves are files of the app's own (host/chats.mjs) and stay.
import fs from "node:fs";
import path from "node:path";

/** Whether a file in a chat's folder is one the engine writes there. */
const ours = name => ["rows", "index", "index.new"].includes(name) || name.startsWith("state-");

/** A chat's folder cleared of what the engine writes, its index first (without it the rest is nothing), and removed
 *  where nothing else is in it. A file the engine holds open stays: the engine clears it. */
function clear(dir) {
    const names = fs.existsSync(dir) ? fs.readdirSync(dir).filter(ours).sort((a, b) => (b === "index") - (a === "index")) : [];
    for (const name of names) try { fs.unlinkSync(path.join(dir, name)); } catch {}
    try { fs.rmdirSync(dir); } catch {}
}

/** The chats kept in `folder`; `tell` is called when what they take has changed. */
export function savedChats({ folder, tell }) {
    let held = { chats: 0, bytes: 0 }, looks = 0;
    const deleted = new Set(); // the chats deleted since the engine began
    /** What the folder holds now: its chats (the start every chat has in common is none) and all their bytes. Of two looks at once the one begun last counts: the other may have
     *  counted what has been deleted since. */
    async function look() {
        const now = { chats: 0, bytes: 0 }, mine = ++looks;
        for (const chat of await fs.promises.readdir(folder, { withFileTypes: true }).catch(() => [])) {
            if (!chat.isDirectory()) continue;
            for (const name of await fs.promises.readdir(path.join(folder, chat.name)).catch(() => [])) {
                if (!ours(name)) continue;
                now.bytes += (await fs.promises.stat(path.join(folder, chat.name, name)).catch(() => null))?.size ?? 0;
                if (name === "index" && chat.name !== "_start") now.chats++;
            }
        }
        if (mine === looks && JSON.stringify(now) !== JSON.stringify(held)) { held = now; tell(); }
    }
    return {
        folder, look,
        view: () => held,
        /** Everything the engine kept goes. */
        async empty() {
            for (const chat of fs.existsSync(folder) ? fs.readdirSync(folder, { withFileTypes: true }) : []) if (chat.isDirectory()) clear(path.join(folder, chat.name));
            try { fs.rmdirSync(folder); } catch {} // not there, or something else is in it
            await look();
        },
        /** The chat `id` was deleted: the engine at `port` lets go of it (0: none runs), which may hold it and would write
         *  it again; then its folder goes. */
        async forget(id, port) {
            deleted.add(id);
            if (port) await fetch(`http://127.0.0.1:${port}/keyhole/forget`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ chat: id }) }).catch(() => {});
            clear(path.join(folder, id));
            await look();
        },
        /** The engine has ended: it writes the chat that its context holds as it ends, which takes up to 20 s, and one deleted in that time goes now. */
        ended() {
            for (const id of deleted) clear(path.join(folder, id));
            deleted.clear();
        },
    };
}
