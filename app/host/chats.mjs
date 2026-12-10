// Conversations: one file each in the chats folder (%LOCALAPPDATA%\Keyhole\chats), written whole under another name
// and then renamed, so that none is left half; and beside it, ID.log, the engine's lines of its turns (chat-log.mjs),
// which goes with it when it is deleted, as its background jobs' output does (jobs\ID beside the chats folder, jobs.mjs).
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fail } from "../common.mjs";
import { change } from "./tell.mjs";

const ID = /^[0-9a-z]{6,12}-[0-9a-f]{8}$/;
const brief = c => ({ id: c.id, title: c.title, updated: c.updated, folder: c.folder });

/** A new conversation in `folder`: what the model is sent (`messages`), what the page shows (`items`, which a
 *  compaction leaves whole), and for each write or edit the file as it was before (`undo`), so that the person can
 *  put it back. */
export const fresh = folder => ({ v: 1, id: Date.now().toString(36) + "-" + crypto.randomBytes(4).toString("hex"), title: "", created: Date.now(),
    updated: Date.now(), folder, messages: [], items: [], undo: {} });

/** The conversations kept in `dir`, newest first, each by its id, title, last change and folder.
 *  shortcut: every conversation is read whole at the start for its title; an index beside them if hundreds make the start slow. */
export function kept(dir) {
    return (fs.existsSync(dir) ? fs.readdirSync(dir) : []).flatMap(name => {
        try { return name.endsWith(".json") ? [brief(JSON.parse(fs.readFileSync(path.join(dir, name), "utf8")))] : []; } catch { return []; }
    }).filter(c => ID.test(c.id ?? "")).sort((a, b) => b.updated - a.updated);
}

/** Saving, opening and deleting the conversations of the host's state `h` (start.mjs). */
export function chats(h, tell) {
    const place = id => { if (!ID.test(id)) throw fail(400, "no such conversation"); return path.join(h.opts.chats, id + ".json"); };
    /** Writes the conversation at hand, unless nothing is in it yet. */
    function save() {
        const chat = h.chat;
        if (!chat.items.length) return;
        chat.updated = Date.now();
        fs.mkdirSync(h.opts.chats, { recursive: true });
        fs.writeFileSync(place(chat.id) + ".part", JSON.stringify(chat));
        fs.renameSync(place(chat.id) + ".part", place(chat.id));
        h.chats = [brief(chat), ...h.chats.filter(c => c.id !== chat.id)];
        tell.listed();
    }
    /** A kept conversation, read. A call that was waiting or running when the host ended was not finished. */
    function load(id) {
        let loaded;
        try { loaded = JSON.parse(fs.readFileSync(place(String(id)), "utf8")); } catch (e) { throw e.status ? e : fail(404, "that conversation is gone"); }
        if (loaded.id !== id || !Array.isArray(loaded.messages) || !Array.isArray(loaded.items)) throw fail(400, "that file is not a conversation");
        for (const item of loaded.items) {
            if (item.t === "tool" && !["done", "error", "denied"].includes(item.state)) change(item, { state: "denied", result: "not finished: the window was closed", ask: null, json: null });
        }
        return loaded;
    }
    const logOf = id => place(id).replace(/\.json$/, ".log");
    /** Adds the engine's lines to a conversation's log. One that is not kept, never saved or deleted since, gets none. */
    function append(id, text) {
        if (fs.existsSync(place(id))) fs.appendFileSync(logOf(id), text);
    }
    /** Changes the items of a kept conversation that is not the one shown (a background job of it has ended, jobs.mjs). */
    function change(id, fn) {
        if (id === h.chat.id) return;
        try {
            const kept = JSON.parse(fs.readFileSync(place(id), "utf8"));
            fn(kept.items);
            fs.writeFileSync(place(id) + ".part", JSON.stringify(kept));
            fs.renameSync(place(id) + ".part", place(id));
        } catch {} // one deleted since, or not kept yet: nothing to change
    }
    function remove(id) {
        fs.rmSync(place(String(id)), { force: true });
        fs.rmSync(logOf(String(id)), { force: true });
        try { fs.rmSync(path.join(path.dirname(h.opts.chats), "jobs", String(id)), { recursive: true, force: true }); } catch {} // its background jobs' output, but a file a job still writes
        h.chats = h.chats.filter(c => c.id !== id);
    }
    return { save, load, remove, append, change };
}
