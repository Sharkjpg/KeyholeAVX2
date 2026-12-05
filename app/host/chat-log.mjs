// The engine's lines kept with each conversation. The engine's log (results/cache/code.log) is emptied at each start of
// the engine, so what it said while a conversation's turns ran goes into a file beside the conversation's own as the
// host reads it (chats.mjs, `append`): deleting the conversation deletes that file too. The log holds counts and
// seconds, never what was said (engine/src/server.rs).
//
// Whose a line is: a conversation's from the moment one of its turns runs, and still once the turn has ended, since the
// engine says the last request's figures after its reply, until another conversation's turn begins. Each start of the
// engine opens with lines of its own (the model, the load, the experts in VRAM, before any request): a conversation gets
// them ahead of its first lines from that start, so that its file reads as an engine's log does (`python -I
// lab/logparts.py FILE`). While Claude Code holds the engine its lines are no conversation's, and are not kept.

/** The keeper for the host's state `h` (start.mjs), writing through the conversations' files (`chats`). `take` gets the
 *  log's new whole lines (status.mjs, `reader`); `started` says that a new engine's log begins. */
export function chatLog(h, chats) {
    let opening = "", served = false, owner = null, given = new Set();
    return {
        take(text) {
            if (h.app?.claudeOpen()) [owner, served] = [null, true];
            else if (h.busy) [owner, served] = [h.chat.id, true];
            if (!owner) {
                if (!served) opening += text;
                return;
            }
            if (!given.has(owner)) {
                given.add(owner);
                text = opening + text;
            }
            try { chats.append(owner, text); } catch {} // a log that cannot be written now loses these lines, not the turn
        },
        started() { [opening, served, owner, given] = ["", false, null, new Set()]; },
    };
}
