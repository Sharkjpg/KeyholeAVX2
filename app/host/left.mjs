// What the commands of a conversation leave running for another to meet: a background command (jobs.mjs), and a web server
// started with `&`. They run on from turn to turn, and end with the first message of a new conversation, where they were in
// the way: of one task given in two conversations, one after the other, the second one's model was told of a server at port
// 8471, which was the first one's, looked at its page, and took that for an example it had been given. A program that holds no
// port runs on, to the app's end as before: a browser or an editor that a command opened may be the person's by now. So does
// a server that the person started: from the preview pane (dev-server.mjs), or beside the app. An old conversation that goes on
// ends nothing. What ended is said on the page, and to the old conversations' models: a background command's end with their
// next message, a port's with their next command (tools/listening.mjs).

/** What the others left running, for the host's state `h` (start.mjs), with the page's events. */
export function left(h, tell) {
    const ran = new Set(); // the conversations that have run a command since such an end
    return {
        /** A command of the conversation `id` is to run. */
        runs: id => ran.add(id),
        /** Before a turn of the conversation at hand: with its first message, what the others left running ends. */
        async clear() {
            const id = h.chat.id, ports = h.env.listening;
            if (h.chat.items.filter(item => item.t === "user").length === 1 && [...ran].some(other => other !== id)) {
                ran.clear();
                const commands = await h.jobs.others(id), own = h.dev.list().map(server => server.port);
                const servers = (await h.env.job?.servers((await ports?.open() ?? []).filter(l => !own.includes(l.port)))) ?? [];
                const ended = [...commands, ...servers.map(port => `the server at port ${port}`)];
                if (ended.length) tell.note("left", `Stopped what other chats left running: ${ended.join(", ")}.`);
            }
            ports?.begin(id);
        },
    };
}
