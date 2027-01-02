// The engine's Messages API as the host uses it: a request, sent again where its connection failed, the engine's refusal
// in its own words, a count of a prompt, the events of a streamed reply, and what the engine says of a shed.
import { setTimeout as pause } from "node:timers/promises";
import { DECLARED } from "../tools/index.mjs";
import { told } from "./folder.mjs";

/** The waits, in ms, before a request goes out again whose connection failed with no answer. An engine that runs takes every
 *  connection, and one in some thousands fails on Windows all the same: it ended a turn of 308 s with "The engine does
 *  not answer", and the next message found the engine as it was (results/clients.md). */
const AGAIN = [50, 250, 1000];

/** Whether the connection to the engine failed, and not what was asked of it: Node's fetch says "fetch failed" where no
 *  answer came and "terminated" where one broke off. */
export const broke = e => /fetch failed|ECONNREFUSED|terminated/.test(e?.message);
/** An error for the log, with what the system said beneath Node's "fetch failed". */
export const beneath = e => [e?.message, e?.cause?.code, e?.cause?.message].filter(Boolean).join(", ");

/** What the engine says of a shed, in a count's answer or in a reply's usage (their member `keyhole_shed`), or
 *  null. Started with `--shed`, the engine makes room by itself: where a prompt has grown past its mark it holds
 *  the conversation's older steps in a short form from then on, and reads again what follows them. The host
 *  turns nothing on for that and changes no message: it shows what the engine reports. `steps`: how many steps
 *  this request put into the short form; `from` and `to`: the prompt's tokens without this shed, and with it. */
export function shed(said) {
    const { steps, from, to } = said?.keyhole_shed ?? {};
    return Number(to) < Number(from) ? { steps: Number(steps) || 0, from: Number(from), to: Number(to) } : null;
}

/** The events of a streamed reply. */
export async function* events(body) {
    const decoder = new TextDecoder();
    let held = "";
    for await (const chunk of body) {
        held += decoder.decode(chunk, { stream: true });
        for (let end; (end = held.indexOf("\n\n")) >= 0; held = held.slice(end + 2)) {
            const data = held.slice(0, end).split("\n").find(line => line.startsWith("data: "));
            if (data) yield JSON.parse(data.slice(6));
        }
    }
}

/** The engine's calls for the host's state `h` (start.mjs), at the engine's address of the moment. */
export function link(h) {
    /** A request, and what `read` takes of its answer (the answer itself, or a count's few words). Where the connection
     *  fails it goes out again after each wait of `AGAIN`, unless the turn is stopped or the app knows that its engine has
     *  ended. Nothing is done twice by that: a count changes nothing, and the engine leaves a reply whose client has gone.
     *  Node's fetch names no Origin, and the engine refuses a request that names one. */
    async function post(route, body, signal, read = res => res) {
        const sent = JSON.stringify(body);
        for (let tries = 0; ; tries++) {
            try {
                return await read(await fetch(new URL(route, h.engine), { method: "POST", headers: { "content-type": "application/json" }, body: sent, signal }));
            } catch (e) {
                if (!broke(e) || signal?.aborted || tries === AGAIN.length || h.app?.looking() === false) throw e;
                h.log(`engine: the connection for ${route} failed (${beneath(e)}): it is sent again`);
                await pause(AGAIN[tries], undefined, { signal });
            }
        }
    }
    const refusal = async res => { const said = await res.text(); try { return JSON.parse(said).error.message; } catch { return `the engine answered ${res.status}`; } };
    // The same bytes in every request of a session: the engine keeps its context only as far as a prompt starts as the last one did.
    // The MCP servers add their words to the system text and their tools after the host's own (mcp-link.mjs), the same
    // from one message to the next while the servers and their lists stay as they are. The tool
    // Show is offered while the app's setting lets the model open the preview (start.mjs, `showing`), Skill while
    // the app's setting lets the model pick skills (`picking`), and Look where the model sees pictures and the host has a
    // browser to look with (`looking`): the same for as long as one engine runs. Each turn takes them once (`h.offered`): a setting
    // changed while it runs is the next message's, since the tools stand at the prompt's start.
    const tools = () => DECLARED.filter(t => (t.name !== "Show" || h.showing?.() !== false) && (t.name !== "Skill" || h.picking?.() === true) && (t.name !== "Look" || h.looking?.() === true));
    // `keyhole_chat` names the conversation to the engine, which keeps what it has read of it on the drive under that name
    // where the setting says so (engine/src/server/saved.rs).
    const base = () => ({ model: "keyhole", system: h.mcp?.offer ? told(h.system, h.mcp.offer.instructions) : h.system,
        tools: [...(h.offered ?? tools()), ...(h.mcp?.offer?.declared ?? [])], messages: h.chat.messages, output_config: { effort: h.effort ?? h.opts.effort }, keyhole_chat: h.chat.id });
    async function count(signal, messages = h.chat.messages) {
        const said = await post("/v1/messages/count_tokens", { ...base(), messages }, signal, async res => { if (!res.ok) throw new Error(await refusal(res)); return res.json(); });
        return { held: said.input_tokens, made: shed(said) }; // the prompt as the engine will hold it: after its shed, if this request is one that sheds
    }
    return { post, refusal, tools, base, count };
}
