// The MCP server whose tools the model may call: the one the app's setting "MCP server" names (`opts.mcp` without
// the app), by its name in Claude Code's configuration (app/mcp.mjs). It is started when a turn needs it, in the
// working folder, and again at a call after it has ended; it is ended when the setting or the folder changes, and
// with the host. What the model is offered of it goes into the system text and the tools: its tools as they are,
// or three that find, describe and call them. The host's log has its counts and seconds, never its name, a tool's
// name or what was said.
import { keep } from "../mcp.mjs";

/** The MCP server of the host's state `h` (start.mjs), held in `h.mcp`: { name, kept, offered, declared, own }, where
 *  `own` maps a tool's name as declared to the server's own name of it. */
export function mcpLink(h, tell) {
    const chosen = () => (h.opts.app ? h.opts.app.settings.get().mcp : h.opts.mcp) || "";
    const unserve = () => { h.mcp?.kept.close(); h.mcp = null; };
    /** The server's offer, started first if it is not running; null without a server, or if it cannot be used. */
    async function ready() {
        const name = chosen();
        if (h.mcp && h.mcp.name !== name) unserve();
        if (!name) return null;
        const at = (h.mcp ??= { name, kept: keep(name, { config: h.opts.claudeConfig, cwd: () => h.root }), offered: null, declared: [], own: new Map() });
        try {
            const offered = await at.kept.ready();
            if (offered !== at.offered) {
                const named = t => `mcp__${name}__${t.name.replace(/[^A-Za-z0-9_-]/g, "_")}`; // as Claude Code names a server's tools
                Object.assign(at, { offered, declared: offered.tools.map(t => ({ name: named(t), description: t.description ?? "", input_schema: t.inputSchema ?? { type: "object" } })),
                    own: new Map(offered.tools.map(t => [named(t), t.name])) });
                h.log(`mcp: a server started in ${offered.started.toFixed(1)} s: ${offered.count} tools, ${offered.size} characters of definitions, `
                    + `offered ${offered.direct ? "as they are" : "through three tools"}; ${offered.instructions.length} characters of system text`);
            }
            return offered;
        } catch (e) {
            Object.assign(at, { offered: null, declared: [], own: new Map() });
            tell.note("error", `The MCP server ${name} could not be used: ${e.message}. The model goes on without it.`);
            return null;
        }
    }
    return { chosen, unserve, ready };
}
