// The host's HTTP server. It can run commands, so it answers nobody but its own page:
// - it listens on 127.0.0.1 only, on a port the system picks;
// - every request must name that address as its Host (a name that was made to resolve here is refused) and, if
//   it says where it comes from (Origin, Sec-Fetch-Site), come from the page itself; no answer carries a
//   header that would let another site's page read it;
// - every call that does or tells anything needs the token, 32 random bytes made at each start, as a header.
//   The window's page asks for it and is given it once; whoever asks after that is refused. So it is in no
//   address and on no command line, where a command could read it from the list of processes.
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { APP } from "../common.mjs";

const CSP = "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";
export const HEADERS = { "cache-control": "no-store", "x-content-type-options": "nosniff", "referrer-policy": "no-referrer", "x-frame-options": "DENY",
    "cross-origin-resource-policy": "same-origin", "content-security-policy": CSP };
// The page's files: those under app/web of these types, by their paths there ("/" is index.html). Nothing outside
// that folder, and nothing of another type, whatever the address says.
const PAGE = path.join(APP, "web");
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2" };
function pageFile(pathname) {
    let name;
    try { name = decodeURIComponent(pathname); } catch { return null; }
    const file = path.join(PAGE, pathname === "/" ? "index.html" : name);
    const inside = path.relative(PAGE, file);
    if (!inside || inside.startsWith("..") || path.isAbsolute(inside) || !TYPES[path.extname(file)]) return null;
    return fs.statSync(file, { throwIfNoEntry: false })?.isFile() ? file : null;
}

/** A call's body, as JSON: 64 MB at most (pictures come in it). */
const body = req => new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on("data", chunk => ((size += chunk.length) > 64e6 ? reject(Object.assign(new Error("too large"), { status: 413 })) : chunks.push(chunk)));
    req.on("end", () => { try { resolve(JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}")); } catch { reject(Object.assign(new Error("not JSON"), { status: 400 })); } });
    req.on("error", reject);
});

/** Listens for the page's calls (`api`: a handler by "METHOD /path", given the body, the request and the
 *  response; what it returns is the answer, as JSON) and its files. `preview`: the live preview's own origin
 *  (preview.mjs), which the page may show in a frame and take pictures from; the page may also show in a frame a page of
 *  a server on this PC at localhost (a build tool's dev server, at any port), which is never this server's own origin
 *  (127.0.0.1) and which this server refuses (its Host must be 127.0.0.1's). Nothing else. Gives the server once it
 *  listens. */
export async function serve(token, api, preview = "") {
    const own = preview ? { ...HEADERS, "content-security-policy": CSP.replace("img-src 'self' data: blob:", `img-src 'self' data: blob: ${preview}`).replace("frame-ancestors", `frame-src ${preview} http://localhost:*; frame-ancestors`) } : HEADERS;
    const server = http.createServer(async (req, res) => {
        const here = `127.0.0.1:${server.address().port}`;
        const send = (code, what, type = "application/json") => { res.writeHead(code, { ...own, "content-type": type }); res.end(Buffer.isBuffer(what) ? what : JSON.stringify(what)); };
        try {
            // A page of another site reaches this server only through a browser, and a browser says where a request
            // comes from; a name made to resolve to 127.0.0.1 still arrives under that name.
            if (req.headers.host !== here || (req.headers.origin && req.headers.origin !== "http://" + here) || !["same-origin", "none", undefined].includes(req.headers["sec-fetch-site"])) {
                return send(403, { error: "not from the chat window" });
            }
            const pathname = new URL(req.url, "http://" + here).pathname, route = `${req.method} ${pathname}`;
            const file = req.method === "GET" && !pathname.startsWith("/api/") && pageFile(pathname);
            if (file) return send(200, fs.readFileSync(file), TYPES[path.extname(file)]);
            if (!api[route]) return send(404, { error: "no such thing" });
            const given = Buffer.from(req.headers.authorization ?? ""), wanted = Buffer.from("Bearer " + token);
            const claim = route === "POST /api/claim"; // the one call without the token: it is how the page gets it
            if (!claim && (given.length !== wanted.length || !crypto.timingSafeEqual(given, wanted))) return send(401, { error: "the token is missing or wrong" });
            if (req.method === "POST" && !/^application\/json\b/.test(req.headers["content-type"] ?? "")) return send(415, { error: "a call's body is JSON" });
            const out = await api[route](req.method === "POST" ? await body(req) : {}, req, res);
            if (out !== undefined) send(200, out);
        } catch (e) {
            if (!res.headersSent) send(e.status ?? 500, { error: e.message });
        }
    });
    await new Promise((resolve, reject) => server.once("error", reject).listen(0, "127.0.0.1", resolve));
    return server;
}
