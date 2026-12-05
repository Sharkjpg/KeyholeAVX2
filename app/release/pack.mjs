// The release: one zip that holds all Keyhole needs on Windows but the models, which the app downloads. Unpacked
// anywhere, Keyhole.exe starts it: no install, no Node.js, no Git (Git for Windows only for the model's commands and
// for Claude Code). Keyhole.exe's window is WebView2, which Windows 11 has.
//
//   node app/release/pack.mjs      writes results/cache/release/Keyhole-VERSION-windows-x64.zip, says its size and SHA-256
//
// It packs what is built; it builds nothing (builds go through rig.sh). Before it:
//   cargo build --release --offline --manifest-path engine/Cargo.toml        the engine
//   cargo build --release --offline --manifest-path app/native/Cargo.toml    Keyhole.exe, the app's window (app/native)
// Node.js comes from nodejs.org's own zip of the version pinned below, checked by its SHA-256, kept in
// results/cache/release after the first time.
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { KEYHOLE } from "../common.mjs";

const NODE = { version: "26.13.1", sha256: "e2edda75bfb089654705cf65a13b58933bfd5f57148e8ebda916f58a2474f1f7" }; // nodejs.org/dist/v26.13.1/SHASUMS256.txt
const TAR = path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe"); // Windows' own bsdtar, which reads and writes zips
const at = (...parts) => path.join(KEYHOLE, ...parts);
const version = /^version = "([^"]+)"/m.exec(fs.readFileSync(at("engine", "Cargo.toml"), "utf8"))[1];
const cache = at("results", "cache", "release"), name = `Keyhole-${version}`, out = path.join(cache, name), zip = path.join(cache, `${name}-windows-x64.zip`);
const sha = file => crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
const need = (file, how) => { if (!fs.existsSync(file)) { console.error(`${path.relative(KEYHOLE, file)} is not there: ${how}`); process.exit(1); } };

need(at("engine", "target", "release", "keyhole-engine.exe"), "cargo build --release --offline --manifest-path engine/Cargo.toml");
need(at("app", "native", "target", "release", "Keyhole.exe"), "cargo build --release --offline --manifest-path app/native/Cargo.toml");

// Node.js: the official zip, checked; its node.exe and its LICENSE (Node's and its parts' licences) go into runtime/.
fs.mkdirSync(cache, { recursive: true });
const nodeZip = path.join(cache, `node-v${NODE.version}-win-x64.zip`);
if (!fs.existsSync(nodeZip)) {
    const res = await fetch(`https://nodejs.org/dist/v${NODE.version}/node-v${NODE.version}-win-x64.zip`);
    if (!res.ok) { console.error(`nodejs.org answered ${res.status}`); process.exit(1); }
    fs.writeFileSync(nodeZip, Buffer.from(await res.arrayBuffer()));
}
if (sha(nodeZip) !== NODE.sha256) { console.error(`${nodeZip} is not Node.js ${NODE.version}'s zip (its SHA-256 differs): delete it and run this again`); process.exit(1); }

fs.rmSync(out, { recursive: true, force: true });
fs.rmSync(zip, { force: true });
const copy = (from, to = from) => fs.cpSync(at(...from.split("/")), path.join(out, ...to.split("/")), { recursive: true });
// The app, without its checks, its window's sources and this script.
fs.cpSync(at("app"), path.join(out, "app"), { recursive: true, filter: f => !/[\\/]app[\\/](tests|native|release)([\\/]|$)/.test(f) });
copy("engine/target/release/keyhole-engine.exe", "bin/keyhole-engine.exe");
copy("app/native/target/release/Keyhole.exe", "Keyhole.exe");
// The warm-ups a start reads (which experts an article used; a start fills VRAM and RAM from them).
for (const f of ["qwen-warm-wiki-1200.bin", "qwen4-35b-warm-wiki-1200.bin"]) copy(`engine/fixtures/${f}`);
// Claude Code on the engine (the app's button; it needs Git for Windows), and the papers.
for (const f of ["code.sh", "code-mcp.json", "README.md", "LICENSE", "NOTICE", "CREDITS.md", "SECURITY.md", "CHANGELOG.md"]) copy(f);
for (const f of ["app.md", "setup.md", "modes.md", "limits.md"]) copy(`docs/${f}`);
fs.mkdirSync(path.join(out, "runtime"), { recursive: true });
for (const f of ["node.exe", "LICENSE"]) {
    const done = spawnSync(TAR, ["-x", "-f", nodeZip, "-C", path.join(out, "runtime"), "--strip-components", "1", `node-v${NODE.version}-win-x64/${f}`], { encoding: "utf8" });
    if (done.status !== 0) { console.error(`tar could not take ${f} out of Node.js's zip: ${done.stderr}`); process.exit(1); }
}
fs.mkdirSync(path.join(out, "models"));
fs.writeFileSync(path.join(out, "models", "README.txt"), "The models' files go here. Keyhole's Models screen downloads them; or name another folder there.\r\n");

// The zip, of the folder by its name, so that it unpacks into one folder.
const made = spawnSync(TAR, ["-a", "-c", "-f", zip, "-C", cache, name], { encoding: "utf8" });
if (made.status !== 0) { console.error(`tar could not make the zip: ${made.stderr}`); process.exit(1); }
const files = (dir => { let n = 0; const walk = d => fs.readdirSync(d, { withFileTypes: true }).forEach(e => (e.isDirectory() ? walk(path.join(d, e.name)) : n++)); walk(dir); return n; })(out);
console.log(`${zip}\n  ${files} files, ${(fs.statSync(zip).size / 1e6).toFixed(1)} MB; SHA-256 ${sha(zip)}`);
