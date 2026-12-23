// Whether a release's file is the project's own: its signature checked with the project's public keys before an update of
// that file is unpacked (update-install.mjs). GitHub's SHA-256 of a file says that the download is whole; it says the same
// of a file that somebody else put up with a stolen GitHub account. The private key is on no computer of GitHub's: it
// stays on the PC that makes the releases, where app/release/sign.mjs signs with it. The signature is Ed25519's, over a
// short text that names the project, the version, the file and its SHA-256, so that a good signature of an earlier
// release, or of the other system's file, is none for this one. It is a file of the release beside the one it is for
// (NAME.sig): one line of base64. No setting, switch or variable turns the check off or adds a key.
import crypto from "node:crypto";

/** The public keys whose signature the app takes, each as sign.mjs --new-key prints it (base64 of the key's SPKI form,
 *  which begins with MCowBQYDK2VwAyEA). One good signature by any of them is enough, so a spare key, whose private half
 *  is kept in another place than the first's, can sign the next release if the first is lost. A copy of Keyhole knows
 *  the keys it was released with: a new key signs releases only after one signed with an older key has brought it.
 *  While the list is empty every update is refused, and app/release/pack.mjs and pack-linux.mjs pack nothing. */
export const KEYS = [
    "MCowBQYDK2VwAyEAKC1HfnX6P8S3zJ2Qt3LyKlpbhk55VtJtUuOV3zws3r0=", // the key in use
    "MCowBQYDK2VwAyEAVFtIByP1zOTyid8/NTiowAWvTBA6CgZ5CxCVu1yshxo=", // the spare
];

/** The end of a signature file's name, after the name of the file it is for. */
export const SIG = ".sig";

/** What is signed for a release's file: these four lines, each ended by a line feed. */
export const signedText = ({ version, name, sha }) => `Keyhole release\nversion ${version}\nfile ${name}\nsha256 ${sha}\n`;

function publicKey(text) {
    const key = crypto.createPublicKey({ key: Buffer.from(text, "base64"), format: "der", type: "spki" });
    if (key.asymmetricKeyType !== "ed25519") throw new Error("not an Ed25519 key");
    return key;
}

/** Whether `signature`, a signature file's text, is one of the `keys`' for this version, file name and SHA-256. */
export function signed(file, signature, keys = KEYS) {
    if (!/^[A-Za-z0-9+/]{86}==\r?\n?$/.test(signature)) return false; // the 64 bytes of a signature, whole
    const text = Buffer.from(signedText(file)), bytes = Buffer.from(signature, "base64");
    return keys.some(key => crypto.verify(null, text, publicKey(key), bytes));
}

/** What is wrong with the list of keys, for the packers and the signer: that it is empty, or that one of it is no key;
 *  "" where it is fine. */
export function keysWrong(keys = KEYS) {
    if (!keys.length) return "KEYS in app/host/update-key.mjs is empty, so no copy of this release could take an update: put the project's public key there (node app/release/sign.mjs --new-key FILE.key makes a pair)";
    for (const key of keys) try { publicKey(key); } catch { return `KEYS in app/host/update-key.mjs holds what is no Ed25519 public key: ${key}`; }
    return "";
}
