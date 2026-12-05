#!/usr/bin/env node
// Checks the relative links and images in the repository's tracked Markdown files.
// It reads every tracked *.md file except those under internal/ and graphify-out/, and
// finds [text](target) and ![alt](target). It skips fenced code blocks, inline code spans,
// http:, https:, mailto: and empty targets. Each other target must exist with the same
// letter case (Windows ignores case, GitHub does not). A #anchor must match a heading of
// the target Markdown file, by GitHub's slug rule, or an <a id> / <a name> anchor.
//
// Run it from anywhere inside the repository: node docs/check-links.mjs
// It prints one line per broken link and a summary. It exits with 1 when a link is broken.

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const root = execFileSync('git', ['rev-parse', '--show-toplevel'], { encoding: 'utf8' }).trim();
const files = execFileSync('git', ['ls-files', '-z', '*.md'], { cwd: root, encoding: 'utf8' })
  .split('\0')
  .filter((f) => f && !/^(internal|graphify-out)\//.test(f));

// A fence opens with three or more backticks or tildes, and closes with the same character.
const FENCE = /^\s*(`{3,}|~{3,})(.*)$/;
// An inline link or image. Group 1 is "!" for an image, group 3 is the target.
const LINK = /(!?)\[((?:[^[\]]|\[[^[\]]*\])*)\]\(\s*(<[^>]*>|(?:[^\s()]|\([^\s()]*\))*)(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\s*\)/g;

// Returns the lines outside fenced code blocks, each with its 1-based line number.
function proseLines(text) {
  const out = [];
  let fence = null;
  text.split(/\r?\n/).forEach((line, i) => {
    const m = FENCE.exec(line);
    if (fence) {
      if (m && m[1][0] === fence[0] && m[1].length >= fence.length && m[2].trim() === '') fence = null;
    } else if (m) {
      fence = m[1];
    } else {
      out.push({ no: i + 1, text: line });
    }
  });
  return out;
}

// Replaces inline code spans with spaces of the same length, so no link is found in them.
const maskCode = (line) => line.replace(/(`+)(.+?)\1(?!`)/g, (m) => ' '.repeat(m.length));

// Turns a heading's text into a GitHub anchor slug.
function slug(heading) {
  return heading
    .replace(/\s+#+$/, '')
    .replace(/`([^`]*)`/g, '$1')
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\*/g, '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N} _-]/gu, '')
    .replace(/ /g, '-');
}

const anchorCache = new Map();

// Returns the set of anchors that a Markdown file (repository-relative path) offers.
function anchorsOf(rel) {
  if (!anchorCache.has(rel)) {
    const found = new Set();
    const seen = new Set();
    for (const { text: line } of proseLines(fs.readFileSync(path.join(root, rel), 'utf8'))) {
      const h = /^\s{0,3}#{1,6}\s+(.*?)\s*$/.exec(line);
      if (h) {
        // A repeated slug gets -1, -2, ... in the order the headings appear.
        const base = slug(h[1]);
        let s = base;
        for (let i = 1; seen.has(s); i++) s = `${base}-${i}`;
        seen.add(s);
        found.add(s);
      }
      for (const a of line.matchAll(/<a\s[^>]*?\b(?:id|name)\s*=\s*["']([^"']+)["']/gi)) found.add(a[1]);
    }
    anchorCache.set(rel, found);
  }
  return anchorCache.get(rel);
}

const dirCache = new Map();

// Returns the names in a folder (cached). A file, or a folder that is missing, has no names.
function namesIn(dir) {
  if (!dirCache.has(dir)) {
    let names = [];
    try {
      names = fs.readdirSync(dir);
    } catch {
      names = [];
    }
    dirCache.set(dir, names);
  }
  return dirCache.get(dir);
}

// Checks each segment of a repository-relative path against the real names in its folder.
// Returns null when the path exists with the same letter case, else the reason.
function checkPath(rel) {
  if (rel === '..' || rel.startsWith('../')) return 'no such file';
  let cur = root;
  for (const seg of rel.split('/').filter((s) => s && s !== '.')) {
    const names = namesIn(cur);
    if (names.includes(seg)) {
      cur = path.join(cur, seg);
    } else {
      const real = names.find((n) => n.toLowerCase() === seg.toLowerCase());
      return real ? `wrong letter case: real name ${real}` : 'no such file';
    }
  }
  return null;
}

// Decodes percent-escapes in a link, keeping the raw text when they are not valid.
function safeDecode(s) {
  try {
    return decodeURIComponent(s);
  } catch {
    return s;
  }
}

let checked = 0;
const problems = [];

for (const file of files) {
  for (const { no, text } of proseLines(fs.readFileSync(path.join(root, file), 'utf8'))) {
    const masked = maskCode(text);
    let m;
    LINK.lastIndex = 0;
    while ((m = LINK.exec(masked))) {
      // Search again from the next character, so that a link nested in another one is found too.
      LINK.lastIndex = m.index + 1;
      // The "[alt](x)" part of "![alt](x)" was already seen as an image, so it is skipped.
      if (m[1] === '' && masked[m.index - 1] === '!') continue;
      const target = m[3].startsWith('<') ? m[3].slice(1, -1) : m[3];
      if (target === '' || /^(https?:|mailto:)/i.test(target)) continue;
      checked++;

      const hash = target.indexOf('#');
      const pathPart = safeDecode(hash < 0 ? target : target.slice(0, hash));
      const anchor = hash < 0 ? '' : safeDecode(target.slice(hash + 1));
      const base = pathPart.startsWith('/') ? '' : path.posix.dirname(file);
      const rel = pathPart === '' ? file : path.posix.normalize(path.posix.join(base, pathPart.replace(/^\/+/, '')));

      const reason = checkPath(rel);
      if (reason) {
        problems.push(`${file}:${no}: ${target}: ${reason}`);
      } else if (anchor !== '' && /\.md$/i.test(rel) && fs.statSync(path.join(root, rel)).isFile()) {
        if (!anchorsOf(rel).has(anchor)) problems.push(`${file}:${no}: ${target}: no heading #${anchor}`);
      }
    }
  }
}

for (const p of problems) console.log(p);
console.log(`${checked} links checked in ${files.length} files, ${problems.length} broken`);
process.exitCode = problems.length > 0 ? 1 : 0;
