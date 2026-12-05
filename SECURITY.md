# Security

Keyhole runs a model on your own PC and gives it to Claude Code, which can run commands and change
files. This page says what listens where, what the engine never does, and what the tools around it
can do and how they ask.

## What listens where

- **`engine serve` listens on 127.0.0.1 only**, port 8080 unless `--port` says another
  (`engine/src/cli/serve.rs`, where the listener is bound; `engine/src/server.rs`). Nothing outside the PC
  can reach it unless you forward the port yourself.
- **It has no authentication.** Any API key is accepted, and any program running on the same PC can
  send it requests. A request's body may be at most 32 MB.
- **It refuses web pages.** A page open in a browser on the same PC can send to 127.0.0.1 too.
  Before this was closed, such a page could make the model write (it could not read the reply, but
  it took the model and the kept context from the program using them), and under a name made to
  point at this PC (DNS rebinding) it could read replies as well. Now a request with an `Origin`
  header, or with a `Host` that is not 127.0.0.1, localhost or [::1], gets 403; a request with no
  `Host` header at all is answered. The refusal of a page's request rests on the
  rule that a browser adds `Origin` to a request it sends to another site, which `docs/prior-art.md`
  ("A server on 127.0.0.1 that a web page must not reach") gives as remembered, not read; the
  refusal under rebinding does not rest on it. The server sends no CORS headers, so a client that
  runs inside a browser page cannot use it (`engine/src/server.rs`, `foreign`; `results/client.md`,
  "A web page cannot reach the server"). It was not tested with a real browser.
- **`code.sh` checks the port first**: if something already answers there, it stops instead of
  giving Claude Code to that other server.
- **Claude Code is pointed at the engine** (`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`,
  `ANTHROPIC_API_KEY=local`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, in `code.sh`). What
  Claude Code asks or does on its first start on a PC (signing in, accepting the key, trusting the
  folder) was not recorded (`docs/setup.md`, "Not recorded").

## What the engine never does

- **It runs no tools.** The model's tool calls are sent back to the client as calls; the client
  decides whether to run them (`engine/src/server.rs`). A call written without its wrapper counts only
  where the turn ends after it, so an example of the format or a line that begins like a call in the
  middle of an answer is not sent as one; and a call whose value may have been cut short at a closer it quoted goes out with arguments that are not JSON, so that no
  client runs it (`engine/src/qwen.rs`; `results/client.md`, "Calls the model writes in other
  shapes").
- **Serving, it reads no files but the model's own**: the model's files, the warm-up file, the vision
  file, in `qwen-lean` the 4-bit copies, and in `qwen-fixed8` the file of the 8-bit file's
  always-used tensors. It also looks for the file that `KEYHOLE_STOP` names, which asks it to stop. A
  picture in a request is decoded in memory from the request's bytes. (Its other commands, such as
  `run`, `verify` and `back`, also read the prompt and check files they are given.)
- **It opens no network connection.** It only listens.
- **It writes no files unless told to.** Its log goes to standard error: `code.sh` puts it in
  `results/cache/code.log`, while `serve.sh` and `chat.sh` print it in the terminal. Files are written
  only where a flag, an argument or an environment variable names one: `--save`, `--record`,
  `--learn`, `--learn-written`, `KEYHOLE_TRACE`, `KEYHOLE_SSD_LOG`, `KEYHOLE_SCORES`, and the output
  files that the commands `answer`, `mtp` and `vision` are given.
- **The log holds counts and seconds, never what was said**, unless `KEYHOLE_TEXT` is set, which
  writes the words where a prompt leaves the context. The launchers do not set it. A refused
  request's line is its kind and its counts, never the message, which may quote the request.

## What the tools for Claude Code can do

Claude Code runs every tool itself. Whether and how it asks before a tool runs is Claude Code's own
behaviour, and its permission prompts were not tested with the engine (`results/client.md`, "Web
search and fetch" and "A tool that writes a file", their "Not tested").

- **Skipping permission prompts**: `--dangerously-skip-permissions` given to `code.sh` goes on to
  Claude Code, and the model then runs commands and changes files without asking. Nothing gives it
  unless you do.
- **Bash, Edit and Read** are Claude Code's own tools: a shell command, an edit, a read, with your
  user's rights on the PC.
- **`mcp__files__write`** (`app/claude/tools-server.mjs files`) writes a text file only inside the folder Claude
  Code works in: no path out of it, none through a link that leads out of it, nothing in `.git` or
  `.claude`. Creating never overwrites a file from before the session (a file that the tool itself
  wrote in this session is written anew), and a replace that would drop more than half of a file is
  refused and asked about.
- **`mcp__web__search`** sends the query to DuckDuckGo's HTML page and returns 8 results.
- **`mcp__web__fetch`** fetches a page by `http` or `https` and returns it as text, 6,000 characters
  a call, marked as untrusted. It fetches nothing on this PC or its network: not an address written
  as such, not a name that resolves to one (loopback, private, link-local, shared, "this network"),
  and not by a redirect, whose every target is checked the same way (`app/claude/tools-server.mjs`, `check`). A
  name could answer with another address between the check and the request; the file says so.
- **Risk: a web page is untrusted text.** It may hold sentences written to steer the model. With
  permission prompts skipped, the model could read a file and send its content out in a URL without
  being asked (`results/client.md`, "Web search and fetch"). Keep the prompts on when the model
  reads the web, or remove the `web` server from `code-mcp.json`.
- **The status line**: `code.sh` gives Claude Code the `statusLine` of your
  `~/.claude/settings.json`, if it has one; that is your own script, run by Claude Code.
- **An MCP server of your own** (`KEYHOLE_MCP=NAME`, which the app sets from its setting): `code.sh`
  adds `node app/mcp.mjs serve NAME`, a client of the stdio server NAME of `~/.claude.json`,
  started with that entry's command, arguments and env. Its tools do whatever that server does.
  Claude Code asks by its own rules; allowing `call_tool` of a large server for the session allows
  every tool behind it.

## The chat window

Keyhole's own chat window is a page (`app/web`) in a window of its own and a host, `app/host`;
`docs/app.md` is its guide. The page holds no code but this repository's. The host holds the
conversation, sends it to the engine's Messages API, and runs the model's tool calls itself in the
folder it is started in. What follows is that file's own rules (its header, and the function
`decide`):

- **It answers nobody but its own page.** It listens on 127.0.0.1 only, on a port the system picks.
  Every request must name that address as its `Host`, and, if it says where it comes from (`Origin`,
  `Sec-Fetch-Site`), come from the page itself; no answer carries a header that would let another
  site's page read it. Every call that does or tells anything needs a token of 32 random bytes made
  at each start, sent as a header. The window's page asks for it and is given it once; whoever asks
  after that is refused, so the token stands in no address and on no command line, where a command
  could read it from the list of processes. By its content security policy, the page runs scripts and
  styles from the host alone and connects to nothing else.
- **What the model may do, and what you are asked first:**
  - reading (Read, Glob, Grep) inside the working folder is free; outside it, or through a link that
    leads out, it is asked, and an answer for the session allows that folder;
  - writing (Write, Edit) inside the folder is asked once a session; outside it, through a link out,
    or in `.git` or `.claude`, never, whatever was allowed;
  - every shell command is shown and asked; an answer for the session allows that exact text;
  - every call of a tool of the MCP server the settings name is shown (the server, the tool, the
    arguments) and asked; an answer for the session allows that exact call; the search of its
    tools and their descriptions call nothing and are free;
  - a fetch from the web is asked once a site; the host's own port and the engine's are never
    fetched; a web search is free;
  - in a folder that is your home folder, holds it, is a whole drive, belongs to Windows or to
    installed programs, or holds Keyhole itself, every read and every write is asked, one at a time;
  - the page has a switch that stops all asking.
- **`git` in a work folder inside Keyhole's own folder** finds no repository unless that folder has
  one of its own: the host sets `GIT_CEILING_DIRECTORIES` to Keyhole's folder for the commands it
  runs, and `code.sh` sets it for Claude Code, so a model's `git` there cannot add to, commit to or
  reset Keyhole's repository (`node app/tests/host.mjs` proves it on a scratch repository).
- **Its log** to the terminal is counts and seconds, never what was said, a command or a path.
  Conversations are kept as files under `%LOCALAPPDATA%\Keyhole\chats`, written by the host alone.
- **The Keyhole app** (`node app/main.mjs --app`, `Keyhole.cmd`): starting, stopping and
  restarting the engine, choosing a folder, changing a setting and opening Claude Code are calls
  like any other, and need the token. A value is checked by its setting's rule
  (`app/settings.mjs`) and refused otherwise; it reaches the launch scripts as one argument or
  one variable of a process started with a list of arguments and no shell around it. Further
  switches are only `KEYHOLE_` variables from a list the scripts and the engine know, with values
  of letters, digits and `. _ : / \ -`: nothing of the system's (`PATH`, `NODE_OPTIONS`, a loader's
  variables). Claude Code's terminal is opened through `cmd`'s `start`; its command line holds
  only Git's bash and `code.sh` by their paths (refused if they hold a character `cmd` would read)
  and the effort's word, and the working folder is the process's, not text on the line
  (`node app/tests/app.mjs` checks each refusal).

## Downloads

The engine downloads nothing. The model files are downloaded by hand as `docs/setup.md` says for
Qwen3.8-Flash-Next and `results/models.md` for the others; poppler (only for PDFs) as `docs/setup.md`
says, with a SHA-256 to check there; llama.cpp (only to compare against) as `docs/benchmarks.md`
says, with its zips' SHA-256 in `results/archive/baselines.md`. `qwen-fixed8`'s file of 0.38 GB is fetched,
when you run it, by `lab/qfixed8.py --fetch` from the model's repository at the revision of
`docs/setup.md`: range requests that send the file's address and the ranges and nothing else, a
reply that is not the range asked for stops it, and so does a result without the SHA-256 that
`docs/setup.md`, step 6, gives.

## Reporting a problem

Version 0.1.0 is the only version. Please report a security problem through GitHub's private
vulnerability reporting on this repository (its Security tab), not in a public issue, with what you
saw and how to repeat it.
