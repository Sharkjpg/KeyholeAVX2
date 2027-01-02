# Keyhole in a terminal

`keyhole-cli` with no command, in a terminal, is the app itself drawn as text: the same models, chats, tools, permissions and settings as in the window ([app.md](app.md)), and the same engine. A chat begun in the window goes
on here, and the other way round. It needs nothing beside what Keyhole brings. It should work over SSH as well; that was not tried yet. The model works in the folder you start it in.

```
cd ~/my-game
/path/to/Keyhole/keyhole-cli          # on Windows: C:\path\to\Keyhole\keyhole-cli
```

One Keyhole runs at a time, since one engine fits the graphics card: close the window first. Leaving stops the engine.

There are four screens, named in the first line: Chat, Engine, Models and Log. Tab goes to the next, Shift+Tab to the one before, and Esc from any of them back to the chat. The last line names the keys of the screen you are on.

## Models

![The Models screen: the name, the files with their speeds, the chosen one's effort and context, and the last chats](../assets/screenshots/terminal-models.png)

Your files, the ones this PC would do best with, and your chats. ↑ and ↓ choose, Enter starts a model, downloads one that is not here (Enter again goes on with a paused one), or opens a chat. Beside the list stands what the chosen file writes and
reads a second, as the Benchmark tab measured it on this PC, or else on the reference PC, which it then says; and what it takes of the graphics card and of RAM.

| Key | What it does |
|---|---|
| `e` | the effort: how long the model thinks before it answers. All of the model's own stand there, the chosen one filled; Shift+E goes the other way |
| `c` | the context: how much the model can hold, in tokens and in pages of 500 words. The violet end of the VRAM bar is what it takes of the card once it is full; Shift+C goes the other way |
| `s` | the settings that a start of this file takes: ← and → change one, figures can be typed, `d` puts the default back |
| `/` | searches the files and chats as you type; Esc ends it |
| `a` | every file of the list, or the few again |
| `p`, Delete | pauses a download; deletes a file, pressed twice, or takes one of your own off the list, which leaves the file where it is |
| `+` | adds a model file of your own ([app.md](app.md)) by its path, typed or pasted |
| `q` | leaves |

## Chat

![A chat on a wide terminal: edits of a file in frames, and the engine's speed, memory, experts and loads beside them](../assets/screenshots/terminal-chat.png)

What you said stands on a strip, what the model writes, changes and runs in frames of their own, and its small steps (thinking, a file read, a search) on one line together. On a terminal of 112 columns and 24 lines or more the engine's panels stand
beside it: the speed as it writes, the memory, where the experts lie, and this PC's loads. On a smaller one the last line says the speed, the share of the context that is used and the engine's VRAM.

| Key | What it does |
|---|---|
| Enter | sends the message; a line that ends in `\`, or Ctrl+J, begins another line |
| Esc | stops the reply, or goes back to the newest lines |
| Ctrl+E | the next effort, from your next message on. The engine goes on running; it reads the chat again once, since every model's prompt begins with its effort, and the last line says about how long that takes |
| Ctrl+O | thinking, commands' output and changes whole, or short again |
| Page Up and Down, ↑ and ↓ while the box is empty, the wheel | move through the chat |
| ↑ and ↓ with something typed, Ctrl+P and Ctrl+N | the messages sent before |
| Ctrl+C | stops the reply, then empties the box; twice: leaves |

`/model`, `/chats`, `/new`, `/effort low`, `/engine`, `/log`, `/folder PATH`, `/stop` and `/quit` are commands; `/` shows them, and Tab takes the first. Another word after `/` is one of your skills ([app.md](app.md#skills)).

When the model wants to run a command, write a file, or read outside the folder, the question stands in a frame under the chat with what it is about: `y` allows it once, `a` for the session, `n` or Esc refuses. A command
longer than the screen has to be scrolled to its end before it can be allowed, and no key counts in the first half second. What may be allowed, and what is never asked, is the app's ([app.md](app.md#what-it-may-do-what-it-asks-what-it-never-does)).

## Engine and Log

![The Engine screen: the writing speed as a graph, the reply in figures, the loads, the experts, the memory and the log's last lines](../assets/screenshots/terminal-engine.png)

Engine shows the writing speed of the last replies as a graph, the reply and the session in figures, the loads of the graphics card, the processor and the drive, the experts, the memory, and the engine's last lines. `x`, pressed twice, stops the engine.
Log is the engine's whole log, as it is written; ↑ and ↓ go back through it, End comes to the newest.

To run a model for another program and only watch it here, start it on the Models screen and stay on Engine: other programs reach it as they reach the window's ([other-tools.md](other-tools.md)).

## What it does not show

Pictures, the page preview and the Benchmark tab; and of the settings the folders, LoRA files and further switches. Those are the window's. The settings themselves are shared, so what you set there holds here.

It paints a dark ground of its own. It asks the terminal for 24-bit colour where the terminal says it has it (Windows' always do), for 256 colours elsewhere, and for none where `NO_COLOR` is set. The graphs are drawn with braille signs, which nearly
every terminal's font has; the text console of Linux, without a desktop, does not. What the model, a file or a command wrote reaches the terminal as words alone: every control character is shown as a dot.

While a reply is written the screen is drawn some twelve times a second, a picture in about a millisecond of one processor core, so that it takes next to nothing from the model.

## How it is made

`app/tui/`: `main.mjs` starts the app's host in its own process and is its page, over the same events and calls as the window's (`app/web/state.js`). A screen a file: `chat.mjs` with the conversation (`items.mjs`, `prose.mjs`) and the questions (`ask.mjs`),
`engine.mjs`, `models.mjs` with `settings.mjs`, and `log.mjs`; `top.mjs` has the lines over and under them, `panels.mjs` the engine's panels, and `now.mjs` the figures they draw. They are put together on a grid of cells (`cells.mjs`) from frames, graphs and bars
(`paint.mjs`, `logo.mjs`); `box.mjs`, `keys.mjs`, `screen.mjs`, `text.mjs` and `theme.mjs` are the terminal's side. `node app/tests/tui.mjs` checks it with the scripted engine; with `--pictures DIR` it writes each screen as a web page.

The frames, the tabs and the large name follow [niclashoyer's keyhole-dashboard](https://github.com/niclashoyer/keyhole-dashboard), a terminal dashboard for Keyhole's engine in Rust, which shows the card's power, temperature and fan too.
