#!/usr/bin/env bash
# Writes a model's large files anew, in order, on the drive they are on (docs/setup.md, step 4, "Write the large file
# anew, in order"). On some drives a model's file that has sat there for some days reads at half the drive's rate, and
# the engine's speed follows; a copy written in one go reads at the drive's rate again, with the same bytes and so the
# same output. Each load says the rate its reads got ("the drive: ... GB/s"), and the Keyhole app's look at this PC
# says when it is low. Windows only (it copies with robocopy); no administrator rights.
#
#   bash refresh.sh WORD [--delete-old]      # WORD: a launcher word (`bash chat.sh models`), or a file's path
#
# A word's files are those chat.sh names for it, each part of a split file, over 1 GB each; a path is that one file.
# For each, in turn:
#   - it refuses while a job or an engine holds the rig (an engine reads the file then), while the file's volume has
#     less free than the file's size and 8 GB to spare, and while NAME.as-downloaded is there from an earlier run;
#   - it copies the file beside itself, into rewrite-tmp/, in order (robocopy /J: unbuffered, the size set first);
#   - it compares the two byte for byte (cmp), and only if they are the same, the copy takes the file's name: the file
#     as it was first gets the second name NAME.as-downloaded (a hard link), then the copy replaces NAME in one
#     rename, so that NAME always holds a whole file. On a volume without hard links it says, before two renames, how
#     to put the file back were it to stop between them. A copy that differs is deleted and the file left as it was;
#   - with --delete-old, NAME.as-downloaded is deleted once the copy has the name.
# It holds the rig for its whole run, as a long job of rig.sh (KEYHOLE_RIG_LONG=1, at most 40 minutes): no engine
# starts meanwhile. A stop (Ctrl+C, or the job's limit) deletes the unfinished copy and leaves the file as it was.
# Here a file of 102 GB took 80 s to copy and 4 minutes to compare.
#
# KEYHOLE_DRY=1: what it would do, and nothing is done (no rig is taken, nothing is written). KEYHOLE_RIG_HELD=1 says
# that the caller holds the rig already (as for chat.sh): then no lock is taken.
set -u
MARGIN=8000000000 # bytes left free beyond the copy, for Windows and the rest
say() { echo "refresh: $*"; }
refuse() { echo "refresh: $*" >&2; exit 1; }
gb() { printf '%d.%02d' $(($1 / 1000000000)) $(($1 % 1000000000 / 10000000)); } # bytes as GB, two decimals
ms() { echo $(($(date +%s%N) / 1000000)); }
s() { printf '%d.%d' $(($1 / 1000)) $(($1 % 1000 / 100)); } # ms as seconds, one decimal
here=$(cd "$(dirname "$0")" && pwd)

word="" old_too=""
for arg in "$@"; do
    case $arg in
        --delete-old) old_too=1 ;;
        *) [ -z "$word" ] || refuse "one word or file at a time: bash refresh.sh WORD [--delete-old]"; word=$arg ;;
    esac
done
[ -n "$word" ] || refuse "bash refresh.sh WORD [--delete-old]: WORD is a launcher word (bash chat.sh models) or a file's path"
command -v robocopy > /dev/null || refuse "this script is for Windows: it copies with robocopy, which is not here"

# The files. A path is taken as it is (made whole first: the script works from its own folder, as chat.sh does).
files=()
if [ -f "$word" ]; then
    word="$(cd "$(dirname "$word")" && pwd)/$(basename "$word")"
    files=("$word")
    cd "$here" || exit 1
else
    cd "$here" || exit 1
    bash chat.sh models | cut -f1 | grep -qx -- "$word" || refuse "$word is neither a launcher word (bash chat.sh models) nor a file"
    line=$(KEYHOLE_DRY=1 KEYHOLE_COMMAND=serve bash chat.sh "$word") || exit 1
    # The dry line's words joined by spaces; a path may hold spaces, so the longest run of words that names a file is one.
    read -ra parts <<< "$line"
    named=()
    for ((i = 0; i < ${#parts[@]}; i++)); do
        p=""
        for ((j = i; j < ${#parts[@]}; j++)); do
            p="${p:+$p }${parts[j]}"
            if [[ $p == *.gguf && -f $p ]]; then named+=("$p"); i=$j; break; fi
        done
    done
    declare -A taken
    for p in "${named[@]}"; do
        # A file in parts is named by its first: every part is the model's.
        each=("$p")
        if [[ $p =~ ^(.*)-[0-9]{5}-of-([0-9]{5})\.gguf$ ]]; then
            each=()
            for ((k = 1; k <= 10#${BASH_REMATCH[2]}; k++)); do
                each+=("$(printf '%s-%05d-of-%05d.gguf' "${BASH_REMATCH[1]}" "$k" "$((10#${BASH_REMATCH[2]}))")")
            done
        fi
        for q in "${each[@]}"; do
            [ -f "$q" ] && [ "$(stat -c %s "$q")" -gt 1000000000 ] && [ -z "${taken[$q]-}" ] && { taken[$q]=1; files+=("$q"); }
        done
    done
    [ ${#files[@]} -gt 0 ] || refuse "none of $word's files over 1 GB is there (chat.sh names: ${named[*]-none})"
fi

# The rig's lock, where rig.sh keeps it: in .git, or beside the scripts in a tree that is no checkout.
shared="$(git -C "$here" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"
[ -n "$shared" ] || shared="$here/results/cache"
lock="$shared/rig.lock"
held_by() { cat "$lock/who" 2>/dev/null || echo "a job whose lock names nobody"; }

if [ -n "${KEYHOLE_DRY:-}" ]; then
    total=0
    say "would write anew, in order, ${#files[@]} file(s) of $word:"
    for f in "${files[@]}"; do
        size=$(stat -c %s "$f") free=$(df -B1 --output=avail "$(dirname "$f")" | tail -n 1)
        total=$((total + size))
        echo "  $f: $(gb "$size") GB; $(gb "$free") GB free on its volume, $(gb $((size + MARGIN))) needed$([ "$free" -lt $((size + MARGIN)) ] && echo ": too little, it would refuse")"
        echo "    copied to $(dirname "$f")/rewrite-tmp/ (robocopy /J), compared (cmp), then the copy takes the name; the file as it was $([ -n "$old_too" ] && echo "is deleted" || echo "is kept as $(basename "$f").as-downloaded")$([ -e "$f.as-downloaded" ] && echo " (it is there already: it would refuse)")"
    done
    minutes=$(((total / 1000000000 * 32 / 10 + 30) / 60)) # 3.2 s a GB: 80 s to copy and 239 to compare 102 GB here
    echo "  about $((minutes > 0 ? minutes : 1)) minute(s) at the rates of the PC this was written on (a copy at 1.3 GB/s, a compare at 0.43), the rig held meanwhile$([ -e "$lock" ] && echo "; the rig is held now, by: $(held_by): it would refuse")"
    exit 0
fi

# Outside the rig: refuse while it is held, else run again as a long job of its own.
if [ -z "${KEYHOLE_RIG_HELD:-}" ]; then
    if [ -e "$lock" ]; then
        echo "refresh: the rig is held by: $(held_by). An engine or a job reads the drive now: run this again once it has ended." >&2
        exit 75
    fi
    KEYHOLE_RIG_LONG=1 KEYHOLE_RIG_HELD=1 bash "$here/rig.sh" refresh 2400 bash "$here/refresh.sh" "$word" ${old_too:+--delete-old}
    status=$?
    [ $status -eq 75 ] && echo "refresh: the rig did not come free in 4 minutes: run this again" >&2
    [ $status -eq 124 ] && echo "refresh: stopped at the rig's limit of 40 minutes" >&2
    exit $status
fi

# Inside the rig: one file at a time.
t_all=$(ms)
for f in "${files[@]}"; do
    dir=$(dirname "$f") name=$(basename "$f")
    tmp=$dir/rewrite-tmp old=$f.as-downloaded
    size=$(stat -c %s "$f") free=$(df -B1 --output=avail "$dir" | tail -n 1)
    [ -e "$old" ] && refuse "$old is there from an earlier run: move it or delete it first; $name is as it was"
    [ "$free" -ge $((size + MARGIN)) ] || refuse "$dir has $(gb "$free") GB free; a copy of $name needs its $(gb "$size") GB and 8 GB to spare. $name is as it was"
    say "$name, $(gb "$size") GB, in $dir ($(gb "$free") GB free)"
    mkdir -p "$tmp" || refuse "no folder $tmp"
    rm -f "$tmp/$name" # a copy a stop left
    stopped() {
        trap - INT TERM HUP
        rm -f "$tmp/$name"
        rmdir "$tmp" 2> /dev/null
        echo "refresh: stopped: $name is as it was, and the unfinished copy is deleted" >&2
        exit 130
    }
    trap stopped INT TERM HUP
    t=$(ms)
    copied=$(MSYS_NO_PATHCONV=1 robocopy "$(cygpath -w "$dir")" "$(cygpath -w "$tmp")" "$name" /J /R:0 /W:0 /NP /NJH /NJS /NFL /NDL 2>&1)
    rc=$?
    t_copy=$(($(ms) - t))
    # robocopy's status: bit 1 a file copied, 8 and up a failure.
    if [ $rc -ge 8 ] || [ $((rc & 1)) -eq 0 ] || [ "$(stat -c %s "$tmp/$name" 2> /dev/null)" != "$size" ]; then
        rm -f "$tmp/$name"; rmdir "$tmp" 2> /dev/null
        refuse "robocopy did not copy $name (its status $rc): ${copied//[$'\r\n']/ }. $name is as it was"
    fi
    t=$(ms)
    cmp -s "$f" "$tmp/$name"
    same=$?
    t_cmp=$(($(ms) - t))
    echo "  copied in order in $(s $t_copy) s ($(gb $((size * 1000 / (t_copy > 0 ? t_copy : 1)))) GB/s); compared in $(s $t_cmp) s"
    if [ $same -ne 0 ]; then
        rm -f "$tmp/$name"; rmdir "$tmp" 2> /dev/null
        refuse "the copy of $name is NOT the same bytes (cmp: $same): it is deleted, and $name is as it was"
    fi
    # The swap, not to be stopped halfway: NAME always holds a whole file, the old one or the copy.
    trap '' INT TERM HUP
    unmade() { rm -f "$tmp/$name"; rmdir "$tmp" 2> /dev/null; refuse "$1: $name is as it was, and the copy is deleted"; }
    if ln "$f" "$old" 2> /dev/null; then
        mv -f "$tmp/$name" "$f" || { rm -f "$old"; unmade "the copy could not take the name $name (does a program read it?)"; }
    else
        echo "  this volume has no hard links: two renames. Were this to stop between them, put the file back with: mv \"$old\" \"$f\""
        mv "$f" "$old" || unmade "$name could not be renamed (does a program read it?)"
        mv "$tmp/$name" "$f" || { mv "$old" "$f" && unmade "the copy could not take the name $name"; refuse "the copy could not take the name: put the file back with: mv \"$old\" \"$f\"; the copy is in $tmp"; }
    fi
    trap - INT TERM HUP
    rmdir "$tmp" 2> /dev/null
    if [ -n "$old_too" ]; then
        rm -f "$old"
        echo "  the same bytes: the copy has the name $name, and the file as it was is deleted"
    else
        echo "  the same bytes: the copy has the name $name; the file as it was is $name.as-downloaded, to delete once the engine has run on the copy"
    fi
done
say "done in $(s $(($(ms) - t_all))) s"
