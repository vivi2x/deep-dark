#!/bin/bash
# What the search does with options and files that it cannot use.
#   options.sh PROGRAM GATE     pair or places: the folder that its gate comes from
program=$1 gate=$2 failures=0
case $OSTYPE in msys | cygwin) windows=yes ;; *) windows= ;; esac
folder=$(mktemp -d)
trap 'rm -r "$folder"' EXIT
echo 1 > "$folder/seeds"

# expect CODE TEXT OPTION... : the exit code, and what the output must contain
expect() {
    local code=$1 text=$2 output
    shift 2
    output=$(timeout 300 "$program" gpu=none out="$folder/out" "$@" 2>&1)
    local got=$?
    if [ $got = "$code" ] && [[ $output == *"$text"* ]]; then return; fi
    printf 'FAILED: %s: exit code %s, not %s, or no "%s"\n%s\n' "$*" $got "$code" "$text" "$output"
    failures=$((failures + 1))
}

# A tiny size, for which nearly every world passes in some biomes; count=1 is 128 worlds. It ends once the search has begun.
# Windows lets no script press Ctrl+C.
if [ ! $windows ]; then
    timeout 300 "$program" gpu=none out="$folder/out" min_size=.5 count=1 > "$folder/log" 2>&1 &
    until grep -q "seeds 128 " "$folder/log" || ! kill -0 $! 2> /dev/null; do sleep .5; done
    pkill -P $!                                               # the search itself: not every timeout passes its exit code on
    wait $!
    code=$?
    if [ $code != 0 ] || ! grep -q "seeds 128 " "$folder/log" || ! grep -q "looking for 0.50M" "$folder/log"; then
        printf 'FAILED: min_size=.5 count=1: exit code %s, or no search of 128 seeds\n%s\n' $code "$(cat "$folder/log")"
        failures=$((failures + 1))
    fi
fi
expect 2 "wrong option" min_size=0
printf 'seed\n1\n\n?2\n' > "$folder/damaged"
expect 2 "not a seed: ?2" seeds="$folder/damaged"
if ! "$program" help | grep -q serve=; then               # no card gates this biome
    expect 2 "wrong option" serve=127.0.0.1:4000
    expect 2 "wrong option" pull=127.0.0.1:4000
fi
if [ "$gate" = places ]; then                             # cards scan its worlds
    expect 1 "gpu=opencl device=99: not available" seeds="$folder/seeds" gpu=opencl device=99
fi
for file in $([ $windows ] || echo sites finds confirmed); do    # a file that cannot be written; the others need no header
    rm -f "$folder"/out.*
    echo "seed,x,z,blocks2" | tee "$folder"/out.{sites,finds,confirmed}.csv > /dev/null
    rm "$folder/out.$file.csv"
    (trap '' XFSZ; ulimit -f 0; expect 1 "out.$file.csv: File too large" seconds=1; exit $failures) || failures=$?
done

# A line that a full disk has cut off is ended before the next one.
rm -f "$folder"/out.*
printf 'seed,x,z,blocks2\n1270434664' | tee "$folder/out.sites.csv" > "$folder/out.finds.csv"
expect 0 "looking for" seconds=.1
for file in sites finds; do
    [ "$(tail -c 1 "$folder/out.$file.csv" | wc -l)" = 1 ] && continue
    echo "FAILED: out.$file.csv still ends in a broken line"
    failures=$((failures + 1))
done
[ $failures = 0 ] && echo "options: ok"
