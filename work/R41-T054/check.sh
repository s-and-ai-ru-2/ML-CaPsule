#!/bin/sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo_root"

output=$(mktemp)
trap 'rm -f "$output"' EXIT HUP INT TERM
if python3 -m unittest discover -s course-labs/r41-t054 -p 'test_*.py' -v >"$output" 2>&1; then
    test_status=0
else
    test_status=$?
fi
cat "$output"

test_count=$(sed -n 's/^Ran \([0-9][0-9]*\) tests\{0,1\} .*/\1/p' "$output" | tail -n 1)
if [ -z "$test_count" ] || [ "$test_count" -eq 0 ]; then
    echo "Expected a nonzero unittest count; got ${test_count:-none}." >&2
    exit 1
fi
exit "$test_status"
