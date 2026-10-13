#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p build resources/constellation
"${CC:-gcc}" -std=c11 -D_DEFAULT_SOURCE -O2 -Wno-format-truncation \
    -DPUFFER_CACHE_DATA -Isrc src/constellation.c -lm -o build/cache_data
raylib=${RAYLIB_DIR:-.deps/raylib-5.5_linux_amd64}
if [[ ! -f "$raylib/lib/libraylib.a" ]]; then
    echo 'Set RAYLIB_DIR to Raylib 5.5 (include/ and lib/libraylib.a).' >&2
    echo 'Official Linux archive: https://github.com/raysan5/raylib/releases/download/5.5/raylib-5.5_linux_amd64.tar.gz' >&2
    exit 1
fi
"${CC:-gcc}" -std=c11 -D_DEFAULT_SOURCE -DPLATFORM_DESKTOP -O2 -Wno-unused-result \
    -Isrc -Ivendor -I"$raylib/include" src/constellation.c \
    "$raylib/lib/libraylib.a" -l:libGL.so.1 -lm -lpthread -ldl -o build/seethestars
echo 'Built native Constellation and cache builder.'
