#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source runtime.sh
set -u -o pipefail
# Unpack the server distribution's packages inside P01. No host package changes.
prefix="$P01_ENV/aria2"
mkdir -p "$prefix" "$TMPDIR/p01-debs"
cd "$TMPDIR/p01-debs"
for pkg in aria2 libaria2-0 libssh2-1; do
    fields=$(apt-cache show "$pkg" | awk '/^Filename:/{file=$2} /^SHA256:/ && file && !found {print file, $2; found=1}')
    read -r relative digest <<< "$fields"
    file=${relative##*/}
    curl --fail --silent --show-error --location --retry 2 \
        "https://mirrors.aliyun.com/ubuntu/$relative" --output "$file"
    printf '%s  %s\n' "$digest" "$file" | sha256sum -c -
    dpkg-deb -x "$file" "$prefix"
done
LD_LIBRARY_PATH="$prefix/usr/lib/x86_64-linux-gnu" "$prefix/usr/bin/aria2c" --version | sed -n '1p'
