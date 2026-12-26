#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Installs Jet from GitHub Releases after checking its SHA-256.
#   curl -fsSL https://raw.githubusercontent.com/michael-berardi/jet/main/install.sh | sh
set -eu

REPO="https://github.com/michael-berardi/jet"

say() { printf '%s\n' "$*"; }
die() { printf 'jet install: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
usage: install.sh [--version VERSION] [--dir PATH]

  --version VERSION   release to install, such as 0.1.0 (default: the latest)
  --dir PATH          where to install (default: $JET_INSTALL_DIR or ~/.local/bin)
  -h, --help          show this help
EOF
}

fetch() { curl --proto '=https' --tlsv1.2 -fsSL --retry 3 --connect-timeout 15 "$@"; }

tmp=""
stage=""
cleanup() {
    [ -z "$tmp" ] || rm -rf "$tmp"
    [ -z "$stage" ] || rm -rf "$stage"
}

# Puts the old library back when the program could not be replaced: the two must match.
swap() {
    if [ -e "$dir/jet.metallib" ]; then
        cp -p "$dir/jet.metallib" "$stage/old.metallib" || return 1
    fi
    mv -f "$stage/jet.metallib" "$dir/jet.metallib" || return 1
    if ! mv -f "$stage/jet" "$dir/jet"; then
        if [ -e "$stage/old.metallib" ]; then
            mv -f "$stage/old.metallib" "$dir/jet.metallib"
        else
            rm -f "$dir/jet.metallib"
        fi
        return 1
    fi
}

main() {
    version=""
    dir="${JET_INSTALL_DIR:-}"
    while [ $# -gt 0 ]; do
        case "$1" in
            --version) [ $# -ge 2 ] || die "--version needs a value"; version="$2"; shift 2 ;;
            --version=*) version="${1#*=}"; shift ;;
            --dir) [ $# -ge 2 ] || die "--dir needs a value"; dir="$2"; shift 2 ;;
            --dir=*) dir="${1#*=}"; shift ;;
            -h|--help) usage; exit 0 ;;
            *) usage >&2; die "unknown option '$1'" ;;
        esac
    done
    if [ -z "$dir" ]; then
        [ -n "${HOME:-}" ] || die "HOME is not set; pass --dir PATH"
        dir="$HOME/.local/bin"
    fi

    [ "$(uname -s)" = Darwin ] || die "Jet runs on macOS only"
    # A shell under Rosetta reports x86_64 on Apple silicon.
    [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ] || die "Jet needs a Mac with Apple silicon"
    macos="$(sw_vers -productVersion)"
    major="${macos%%.*}"
    rest="${macos#"$major"}"
    rest="${rest#.}"
    minor="${rest%%.*}"
    if [ "$major" -lt 26 ] || { [ "$major" -eq 26 ] && [ "${minor:-0}" -lt 4 ]; }; then
        die "Jet needs macOS 26.4 or newer; this Mac has $macos"
    fi
    case "$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)" in
        "Apple M"[1-4]|"Apple M"[1-4]" "*) die "Jet needs an M5 or later" ;;
    esac

    if [ -z "$version" ]; then
        latest="$(fetch -o /dev/null -w '%{url_effective}' "$REPO/releases/latest")" ||
            die "could not find the latest release at $REPO/releases"
        version="${latest##*/}"
    fi
    version="${version#v}"
    printf '%s\n' "$version" | LC_ALL=C grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$' ||
        die "'$version' is not a version such as 0.1.0"

    archive="jet-v$version-darwin-arm64.tar.gz"
    base="$REPO/releases/download/v$version"
    trap cleanup EXIT
    trap 'exit 1' HUP INT TERM
    tmp="$(mktemp -d "${TMPDIR:-/tmp}/jet-install.XXXXXX")"

    say "Downloading Jet $version"
    fetch -o "$tmp/$archive" "$base/$archive" || die "could not download $base/$archive"
    fetch -o "$tmp/SHA256SUMS" "$base/SHA256SUMS" || die "could not download $base/SHA256SUMS"

    want="$(awk -v f="$archive" '$2 == f || $2 == "*" f { print $1; exit }' "$tmp/SHA256SUMS")"
    [ -n "$want" ] || die "SHA256SUMS has no entry for $archive"
    got="$(shasum -a 256 "$tmp/$archive" | awk '{ print $1 }')"
    [ "$got" = "$want" ] || die "checksum mismatch for $archive: expected $want, got $got. Nothing was installed."

    mkdir "$tmp/files"
    tar -xzf "$tmp/$archive" -C "$tmp/files" || die "could not unpack $archive"
    bin="$(find "$tmp/files" -type f -name jet | head -n 1)"
    lib="$(find "$tmp/files" -type f -name jet.metallib | head -n 1)"
    [ -n "$bin" ] || die "$archive does not contain jet"
    [ -n "$lib" ] || die "$archive does not contain jet.metallib"

    mkdir -p "$dir" || die "could not create $dir"
    dir="$(cd "$dir" && pwd)"
    [ ! -d "$dir/jet" ] || die "$dir/jet is a folder; choose another place with --dir"
    # Staged on the same volume, so that each file is replaced in one step.
    stage="$(mktemp -d "$dir/.jet-install.XXXXXX")" || die "cannot write to $dir"
    cp "$bin" "$stage/jet"
    cp "$lib" "$stage/jet.metallib"
    chmod 755 "$stage/jet"
    chmod 644 "$stage/jet.metallib"
    "$stage/jet" version >/dev/null || die "the downloaded program does not run on this Mac. Nothing was installed."
    swap || die "could not install into $dir"

    say "Installed $("$dir/jet" version) in $dir"
    case ":${PATH:-}:" in
        *":$dir:"*) say "Start with: jet serve -m /path/to/model.gguf" ;;
        *)
            say "$dir is not in your PATH. Add this line to your shell profile:"
            say "  export PATH=\"$dir:\$PATH\""
            ;;
    esac
}

main "$@"
