#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
target=aarch64-unknown-linux-gnu
setup="apt-get install gcc-aarch64-linux-gnu qemu-user; rustup target add $target --toolchain stable"
for tool in aarch64-linux-gnu-gcc qemu-aarch64; do
    command -v $tool >/dev/null || { echo "$0 needs $tool: $setup" >&2; exit 1; }
done
rustup target list --installed --toolchain stable | grep -qx $target || { echo "$0 needs the target $target: $setup" >&2; exit 1; }
PATH="$(dirname "$(rustup which cargo --toolchain stable)"):$PATH"
export PATH CARGO_TERM_COLOR=always
export CARGO_BUILD_TARGET=$target
export CARGO_PROFILE_DEV_OPT_LEVEL=1
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu"
run() { echo "== $*"; "$@"; }
echo "== $target under qemu-user: the results of AArch64, not its timings and not the memory order of a weakly ordered machine"
unset RUSTFLAGS
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-cpu=generic"
# https://github.com/sarah-quinones/gemm/issues/31
run cargo test --no-fail-fast --features matgen,rsprobe/alloc --config profile.dev.package.gemm-f16.opt-level=3
echo "== aarch64 green"
