#!/bin/sh
# Build the module, pack it with a static init into an initramfs, and boot the
# running kernel in a throwaway KVM guest. The guest loads the module without
# the parameter, with arm=0, and with arm=1, then powers off. Nothing loads on
# the host.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
release=$(uname -r)
kernel=${X87_KMOD_KERNEL:-/usr/lib/modules/$release/vmlinuz}
if [ -n "${X87_KMOD_WORK:-}" ]; then
  work=$X87_KMOD_WORK
else
  work=$(mktemp -d)
  trap 'trash-put "$work" 2>/dev/null || true' EXIT
fi
make -C "$here" >/dev/null
mkdir -p "$work/root"
cc -O2 -static -o "$work/root/init" "$here/init.c"
cp "$here/x87_probe.ko" "$work/root/"
(cd "$work/root" && printf 'init\nx87_probe.ko\n' | cpio -o -H newc 2>/dev/null | zstd -q -f -o "$work/initrd.zst")
timeout 90 qemu-system-x86_64 -enable-kvm -cpu host -m 256 -nographic -no-reboot \
  -kernel "$kernel" -initrd "$work/initrd.zst" \
  -append 'console=ttyS0 loglevel=8 panic=-1 rdinit=/init' 2>&1 | grep -a -E 'x87_probe|init:|Kernel panic|Oops|BUG'
