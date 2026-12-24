#!/usr/bin/env python3
"""Assemble src/covar_arm64.s and emit standalone zero-dylib ARM64 Mach-O binary dist/covar_arm64.

Guarantees:
  - Size <= 65,536 bytes
  - ZERO libc/libm/dylib imports (otool -L empty, nm -u empty with rc=0)
  - Separate __TEXT,__text (100% pure instructions) and __TEXT,__const (FP64 constants)
  - Zero relocations; patches the single PIE-safe PC-relative `adr x27, __const` at offset 0
  - Ad-hoc codesigned (`codesign -s - -f`) and verified (`codesign -vvv`)
  - Disassembly audited via `objdump -d` for ZERO `x18`, ZERO `udf`, ZERO `<unknown>`
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASM_SRC = ROOT / "src" / "covar_arm64.s"
OUT_BIN = ROOT / "dist" / "covar_arm64"

VM_BASE = 0x100000000
PAGE = 0x4000  # 16,384 B Apple Silicon page
CODE_OFF = 0x400


def extract_sections_from_obj(obj_path: Path) -> tuple[bytearray, bytes]:
    """Parse Mach-O 64-bit relocatable object and extract __TEXT,__text and __TEXT,__const."""
    raw = obj_path.read_bytes()
    magic, cputype, _cpusub, filetype, ncmds, _sizeofcmds, _flags, _res = struct.unpack_from("<IIIIIIII", raw, 0)
    if magic != 0xFEEDFACF or cputype != 0x0100000C or filetype != 1:
        raise RuntimeError(f"Unexpected object header: magic={magic:#x} cputype={cputype:#x} filetype={filetype}")

    text_bytes: bytearray | None = None
    const_bytes: bytes | None = None
    off = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", raw, off)
        if cmd == 0x19:  # LC_SEGMENT_64
            nsects = struct.unpack_from("<I", raw, off + 64)[0]
            soff = off + 72
            for _s in range(nsects):
                sectname = raw[soff : soff + 16].split(b"\x00", 1)[0].decode("ascii")
                segname = raw[soff + 16 : soff + 32].split(b"\x00", 1)[0].decode("ascii")
                _addr, size, foff, _align, _reloff, nreloc = struct.unpack_from("<QQIIII", raw, soff + 32)
                if nreloc != 0:
                    raise RuntimeError(f"Section {segname},{sectname} has {nreloc} unexpected relocations")
                if segname == "__TEXT" and sectname == "__text":
                    text_bytes = bytearray(raw[foff : foff + size])
                elif segname == "__TEXT" and sectname == "__const":
                    const_bytes = bytes(raw[foff : foff + size])
                soff += 80
        off += cmdsize

    if text_bytes is None or const_bytes is None:
        raise RuntimeError("Missing __TEXT,__text or __TEXT,__const in object file")
    return text_bytes, const_bytes


def encode_adr(rd: int, pc_delta: int) -> int:
    """Encode ARM64 `adr Xd, #pc_delta` (signed 21-bit immediate)."""
    if not (-(1 << 20) <= pc_delta < (1 << 20)):
        raise ValueError(f"adr offset out of range: {pc_delta}")
    imm = pc_delta & 0x1FFFFF
    immlo = imm & 0x3
    immhi = (imm >> 2) & 0x7FFFF
    return (0 << 31) | (immlo << 29) | (0b10000 << 24) | (immhi << 5) | (rd & 0x1F)


def build_macho(text_bytes: bytearray, const_bytes: bytes) -> bytes:
    """Pack pure __text + __const into standalone zero-dylib ARM64 Mach-O executable."""
    const_off = (CODE_OFF + len(text_bytes) + 15) & ~15
    total_text_end = const_off + len(const_bytes)
    text_vmsize = ((total_text_end + PAGE - 1) // PAGE) * PAGE

    # Patch first instruction: `adr x27, #(const_off - CODE_OFF)`
    first_insn = struct.unpack_from("<I", text_bytes, 0)[0]
    expected_placeholder = encode_adr(27, 0)
    if first_insn != expected_placeholder:
        raise RuntimeError(f"Unexpected first instruction {first_insn:#010x}, expected adr x27, . ({expected_placeholder:#010x})")
    struct.pack_into("<I", text_bytes, 0, encode_adr(27, const_off - CODE_OFF))

    # Minimal 1-symbol LC_SYMTAB containing `_main` in __TEXT,__text (sect 1) so `nm -u` is empty with rc=0
    sym_strtab = b"\x00_main\x00\x00\x00"  # 8-byte aligned
    # nlist_64: n_strx(4), n_type(1)=N_SECT|N_EXT(0x0f), n_sect(1)=1, n_desc(2)=0, n_value(8)
    nlist_main = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, VM_BASE + CODE_OFF)
    symoff = text_vmsize
    stroff = symoff + len(nlist_main)
    linkedit_filesize = len(nlist_main) + len(sym_strtab)

    # Load commands:
    # 1. LC_SEGMENT_64 __PAGEZERO
    lc_pagezero = struct.pack("<II16sQQQQiiii", 0x19, 72, b"__PAGEZERO", 0, VM_BASE, 0, 0, 0, 0, 0, 0)
    # 2. LC_SEGMENT_64 __TEXT with 2 sections (__text, __const)
    lc_text = struct.pack(
        "<II16sQQQQiiii",
        0x19,
        72 + 2 * 80,
        b"__TEXT",
        VM_BASE,
        text_vmsize,
        0,
        text_vmsize,
        5,  # maxprot RX
        5,  # initprot RX
        2,  # nsects
        0,
    )
    sect_text = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text",
        b"__TEXT",
        VM_BASE + CODE_OFF,
        len(text_bytes),
        CODE_OFF,
        2,  # 2^2 = 4-byte align
        0,
        0,
        0x80000400,  # S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
        0,
        0,
        0,
    )
    sect_const = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__const",
        b"__TEXT",
        VM_BASE + const_off,
        len(const_bytes),
        const_off,
        4,  # 2^4 = 16-byte align
        0,
        0,
        0,  # S_REGULAR (not code -> objdump -d never disassembles data!)
        0,
        0,
        0,
    )
    # 3. LC_SEGMENT_64 __LINKEDIT
    lc_linkedit = struct.pack(
        "<II16sQQQQiiii",
        0x19,
        72,
        b"__LINKEDIT",
        VM_BASE + text_vmsize,
        PAGE,
        text_vmsize,
        linkedit_filesize,
        1,
        1,
        0,
        0,
    )
    # 4. LC_BUILD_VERSION (macOS 14.0 — supports zero LC_LOAD_DYLIB standalone execution)
    lc_build = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
    # 5. LC_UUID (0x1b, 24 bytes: deterministic hash of __text + __const)
    import hashlib
    uuid16 = hashlib.sha256(bytes(text_bytes) + const_bytes).digest()[:16]
    lc_uuid = struct.pack("<II16s", 0x1B, 24, uuid16)
    # 6. LC_LOAD_DYLINKER (/usr/lib/dyld — required by Apple Silicon XNU, zero LC_LOAD_DYLIB)
    dylinker = b"/usr/lib/dyld\x00"
    dylinker_sz = ((12 + len(dylinker) + 7) // 8) * 8
    lc_dylinker = struct.pack("<III", 0xE, dylinker_sz, 12) + dylinker.ljust(dylinker_sz - 12, b"\x00")
    # 7. LC_MAIN
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, CODE_OFF, 0)
    # 8. LC_SYMTAB
    lc_symtab = struct.pack("<IIIIII", 0x2, 24, symoff, 1, stroff, len(sym_strtab))

    cmds = lc_pagezero + lc_text + sect_text + sect_const + lc_linkedit + lc_build + lc_uuid + lc_dylinker + lc_main + lc_symtab
    if 32 + len(cmds) > CODE_OFF:
        raise RuntimeError(f"Mach-O headers ({32 + len(cmds)} B) exceed CODE_OFF ({CODE_OFF})")

    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 8, len(cmds), 0x00200085, 0)

    buf = bytearray(text_vmsize + linkedit_filesize)
    buf[0 : len(hdr)] = hdr
    buf[len(hdr) : len(hdr) + len(cmds)] = cmds
    buf[CODE_OFF : CODE_OFF + len(text_bytes)] = text_bytes
    buf[const_off : const_off + len(const_bytes)] = const_bytes
    buf[symoff : symoff + len(nlist_main)] = nlist_main
    buf[stroff : stroff + len(sym_strtab)] = sym_strtab
    return bytes(buf)


def audit_binary(bin_path: Path) -> dict[str, int]:
    """Audit size, zero imports, codesign validity, NEON count, and spotless disassembly."""
    size = bin_path.stat().st_size
    if size > 65536:
        raise RuntimeError(f"Binary size {size} exceeds 65,536 byte ceiling")

    nm_res = subprocess.run(["nm", "-u", str(bin_path)], capture_output=True, text=True, check=False)
    if nm_res.returncode != 0 or nm_res.stdout.strip() != "":
        raise RuntimeError(f"nm -u failed or non-empty: rc={nm_res.returncode}, out={nm_res.stdout!r}, err={nm_res.stderr!r}")

    otool_out = subprocess.check_output(["otool", "-L", str(bin_path)], text=True)
    dylib_lines = [ln.strip() for ln in otool_out.splitlines()[1:] if ln.strip()]
    if dylib_lines:
        raise RuntimeError(f"Unexpected dylib imports in otool -L: {dylib_lines}")

    cs_res = subprocess.run(["codesign", "-vvv", str(bin_path)], capture_output=True, text=True, check=False)
    if cs_res.returncode != 0:
        raise RuntimeError(f"codesign -vvv failed: {cs_res.stderr}")

    dis = subprocess.check_output(["objdump", "-d", str(bin_path)], text=True)
    insn_lines = [ln for ln in dis.splitlines() if re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+", ln)]
    if not insn_lines:
        raise RuntimeError("Empty disassembly")

    bad_x18 = [ln for ln in insn_lines if re.search(r"\b[xw]18\b", ln)]
    bad_udf = [ln for ln in insn_lines if re.search(r"\budf\b|<unknown>", ln)]
    bad_sp_xzr = [
        ln
        for ln in insn_lines
        if re.search(r"\[[xw]zr\b", ln)
        or re.search(r"\b(ldr|str|ldp|stp)\s+sp\b", ln)
        or re.search(r"\b(and|orr|eor|mul|udiv|sdiv|lsl|lsr|asr|br|blr)\s+.*\bsp\b", ln)
    ]
    if bad_x18:
        raise RuntimeError(f"Forbidden x18/w18 register use found ({len(bad_x18)}): {bad_x18[:3]}")
    if bad_udf:
        raise RuntimeError(f"Forbidden udf/<unknown> found ({len(bad_udf)}): {bad_udf[:3]}")
    if bad_sp_xzr:
        raise RuntimeError(f"Suspicious SP/XZR misuse found ({len(bad_sp_xzr)}): {bad_sp_xzr[:3]}")

    # Apple objdump puts vector arrangement on the mnemonic (e.g. `fmla.2d v16, v0, v4[0]`)
    # and uses `q0..q31` for 128-bit NEON loads/stores (`ldp q0, q1, ...`).
    neon_arith = sum(1 for ln in insn_lines if re.search(r"\.(2d|16b|4s|2s|8b|8h|4h)\b|\bv\d+\.", ln))
    neon_q_ldst = sum(1 for ln in insn_lines if re.search(r"\bq\d+\b", ln))
    neon_total = sum(1 for ln in insn_lines if re.search(r"\.(2d|16b|4s|2s|8b|8h|4h)\b|\bv\d+\.|\bq\d+\b", ln))
    return {
        "bytes": size,
        "total_insns": len(insn_lines),
        "neon_arith_insns": neon_arith,
        "neon_q_ldst_insns": neon_q_ldst,
        "neon_insns": neon_total,
    }


def main() -> int:
    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpd:
        obj_path = Path(tmpd) / "covar_arm64.o"
        subprocess.run(["clang", "-c", "-arch", "arm64", str(ASM_SRC), "-o", str(obj_path)], check=True)
        text_bytes, const_bytes = extract_sections_from_obj(obj_path)

    macho = build_macho(text_bytes, const_bytes)
    OUT_BIN.write_bytes(macho)
    os.chmod(OUT_BIN, 0o755)
    subprocess.run(["codesign", "-s", "-", "-f", str(OUT_BIN)], check=True, capture_output=True)
    stats = audit_binary(OUT_BIN)
    print(
        f"[ok] Emitted {OUT_BIN.relative_to(ROOT)}: {stats['bytes']:,} B "
        f"(<= 65,536 B), {stats['total_insns']} insns, "
        f"{stats['neon_insns']} NEON insns ({stats['neon_arith_insns']} vector arith + {stats['neon_q_ldst_insns']} Q-ld/st), "
        f"nm -u empty, otool -L empty, codesign valid, 0 x18, 0 udf/<unknown>, 0 sp/xzr issues"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
