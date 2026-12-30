#!/usr/bin/env python3
"""Zero-dependency Python ctypes binding to the Rust 520-byte constrained-decoding VocabMask.

Loads `target/release/libprefix_compiler.{dylib,so}` and exposes `PrefixMaskDecoder`,
which computes the exact legal next-token BitSet over the 4,120-token Prefix IR vocabulary
at ~250 ns/token for Path 2 native-IR constrained decoding in MLX or PyTorch.

Self-test:
  cargo build --release
  python3 training/prefix_mask.py
"""

from __future__ import annotations

import ctypes
import platform
from pathlib import Path


def _find_shared_lib() -> Path:
    root = Path(__file__).resolve().parent.parent
    ext = {"Darwin": "dylib", "Linux": "so", "Windows": "dll"}.get(platform.system(), "so")
    prefix = "" if platform.system() == "Windows" else "lib"
    name = f"{prefix}prefix_compiler.{ext}"
    for profile in ("release", "debug"):
        candidate = root / "target" / profile / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Shared library `{name}` not found in target/{{release,debug}}/. Run `cargo build --release`."
    )


class PrefixMaskDecoder:
    """Streaming grammar-constrained decoder over the 4,120-token v0.1 Prefix IR vocabulary."""

    def __init__(
        self,
        num_user_fns: int = 16,
        num_strs: int = 32,
        num_keys: int = 32,
        num_user_types: int = 8,
        lib_path: Path | str | None = None,
    ) -> None:
        self._lib = ctypes.CDLL(str(lib_path or _find_shared_lib()))
        self._lib.plang_vocab_size.restype = ctypes.c_uint32
        self._lib.plang_mask_words.restype = ctypes.c_uint32
        self._lib.plang_decoder_new.argtypes = [
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.c_uint16,
        ]
        self._lib.plang_decoder_new.restype = ctypes.c_void_p
        self._lib.plang_decoder_free.argtypes = [ctypes.c_void_p]
        self._lib.plang_decoder_allowed_mask.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        self._lib.plang_decoder_allowed_mask.restype = ctypes.c_uint32
        self._lib.plang_decoder_feed.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
        self._lib.plang_decoder_feed.restype = ctypes.c_int32
        self._lib.plang_decoder_is_complete.argtypes = [ctypes.c_void_p]
        self._lib.plang_decoder_is_complete.restype = ctypes.c_int32
        self._lib.plang_decoder_register_fn_arity.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint16,
            ctypes.c_uint8,
            ctypes.c_uint8,
        ]
        self._lib.plang_decoder_register_fn_arity.restype = ctypes.c_int32

        self.vocab_size: int = int(self._lib.plang_vocab_size())
        self.mask_words: int = int(self._lib.plang_mask_words())
        self._buf = (ctypes.c_uint64 * self.mask_words)()
        self._ptr = self._lib.plang_decoder_new(
            num_user_fns, num_strs, num_keys, num_user_types
        )

    def _require_open(self) -> int:
        if not self._ptr:
            raise RuntimeError("PrefixMaskDecoder has been closed")
        return self._ptr

    def register_fn_arity(
        self, fn_id: int, min_arity: int, max_arity: int | None = None
    ) -> None:
        """Pre-register a legal `[min_arity, max_arity]` range for user/sidecar function `#128+`."""
        ptr = self._require_open()
        hi = min_arity if max_arity is None else max_arity
        rc = int(self._lib.plang_decoder_register_fn_arity(ptr, fn_id, min_arity, hi))
        if rc != 0:
            raise RuntimeError("plang_decoder_register_fn_arity failed")

    def allowed_mask_words(self) -> tuple[list[int], int]:
        """Returns (65 u64 BitSet words [520 bytes], allowed_token_count)."""
        ptr = self._require_open()
        count = int(self._lib.plang_decoder_allowed_mask(ptr, self._buf))
        return list(self._buf), count

    def allowed_ids(self) -> list[int]:
        """Returns sorted list of legal VocabIds (0..4120) at the current token position."""
        words, _ = self.allowed_mask_words()
        ids: list[int] = []
        for wi, w in enumerate(words):
            base = wi * 64
            while w:
                lsb = w & -w
                bit = lsb.bit_length() - 1
                ids.append(base + bit)
                w ^= lsb
        return ids

    def allowed_bool_mask(self) -> list[bool]:
        """Returns a length-4120 boolean mask ready for `mx.where(mask, logits, -1e9)` in MLX."""
        mask = [False] * self.vocab_size
        for vid in self.allowed_ids():
            if vid < self.vocab_size:
                mask[vid] = True
        return mask

    def feed(self, vocab_id: int) -> None:
        ptr = self._require_open()
        rc = int(self._lib.plang_decoder_feed(ptr, vocab_id))
        if rc != 0:
            raise ValueError(f"VocabId {vocab_id} rejected by PrefixDecoder grammar mask")

    @property
    def is_complete(self) -> bool:
        ptr = self._require_open()
        return bool(self._lib.plang_decoder_is_complete(ptr))

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.plang_decoder_free(self._ptr)
            self._ptr = None

    def __enter__(self) -> PrefixMaskDecoder:
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


if __name__ == "__main__":
    # Self-test 1: step through `<DEF> #128 <ARITY:2> <ADD> %0 %1` via C-ABI FFI
    dec = PrefixMaskDecoder(num_user_fns=3, num_strs=2, num_keys=4, num_user_types=1)
    assert dec.vocab_size == 4120
    assert dec.mask_words == 65  # 65 * 8 = 520 bytes

    # Token 0: only the 4 top-level decl opcodes (0..=3) are allowed
    ids0 = dec.allowed_ids()
    assert ids0 == [0, 1, 2, 3], f"unexpected top-level mask: {ids0}"
    dec.feed(3)  # <DEF>

    # Token 1: only user fn IDs #128, #129, #130 (VocabIds 1288..1291)
    ids1 = dec.allowed_ids()
    assert ids1 == [1288, 1289, 1290], f"unexpected fn mask: {ids1}"
    dec.feed(1288)  # #128

    # Token 2: arities 0..=31 (VocabIds 128..160)
    dec.feed(128 + 2)  # <ARITY:2>

    # Token 3: inside body, %0 (64) and %1 (65) are legal, %2 (66) is forbidden
    mask3 = dec.allowed_bool_mask()
    assert mask3[64] and mask3[65] and not mask3[66]

    dec.feed(0x1D)  # <ADD>
    dec.feed(64)    # %0
    dec.feed(65)    # %1
    assert dec.is_complete

    # Self-test 2: Arity-aware semantic masking for declared user fn #128 (arity 2)
    # and stdlib intrinsics (`keep` #16 -> arity 2, `any` #20 -> arity 1..=2, `rand` #115 -> arity 0)
    dec.register_fn_arity(130, 3, 3)
    dec.feed(3)        # <DEF>
    dec.feed(1289)     # #129
    dec.feed(128 + 0)  # <ARITY:0>
    dec.feed(0x0B)     # <CALL>
    dec.feed(1288)     # #128 (previously declared with arity 2)
    assert dec.allowed_ids() == [128 + 2], f"expected only <ARITY:2> for #128, got {dec.allowed_ids()}"
    try:
        dec.feed(128 + 1)
        raise AssertionError("illegal arity 1 for #128 should have been rejected")
    except ValueError:
        pass
    dec.feed(128 + 2)  # <ARITY:2>
    # Arg 0: `<CALL> #115` (`rand`, arity 0 only)
    dec.feed(0x0B)          # <CALL>
    dec.feed(1160 + 115)    # #115 (rand)
    assert dec.allowed_ids() == [128 + 0], f"expected only <ARITY:0> for rand, got {dec.allowed_ids()}"
    dec.feed(128 + 0)       # <ARITY:0>
    # Arg 1: `<CALL> #20` (`any`, arity 1..=2)
    dec.feed(0x0B)          # <CALL>
    dec.feed(1160 + 20)     # #20 (any)
    assert dec.allowed_ids() == [128 + 1, 128 + 2], f"expected arity 1..=2 for any, got {dec.allowed_ids()}"
    dec.feed(128 + 1)       # <ARITY:1>
    dec.feed(160 + 1)       # 1
    assert dec.is_complete

    # Verify pre-registered forward/external user fn #130 (arity 3)
    dec.feed(3)        # <DEF>
    dec.feed(1290)     # #130
    dec.feed(128 + 3)  # <ARITY:3>
    dec.feed(0x0B)     # <CALL>
    dec.feed(1290)     # recursive call to #130
    assert dec.allowed_ids() == [128 + 3]
    dec.feed(128 + 3)
    dec.feed(64)
    dec.feed(65)
    dec.feed(66)
    assert dec.is_complete
    dec.close()

    # Self-test 3: <EXT> (VocabId 4111) table-overflow constrained decoding + overflow arity tracking
    # 1030 user fns -> direct #128..#1151, overflow #1152..#1157
    ext_dec = PrefixMaskDecoder(num_user_fns=1030, num_strs=1025, num_keys=513, num_user_types=241)
    ext_dec.feed(3)  # <DEF>
    fn_mask = ext_dec.allowed_bool_mask()
    assert fn_mask[4111], "META_EXT (4111) must be allowed when num_user_fns > 1024"
    assert not fn_mask[2312], "direct user-fn mask must not bleed into BASE_STR (2312)"
    ext_dec.feed(4111)  # <EXT>
    assert ext_dec.allowed_ids() == [160], "only class 0 (Fn) allowed after <DEF> <EXT>"
    ext_dec.feed(160)   # class 0 (Fn)
    assert ext_dec.allowed_ids() == [161], "only hi=1 allowed for #1152..#1157"
    ext_dec.feed(161)   # hi=1
    assert ext_dec.allowed_ids() == list(range(160 + 152, 160 + 158))
    ext_dec.feed(160 + 157)  # lo=157 -> #1157
    ext_dec.feed(128 + 0)    # <ARITY:0>
    # Return overflow string S:1024 via <EXT> 1 1 24
    ext_dec.feed(4111)       # <EXT>
    assert ext_dec.allowed_ids() == [160, 161, 163], "Expr <EXT> allows Fn(0), Str(1), Type(3)"
    ext_dec.feed(161)        # class 1 (Str)
    ext_dec.feed(161)        # hi=1
    assert ext_dec.allowed_ids() == [160 + 24]
    ext_dec.feed(160 + 24)   # lo=24 -> S:1024
    assert ext_dec.is_complete
    # Now call overflow fn #1157 from #128 and verify its arity 0 is strictly enforced!
    ext_dec.feed(3)          # <DEF>
    ext_dec.feed(1288)       # #128
    ext_dec.feed(128 + 0)    # <ARITY:0>
    ext_dec.feed(0x0B)       # <CALL>
    ext_dec.feed(4111)       # <EXT>
    ext_dec.feed(160)        # class 0 (Fn)
    ext_dec.feed(161)        # hi=1
    ext_dec.feed(160 + 157)  # lo=157 -> #1157
    assert ext_dec.allowed_ids() == [128 + 0], f"overflow fn #1157 must mask to <ARITY:0>, got {ext_dec.allowed_ids()}"
    ext_dec.feed(128 + 0)    # <ARITY:0>
    assert ext_dec.is_complete
    ext_dec.close()
    print("prefix_mask.py FFI self-test PASSED (4120 vocab, 520-byte BitSet mask + arity masking + <EXT> verified)")
