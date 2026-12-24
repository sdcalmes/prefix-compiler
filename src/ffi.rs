//! Zero-dependency C-ABI FFI for the 520-byte constrained-decoding `VocabMask`.
//!
//! Used by `training/prefix_mask.py` via Python `ctypes` to mask MLX / PyTorch logits
//! at ~250 ns/token on Apple Silicon or Linux.

use crate::decoder::{PrefixDecoder, TableBounds};
use crate::vocab::{VOCAB_SIZE, VocabId};

#[unsafe(no_mangle)]
pub extern "C" fn plang_vocab_size() -> u32 {
    VOCAB_SIZE as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn plang_mask_words() -> u32 {
    VOCAB_SIZE.div_ceil(64) as u32
}

/// Allocate a new streaming `PrefixDecoder` for module-level decoding.
#[unsafe(no_mangle)]
pub extern "C" fn plang_decoder_new(
    num_user_fns: u16,
    num_strs: u16,
    num_keys: u16,
    num_user_types: u16,
) -> *mut PrefixDecoder {
    let bounds = TableBounds {
        num_user_fns,
        num_strs,
        num_keys,
        num_user_types,
    };
    Box::into_raw(Box::new(PrefixDecoder::new_module(bounds)))
}

/// Free a `PrefixDecoder` previously allocated with `plang_decoder_new`.
///
/// # Safety
/// `ptr` must be null or a pointer returned by `plang_decoder_new` not previously freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plang_decoder_free(ptr: *mut PrefixDecoder) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Write the 65-word (520-byte) `VocabMask` BitSet into `out_words` and return the number of allowed tokens.
///
/// # Safety
/// `ptr` must be a valid `PrefixDecoder` pointer and `out_words` must point to at least 65 writable `u64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plang_decoder_allowed_mask(
    ptr: *const PrefixDecoder,
    out_words: *mut u64,
) -> u32 {
    if ptr.is_null() || out_words.is_null() {
        return 0;
    }
    let dec = unsafe { &*ptr };
    let mask = dec.allowed_mask();
    let words = mask.words();
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr(), out_words, words.len());
    }
    mask.count_allowed() as u32
}

/// Feed one `VocabId` (`0..4120`) into the decoder. Returns `0` on success, `-1` on grammar error.
///
/// # Safety
/// `ptr` must be a valid mutable `PrefixDecoder` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plang_decoder_feed(ptr: *mut PrefixDecoder, vocab_id: u16) -> i32 {
    if ptr.is_null() {
        return -1;
    }
    let Some(tok) = VocabId(vocab_id).to_token() else {
        return -1;
    };
    let dec = unsafe { &mut *ptr };
    if dec.feed(tok).is_ok() { 0 } else { -1 }
}

/// Returns `1` if the prefix AST is structurally complete (valid EOS), `0` otherwise.
///
/// # Safety
/// `ptr` must be a valid `PrefixDecoder` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plang_decoder_is_complete(ptr: *const PrefixDecoder) -> i32 {
    if ptr.is_null() {
        return 0;
    }
    let dec = unsafe { &*ptr };
    i32::from(dec.is_complete())
}
