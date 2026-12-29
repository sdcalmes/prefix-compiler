//! Zero-dependency pure-Rust compression (DEFLATE/zlib/gzip), checksums (CRC-32/Adler-32),
//! RFC 7578 `multipart/form-data` parser, and query-string parser shared by both Tier 2 VM
//! and Tier 3 AOT runtime.

// =============================================================================
// Checksums: IEEE 802.3 CRC-32 & RFC 1950 Adler-32
// =============================================================================

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320u32 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CRC32_TABLE: [u32; 256] = build_crc32_table();

/// IEEE 802.3 CRC-32 checksum (PNG / gzip / ZIP compatible).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

/// RFC 1950 Adler-32 checksum (zlib compatible).
pub fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

// =============================================================================
// RFC 1951 DEFLATE Bit Reader / Writer & Huffman Tables
// =============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, n: u32) -> Result<(), String> {
        while self.bit_cnt < n {
            if self.byte_pos >= self.data.len() {
                return Err("unexpected EOF in DEFLATE stream".to_string());
            }
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let mask = (1u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, String> {
        self.ensure_bits(1)?;
        let bit = (self.bit_buf & 1) as u32;
        self.bit_buf >>= 1;
        self.bit_cnt -= 1;
        Ok(bit)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt & 7;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn read_u16_le_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_bytes_aligned(&mut self, n: usize, out: &mut Vec<u8>) -> Result<(), String> {
        self.align_byte();
        // Drain any buffered whole bytes first
        let mut remaining = n;
        while remaining > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            remaining -= 1;
        }
        if remaining > 0 {
            if self.byte_pos + remaining > self.data.len() {
                return Err("unexpected EOF in DEFLATE stored block".to_string());
            }
            out.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + remaining]);
            self.byte_pos += remaining;
        }
        Ok(())
    }

    /// Exact byte offset immediately following the last consumed byte of the DEFLATE stream.
    fn bytes_consumed(&self) -> usize {
        self.byte_pos - (self.bit_cnt / 8) as usize
    }
}

struct BitWriter {
    out: Vec<u8>,
    bit_buf: u64,
    bit_cnt: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.bit_buf |= (val as u64) << self.bit_cnt;
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
    }

    /// Write an MSB-first Huffman code of `len` bits into the LSB-first DEFLATE bitstream.
    #[inline]
    fn write_huff_code(&mut self, code: u16, len: u32) {
        let rev = (code.reverse_bits() >> (16 - len)) as u32;
        self.write_bits(rev, len);
    }

    fn align_byte(&mut self) {
        if self.bit_cnt > 0 {
            self.out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf = 0;
            self.bit_cnt = 0;
        }
    }

    fn write_u16_le(&mut self, v: u16) {
        self.out.push((v & 0xFF) as u8);
        self.out.push((v >> 8) as u8);
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.out
    }
}

const MAX_BITS: usize = 15;

struct HuffTree {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &len in lengths {
            let l = len as usize;
            if l > MAX_BITS {
                return Err(format!("invalid Huffman code length {l}"));
            }
            if l > 0 {
                counts[l] += 1;
            }
        }
        // Check for oversubscribed tree
        let mut left: i32 = 1;
        for &c in &counts[1..=MAX_BITS] {
            left <<= 1;
            left -= c as i32;
            if left < 0 {
                return Err("oversubscribed Huffman tree".to_string());
            }
        }
        let mut offsets = [0u16; MAX_BITS + 1];
        let mut total = 0u16;
        for l in 1..=MAX_BITS {
            offsets[l] = total;
            total += counts[l];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = len as usize;
                let idx = offsets[l] as usize;
                symbols[idx] = sym as u16;
                offsets[l] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for len in 1..=MAX_BITS {
            code |= br.read_bit()? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code in DEFLATE stream".to_string())
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CLEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn build_fixed_trees() -> (HuffTree, HuffTree) {
    let mut lit_lens = [0u8; 288];
    lit_lens[..144].fill(8);
    lit_lens[144..256].fill(9);
    lit_lens[256..280].fill(7);
    lit_lens[280..288].fill(8);
    let dist_lens = [5u8; 32];
    (
        HuffTree::from_lengths(&lit_lens).expect("fixed lit tree"),
        HuffTree::from_lengths(&dist_lens).expect("fixed dist tree"),
    )
}

fn inflate_raw_internal(input: &[u8]) -> Result<(Vec<u8>, usize), String> {
    let mut br = BitReader::new(input);
    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(1 << 20));
    let mut fixed_trees: Option<(HuffTree, HuffTree)> = None;

    loop {
        let bfinal = br.read_bit()?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // Stored block
                let len = br.read_u16_le_aligned()?;
                let nlen = br.read_u16_le_aligned()?;
                if len != !nlen {
                    return Err("DEFLATE stored block LEN/NLEN mismatch".to_string());
                }
                br.read_bytes_aligned(len as usize, &mut out)?;
            }
            1 => {
                let (lit_tree, dist_tree) = fixed_trees.get_or_insert_with(build_fixed_trees);
                inflate_huffman_block(&mut br, lit_tree, dist_tree, &mut out)?;
            }
            2 => {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err("invalid dynamic Huffman header counts".to_string());
                }
                let mut clen_lens = [0u8; 19];
                for i in 0..hclen {
                    clen_lens[CLEN_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let clen_tree = HuffTree::from_lengths(&clen_lens)?;
                let total_codes = hlit + hdist;
                let mut lengths = Vec::with_capacity(total_codes);
                while lengths.len() < total_codes {
                    let sym = clen_tree.decode(&mut br)?;
                    match sym {
                        0..=15 => lengths.push(sym as u8),
                        16 => {
                            let prev = *lengths
                                .last()
                                .ok_or_else(|| "DEFLATE repeat code 16 with no previous length".to_string())?;
                            let repeat = br.read_bits(2)? as usize + 3;
                            if lengths.len() + repeat > total_codes {
                                return Err("DEFLATE code length overflow (sym 16)".to_string());
                            }
                            lengths.resize(lengths.len() + repeat, prev);
                        }
                        17 => {
                            let repeat = br.read_bits(3)? as usize + 3;
                            if lengths.len() + repeat > total_codes {
                                return Err("DEFLATE code length overflow (sym 17)".to_string());
                            }
                            lengths.resize(lengths.len() + repeat, 0);
                        }
                        18 => {
                            let repeat = br.read_bits(7)? as usize + 11;
                            if lengths.len() + repeat > total_codes {
                                return Err("DEFLATE code length overflow (sym 18)".to_string());
                            }
                            lengths.resize(lengths.len() + repeat, 0);
                        }
                        _ => return Err(format!("invalid code-length symbol {sym}")),
                    }
                }
                if lengths[256] == 0 {
                    return Err("DEFLATE dynamic block missing end-of-block symbol 256".to_string());
                }
                let lit_tree = HuffTree::from_lengths(&lengths[..hlit])?;
                let dist_tree = HuffTree::from_lengths(&lengths[hlit..])?;
                inflate_huffman_block(&mut br, &lit_tree, &dist_tree, &mut out)?;
            }
            _ => return Err("invalid DEFLATE block type 3".to_string()),
        }
        if bfinal != 0 {
            break;
        }
    }

    Ok((out, br.bytes_consumed()))
}

fn inflate_huffman_block(
    br: &mut BitReader<'_>,
    lit_tree: &HuffTree,
    dist_tree: &HuffTree,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    loop {
        let sym = lit_tree.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else if sym <= 285 {
            let lidx = (sym - 257) as usize;
            let extra = LEN_EXTRA[lidx] as u32;
            let length = LEN_BASE[lidx] as usize + br.read_bits(extra)? as usize;
            let dsym = dist_tree.decode(br)? as usize;
            if dsym >= 30 {
                return Err(format!("invalid DEFLATE distance symbol {dsym}"));
            }
            let dextra = DIST_EXTRA[dsym] as u32;
            let dist = DIST_BASE[dsym] as usize + br.read_bits(dextra)? as usize;
            if dist == 0 || dist > out.len() {
                return Err(format!(
                    "DEFLATE back-reference distance {dist} exceeds output length {}",
                    out.len()
                ));
            }
            out.reserve(length);
            if dist == 1 {
                let b = out[out.len() - 1];
                out.resize(out.len() + length, b);
            } else if dist >= length {
                let start = out.len() - dist;
                out.extend_from_within(start..start + length);
            } else {
                let base = out.len() - dist;
                for start in base..base + length {
                    let b = out[start];
                    out.push(b);
                }
            }
        } else {
            return Err(format!("invalid DEFLATE literal/length symbol {sym}"));
        }
    }
}

/// Decompress raw RFC 1951 DEFLATE bytes.
pub fn inflate_raw(input: &[u8]) -> Result<Vec<u8>, String> {
    let (out, _) = inflate_raw_internal(input)?;
    Ok(out)
}

// =============================================================================
// RFC 1951 DEFLATE Compressor (Stored + LZ77 Fixed-Huffman with Hash Chains)
// =============================================================================

#[inline]
fn write_fixed_lit(bw: &mut BitWriter, sym: u16) {
    if sym <= 143 {
        bw.write_huff_code(0b0011_0000 + sym, 8);
    } else if sym <= 255 {
        bw.write_huff_code(0b1_1001_0000 + (sym - 144), 9);
    } else if sym <= 279 {
        bw.write_huff_code(sym - 256, 7);
    } else {
        bw.write_huff_code(0b1100_0000 + (sym - 280), 8);
    }
}

#[inline]
fn encode_len_sym(len: usize) -> (u16, u32, u32) {
    if len == 258 {
        return (285, 0, 0);
    }
    for i in 0..28 {
        let base = LEN_BASE[i] as usize;
        let extra = LEN_EXTRA[i] as u32;
        let span = 1usize << extra;
        if len >= base && len < base + span {
            return (257 + i as u16, (len - base) as u32, extra);
        }
    }
    (285, 0, 0)
}

#[inline]
fn encode_dist_sym(dist: usize) -> (u16, u32, u32) {
    for i in 0..30 {
        let base = DIST_BASE[i] as usize;
        let extra = DIST_EXTRA[i] as u32;
        let span = 1usize << extra;
        if dist >= base && dist < base + span {
            return (i as u16, (dist - base) as u32, extra);
        }
    }
    (29, (dist - 24577) as u32, 13)
}

#[inline]
fn hash3(data: &[u8], pos: usize) -> usize {
    let h = ((data[pos] as usize) << 10) ^ ((data[pos + 1] as usize) << 5) ^ (data[pos + 2] as usize);
    h & 0x7FFF
}

fn deflate_stored(input: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new(input.len() + (input.len() / 65535 + 1) * 5 + 8);
    if input.is_empty() {
        bw.write_bits(1, 1); // BFINAL = 1
        bw.write_bits(0, 2); // BTYPE = 0
        bw.align_byte();
        bw.write_u16_le(0);
        bw.write_u16_le(0xFFFF);
        return bw.finish();
    }
    let mut offset = 0usize;
    while offset < input.len() {
        let chunk_len = (input.len() - offset).min(65535);
        let is_final = if offset + chunk_len >= input.len() { 1 } else { 0 };
        bw.write_bits(is_final, 1);
        bw.write_bits(0, 2);
        bw.align_byte();
        let len16 = chunk_len as u16;
        bw.write_u16_le(len16);
        bw.write_u16_le(!len16);
        bw.out.extend_from_slice(&input[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    bw.finish()
}

/// Compress bytes into raw RFC 1951 DEFLATE (`level`: `0` = stored, `1..=9` = LZ77 + fixed Huffman).
pub fn deflate_raw(input: &[u8], level: u8) -> Vec<u8> {
    let lvl = level.min(9);
    if lvl == 0 || input.len() < 4 {
        return deflate_stored(input);
    }

    let max_chain: usize = match lvl {
        1 => 4,
        2 => 8,
        3 => 16,
        4 => 24,
        5 => 32,
        6 => 48,
        7 => 64,
        8 => 96,
        _ => 160,
    };
    let good_len: usize = if lvl <= 3 { 16 } else if lvl <= 6 { 32 } else { 128 };
    let lazy_ok = lvl >= 4;

    const WINDOW: usize = 32768;
    const WIN_MASK: usize = WINDOW - 1;
    const NIL: u32 = u32::MAX;

    let mut head = vec![NIL; 32768];
    let mut prev = vec![NIL; WINDOW];

    let find_best = |pos: usize, head: &[u32], prev: &[u32]| -> (usize, usize) {
        if pos + 3 > input.len() {
            return (0, 0);
        }
        let max_len = (input.len() - pos).min(258);
        let mut cur = head[hash3(input, pos)];
        let mut best_len = 2usize;
        let mut best_dist = 0usize;
        let mut steps = 0usize;
        let min_pos = pos.saturating_sub(WINDOW);

        while cur != NIL && steps < max_chain {
            let cpos = cur as usize;
            if cpos < min_pos || cpos >= pos {
                break;
            }
            // Quick tail check before scanning full match
            if input[cpos + best_len] == input[pos + best_len]
                && input[cpos] == input[pos]
                && input[cpos + 1] == input[pos + 1]
                && input[cpos + 2] == input[pos + 2]
            {
                let mut mlen = 3usize;
                while mlen < max_len && input[cpos + mlen] == input[pos + mlen] {
                    mlen += 1;
                }
                if mlen > best_len {
                    best_len = mlen;
                    best_dist = pos - cpos;
                    if best_len >= good_len || best_len == max_len {
                        break;
                    }
                }
            }
            cur = prev[cpos & WIN_MASK];
            steps += 1;
        }
        if best_len >= 3 {
            (best_len, best_dist)
        } else {
            (0, 0)
        }
    };

    let insert = |pos: usize, head: &mut [u32], prev: &mut [u32]| {
        if pos + 3 <= input.len() {
            let h = hash3(input, pos);
            prev[pos & WIN_MASK] = head[h];
            head[h] = pos as u32;
        }
    };

    let mut bw = BitWriter::new(input.len() / 2 + 16);
    bw.write_bits(1, 1); // BFINAL = 1
    bw.write_bits(1, 2); // BTYPE = 1 (Fixed Huffman)

    let mut pos = 0usize;
    while pos < input.len() {
        let (mut best_len, mut best_dist) = find_best(pos, &head, &prev);
        insert(pos, &mut head, &mut prev);

        if best_len >= 3 {
            // Optional 1-step lazy matching for better compression ratio
            if lazy_ok && best_len < good_len && pos + 1 < input.len() {
                let (next_len, next_dist) = find_best(pos + 1, &head, &prev);
                if next_len > best_len + 1 {
                    write_fixed_lit(&mut bw, input[pos] as u16);
                    pos += 1;
                    insert(pos, &mut head, &mut prev);
                    best_len = next_len;
                    best_dist = next_dist;
                }
            }
            let (lsym, lextra_val, lextra_bits) = encode_len_sym(best_len);
            write_fixed_lit(&mut bw, lsym);
            bw.write_bits(lextra_val, lextra_bits);

            let (dsym, dextra_val, dextra_bits) = encode_dist_sym(best_dist);
            bw.write_huff_code(dsym, 5);
            bw.write_bits(dextra_val, dextra_bits);

            for p in (pos + 1)..(pos + best_len) {
                insert(p, &mut head, &mut prev);
            }
            pos += best_len;
        } else {
            write_fixed_lit(&mut bw, input[pos] as u16);
            pos += 1;
        }
    }

    write_fixed_lit(&mut bw, 256); // End-of-block
    let compressed = bw.finish();

    // If incompressible data expanded beyond stored-block overhead, emit stored blocks instead
    let stored_size = input.len() + (input.len() / 65535 + 1) * 5;
    if compressed.len() > stored_size {
        deflate_stored(input)
    } else {
        compressed
    }
}

// =============================================================================
// RFC 1950 Zlib & RFC 1952 Gzip Wrappers
// =============================================================================

/// Compress bytes into an RFC 1950 zlib stream (`level` 0..=9, default 6).
pub fn zlib_compress(input: &[u8], level: u8) -> Vec<u8> {
    let lvl = level.min(9);
    let cmf: u8 = 0x78; // CM = 8 (DEFLATE), CINFO = 7 (32K window)
    let flevel: u8 = match lvl {
        0 => 0,
        1..=5 => 1,
        6 => 2,
        _ => 3,
    };
    let flg_base = flevel << 6;
    let rem = (((cmf as u16) << 8) | (flg_base as u16)) % 31;
    let fcheck = if rem == 0 { 0 } else { (31 - rem) as u8 };
    let flg = flg_base | fcheck;

    let raw = deflate_raw(input, lvl);
    let checksum = adler32(input);
    let mut out = Vec::with_capacity(2 + raw.len() + 4);
    out.push(cmf);
    out.push(flg);
    out.extend_from_slice(&raw);
    out.extend_from_slice(&checksum.to_be_bytes());
    out
}

/// Decompress an RFC 1950 zlib stream and verify its Adler-32 checksum.
pub fn zlib_decompress(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.len() < 6 {
        return Err("zlib stream too short".to_string());
    }
    let cmf = input[0];
    let flg = input[1];
    if !(((cmf as u16) << 8) | (flg as u16)).is_multiple_of(31) {
        return Err("invalid zlib header checksum".to_string());
    }
    if (cmf & 0x0F) != 8 {
        return Err(format!("unsupported zlib compression method {}", cmf & 0x0F));
    }
    if (cmf >> 4) > 7 {
        return Err("invalid zlib window size".to_string());
    }
    if (flg & 0x20) != 0 {
        return Err("zlib preset dictionary (FDICT) is not supported".to_string());
    }
    let (out, consumed) = inflate_raw_internal(&input[2..])?;
    let trailer_pos = 2 + consumed;
    if trailer_pos + 4 > input.len() {
        return Err("truncated zlib Adler-32 trailer".to_string());
    }
    let expected = u32::from_be_bytes([
        input[trailer_pos],
        input[trailer_pos + 1],
        input[trailer_pos + 2],
        input[trailer_pos + 3],
    ]);
    let actual = adler32(&out);
    if actual != expected {
        return Err(format!(
            "zlib Adler-32 checksum mismatch (expected {expected:#010x}, got {actual:#010x})"
        ));
    }
    Ok(out)
}

/// Compress bytes into an RFC 1952 gzip stream (`level` 0..=9, default 6).
pub fn gzip_compress(input: &[u8], level: u8) -> Vec<u8> {
    let lvl = level.min(9);
    let xfl: u8 = if lvl >= 9 {
        2
    } else if lvl <= 1 {
        4
    } else {
        0
    };
    let raw = deflate_raw(input, lvl);
    let crc = crc32(input);
    let isize = input.len() as u32;
    let mut out = Vec::with_capacity(10 + raw.len() + 8);
    out.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, xfl, 0xFF]);
    out.extend_from_slice(&raw);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&isize.to_le_bytes());
    out
}

/// Decompress an RFC 1952 gzip stream (including multi-member streams) and verify CRC-32 & ISIZE.
pub fn gzip_decompress(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.len() < 18 {
        return Err("gzip stream too short".to_string());
    }
    let mut all_out = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        if pos + 18 > input.len() {
            return Err("truncated gzip member header".to_string());
        }
        if input[pos] != 0x1F || input[pos + 1] != 0x8B {
            return Err("invalid gzip magic bytes".to_string());
        }
        if input[pos + 2] != 0x08 {
            return Err(format!("unsupported gzip compression method {}", input[pos + 2]));
        }
        let flg = input[pos + 3];
        if (flg & 0xE0) != 0 {
            return Err("invalid reserved gzip header flags".to_string());
        }
        pos += 10;
        // FEXTRA
        if (flg & 0x04) != 0 {
            if pos + 2 > input.len() {
                return Err("truncated gzip FEXTRA length".to_string());
            }
            let xlen = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
            pos += 2;
            if pos + xlen > input.len() {
                return Err("truncated gzip FEXTRA payload".to_string());
            }
            pos += xlen;
        }
        // FNAME (null-terminated)
        if (flg & 0x08) != 0 {
            let Some(nul) = input[pos..].iter().position(|&b| b == 0) else {
                return Err("unterminated gzip FNAME field".to_string());
            };
            pos += nul + 1;
        }
        // FCOMMENT (null-terminated)
        if (flg & 0x10) != 0 {
            let Some(nul) = input[pos..].iter().position(|&b| b == 0) else {
                return Err("unterminated gzip FCOMMENT field".to_string());
            };
            pos += nul + 1;
        }
        // FHCRC
        if (flg & 0x02) != 0 {
            if pos + 2 > input.len() {
                return Err("truncated gzip FHCRC field".to_string());
            }
            pos += 2;
        }
        let (member_out, consumed) = inflate_raw_internal(&input[pos..])?;
        pos += consumed;
        if pos + 8 > input.len() {
            return Err("truncated gzip trailer".to_string());
        }
        let expected_crc = u32::from_le_bytes([
            input[pos],
            input[pos + 1],
            input[pos + 2],
            input[pos + 3],
        ]);
        let expected_isize = u32::from_le_bytes([
            input[pos + 4],
            input[pos + 5],
            input[pos + 6],
            input[pos + 7],
        ]);
        pos += 8;
        let actual_crc = crc32(&member_out);
        if actual_crc != expected_crc {
            return Err(format!(
                "gzip CRC-32 mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
            ));
        }
        if (member_out.len() as u32) != expected_isize {
            return Err(format!(
                "gzip ISIZE mismatch (expected {expected_isize}, got {})",
                member_out.len() as u32
            ));
        }
        all_out.extend_from_slice(&member_out);
    }
    Ok(all_out)
}

// =============================================================================
// Query-String Parser (`application/x-www-form-urlencoded`)
// =============================================================================

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decode a single `application/x-www-form-urlencoded` component (`+` -> space, `%XX` -> byte).
pub fn decode_query_component(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Parse an HTTP query string (`?a=1&b=hello+world&flag`) into `(key, value)` pairs.
/// Handles leading `?`, `+` spaces, `%XX` percent-encoding, empty values, missing `=`,
/// and values containing `=`.
pub fn parse_query_pairs(qs: &str) -> Vec<(String, String)> {
    let s = qs.strip_prefix('?').unwrap_or(qs);
    if s.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for seg in s.split('&') {
        if seg.is_empty() {
            continue;
        }
        let (raw_k, raw_v) = match seg.split_once('=') {
            Some((k, v)) => (k, v),
            None => (seg, ""),
        };
        out.push((decode_query_component(raw_k), decode_query_component(raw_v)));
    }
    out
}

// =============================================================================
// RFC 7578 `multipart/form-data` Parser
// =============================================================================

#[derive(Debug, Clone)]
pub struct MultipartPart {
    pub name: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub headers: Vec<(String, String)>,
    pub bytes: Vec<u8>,
}

fn find_subslice(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() {
        return Some(from.min(haystack.len()));
    }
    if from >= haystack.len() || needle.len() > haystack.len() - from {
        return None;
    }
    let first = needle[0];
    let limit = haystack.len() - needle.len();
    let mut i = from;
    while i <= limit {
        if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn extract_boundary(content_type: &str) -> Option<String> {
    for param in content_type.split(';').skip(1) {
        let p = param.trim();
        let Some((k, v)) = p.split_once('=') else {
            continue;
        };
        if k.trim().eq_ignore_ascii_case("boundary") {
            let v = v.trim();
            let unquoted = if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
                &v[1..v.len() - 1]
            } else {
                v
            };
            if !unquoted.is_empty() {
                return Some(unquoted.to_string());
            }
        }
    }
    None
}

fn parse_disposition_params(header_val: &str) -> (String, Option<String>) {
    let mut name = String::new();
    let mut filename: Option<String> = None;
    let mut filename_star: Option<String> = None;

    let bytes = header_val.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // Skip until ';'
        while i < bytes.len() && bytes[i] != b';' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        i += 1; // skip ';'
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let k_start = i;
        while i < bytes.len() && bytes[i] != b'=' && bytes[i] != b';' {
            i += 1;
        }
        let key = header_val[k_start..i].trim().to_ascii_lowercase();
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1; // skip '='
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let val = if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let mut s = String::new();
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    s.push(bytes[i + 1] as char);
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    // Preserve UTF-8 multi-byte chars cleanly
                    let ch = header_val[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            s
        } else {
            let v_start = i;
            while i < bytes.len() && bytes[i] != b';' {
                i += 1;
            }
            header_val[v_start..i].trim().to_string()
        };

        if key == "name" {
            name = val;
        } else if key == "filename" {
            filename = Some(val);
        } else if key == "filename*" {
            // RFC 5987: charset'lang'percent-encoded
            if let Some(idx) = val.rfind("''") {
                filename_star = Some(decode_query_component(&val[idx + 2..].replace('+', "%2B")));
            }
        }
    }

    (name, filename.or(filename_star))
}

/// Parse an RFC 7578 `multipart/form-data` body using the boundary in `content_type`.
pub fn parse_multipart(content_type: &str, body: &[u8]) -> Result<Vec<MultipartPart>, String> {
    let boundary = extract_boundary(content_type)
        .ok_or_else(|| "missing boundary parameter in multipart Content-Type".to_string())?;
    let dash_boundary = format!("--{boundary}").into_bytes();
    let crlf_delim = format!("\r\n--{boundary}").into_bytes();
    let lf_delim = format!("\n--{boundary}").into_bytes();

    // Locate first `--<boundary>`
    let Some(mut pos) = find_subslice(body, &dash_boundary, 0) else {
        return Err("multipart boundary not found in body".to_string());
    };
    pos += dash_boundary.len();

    let mut parts = Vec::new();
    loop {
        // Closing `--`
        if pos + 2 <= body.len() && &body[pos..pos + 2] == b"--" {
            break;
        }
        // Skip transport padding + line break after boundary
        while pos < body.len() && (body[pos] == b' ' || body[pos] == b'\t') {
            pos += 1;
        }
        if pos + 2 <= body.len() && &body[pos..pos + 2] == b"\r\n" {
            pos += 2;
        } else if pos < body.len() && body[pos] == b'\n' {
            pos += 1;
        } else if pos >= body.len() {
            break;
        } else {
            return Err("malformed line ending after multipart boundary".to_string());
        }

        // Find end of part headers (`\r\n\r\n` or `\n\n`)
        let (hdr_end, data_start) = if let Some(p) = find_subslice(body, b"\r\n\r\n", pos) {
            (p, p + 4)
        } else if let Some(p) = find_subslice(body, b"\n\n", pos) {
            (p, p + 2)
        } else {
            return Err("unterminated multipart part headers".to_string());
        };

        // Find next delimiter (`\r\n--<boundary>` or `\n--<boundary>`)
        let next_crlf = find_subslice(body, &crlf_delim, data_start);
        let next_lf = find_subslice(body, &lf_delim, data_start);
        let (data_end, next_pos) = match (next_crlf, next_lf) {
            (Some(c), Some(l)) => {
                if c <= l {
                    (c, c + crlf_delim.len())
                } else {
                    (l, l + lf_delim.len())
                }
            }
            (Some(c), None) => (c, c + crlf_delim.len()),
            (None, Some(l)) => (l, l + lf_delim.len()),
            (None, None) => return Err("unterminated multipart part body (missing closing boundary)".to_string()),
        };

        let hdr_str = String::from_utf8_lossy(&body[pos..hdr_end]);
        let mut headers = Vec::new();
        let mut name = String::new();
        let mut filename = None;
        let mut part_ct = None;

        for line in hdr_str.lines() {
            let line = line.trim_end_matches('\r');
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vv = v.trim().to_string();
                if kl == "content-disposition" {
                    let (n, f) = parse_disposition_params(&vv);
                    name = n;
                    filename = f;
                } else if kl == "content-type" {
                    part_ct = Some(vv.clone());
                }
                headers.push((kl, vv));
            }
        }

        parts.push(MultipartPart {
            name,
            filename,
            content_type: part_ct,
            headers,
            bytes: body[data_start..data_end].to_vec(),
        });

        pos = next_pos;
    }

    Ok(parts)
}
