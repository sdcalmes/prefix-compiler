//! Fixed standard library intrinsics (#0..=#127) and built-in type IDs (T:0..=T:15).

pub const FIRST_USER_FN_ID: u16 = 128;
pub const FIRST_USER_TYPE_ID: u16 = 16;

/// All pre-assigned v0.1 standard library intrinsics (#0..=#127).
pub const STD_INTRINSICS: &[(u16, &str)] = &[
    // #0–#15: Conversions & Math
    (0, "int"),
    (1, "float"),
    (2, "str"),
    (3, "bool"),
    (4, "type"),
    (5, "abs"),
    (6, "min"),
    (7, "max"),
    (8, "round"),
    (9, "floor"),
    (10, "ceil"),
    (11, "sqrt"),
    (12, "clamp"),
    (13, "sin"),
    (14, "cos"),
    (15, "atan2"),
    // #16–#31: Collections & Pipes
    (16, "keep"),
    (17, "map"),
    (18, "find"),
    (19, "fold"),
    (20, "any"),
    (21, "all"),
    (22, "sort"),
    (23, "group"),
    (24, "sum"),
    (25, "uniq"),
    (26, "take"),
    (27, "drop"),
    (28, "concat"),
    (29, "rev"),
    (30, "keys"),
    (31, "vals"),
    // #32–#47: Strings
    (32, "split"),
    (33, "join"),
    (34, "trim"),
    (35, "lower"),
    (36, "upper"),
    (37, "replace"),
    (38, "starts"),
    (39, "ends"),
    (40, "index"),
    (41, "repeat"),
    (42, "chr"),
    (43, "ord"),
    (44, "str.lines"),
    // #45–#47: Raw TCP I/O (pairs with #61–#63)
    (45, "net.read"),
    (46, "net.write"),
    (47, "net.close"),
    // #48–#63: http, url & raw TCP sockets
    (48, "http.app"),
    (49, "http.get"),
    (50, "http.post"),
    (51, "http.put"),
    (52, "http.del"),
    (53, "http.listen"),
    (54, "http.send"),
    (55, "http.err"),
    (56, "http.fetch"),
    (57, "http.patch"),
    (58, "http.use"),
    (59, "url.encode"),
    (60, "url.decode"),
    (61, "net.tcp_connect"),
    (62, "net.tcp_listen"),
    (63, "net.tcp_accept"),
    // #64–#79: json / fs / env / time
    (64, "json.parse"),
    (65, "json.dump"),
    (66, "fs.read"),
    (67, "fs.write"),
    (68, "fs.exists"),
    (69, "fs.list"),
    (70, "env.get"),
    (71, "env.args"),
    (72, "time.now"),
    (73, "time.sleep"),
    (74, "time.fmt"),
    (75, "fs.read_bytes"),
    (76, "fs.write_bytes"),
    (77, "fs.remove"),
    (78, "fs.mkdir"),
    (79, "fs.stat"),
    // #80–#95: Structured Concurrency, Channels, Atoms & Regex
    (80, "task.all"),
    (81, "task.race"),
    (82, "task.timeout"),
    (83, "chan.new"),
    (84, "chan.send"),
    (85, "chan.recv"),
    (86, "chan.close"),
    (87, "atom.new"),
    (88, "atom.get"),
    (89, "atom.set"),
    (90, "atom.swap"),
    (91, "re.compile"),
    (92, "re.match"),
    (93, "re.find"),
    (94, "re.find_all"),
    (95, "re.replace"),
    // #96–#127: Extended Stdlib (Records, Collections, CLI/OS, Bytes, Math/Crypto, Sets)
    (96, "copy"),
    (97, "merge"),
    (98, "zip"),
    (99, "enum"),
    (100, "pop"),
    (101, "del"),
    (102, "io.stdin"),
    (103, "io.read_line"),
    (104, "proc.run"),
    (105, "proc.exit"),
    (106, "bytes.new"),
    (107, "bytes.from_str"),
    (108, "bytes.to_str"),
    (109, "bytes.b64_enc"),
    (110, "bytes.b64_dec"),
    (111, "bytes.hex_enc"),
    (112, "bytes.hex_dec"),
    (113, "log"),
    (114, "exp"),
    (115, "rand"),
    (116, "crypto.sha256"),
    (117, "crypto.hmac_sha256"),
    (118, "crypto.random_bytes"),
    (119, "crypto.eq"),
    (120, "set"),
    (121, "set.add"),
    (122, "set.del"),
    (123, "set.union"),
    (124, "set.inter"),
    (125, "set.diff"),
];

/// Named extended standard library intrinsics resolved via the sidecar `fn` table (`#128+`)
/// so optional capabilities (embedded SQLite `db.*`) keep `VOCAB_SIZE = 4,120` unchanged
/// without exhausting fixed `#0..=#127` slots.
pub const EXT_STD_INTRINSICS: &[&str] = &[
    "db.open",
    "db.exec",
    "db.query",
    "db.close",
    "assert",
    "assert_eq",
    "assert_neq",
    "bytes.extend",
    "bytes.index_from",
    "bytes.fill",
    "bytes.copy_into",
    "bytes.u16_be",
    "bytes.u32_be",
    "bytes.u16_le",
    "bytes.u32_le",
    "bytes.push_u16_be",
    "bytes.push_u32_be",
    "bytes.push_u16_le",
    "bytes.push_u32_le",
    "list.fill",
    "ushr",
    "zlib.compress",
    "zlib.decompress",
    "zlib.deflate",
    "zlib.inflate",
    "zlib.gzip",
    "zlib.gunzip",
    "crypto.crc32",
    "crypto.adler32",
    "http.parse_multipart",
    "url.parse_query",
    "http.start",
    "http.close",
];

pub fn is_ext_intrinsic(name: &str) -> bool {
    EXT_STD_INTRINSICS.contains(&name)
}

pub fn lookup_intrinsic(name: &str) -> Option<u16> {
    STD_INTRINSICS
        .iter()
        .find(|(_, n)| *n == name)
        .map(|(id, _)| *id)
}

pub fn intrinsic_name(id: u16) -> Option<&'static str> {
    STD_INTRINSICS
        .iter()
        .find(|(i, _)| *i == id)
        .map(|(_, n)| *n)
}

pub fn is_valid_std_intrinsic(id: u16) -> bool {
    intrinsic_name(id).is_some()
}

/// Return the exact legal `(min_arity, max_arity)` range for fixed standard library
/// intrinsic `#0..=#127`, where variadic intrinsics cap at `MAX_ARITY` (31).
/// Returns `None` for unassigned slots or user function IDs (`>= 128`).
pub fn std_intrinsic_arity(id: u16) -> Option<(u8, u8)> {
    const MAX_A: u8 = crate::vocab::MAX_ARITY;
    let range = match id {
        // #0–#15: Conversions & Math
        0 => (1, 1),      // int
        1 => (1, 1),      // float
        2 => (1, 1),      // str
        3 => (1, 1),      // bool
        4 => (1, 1),      // type
        5 => (1, 1),      // abs
        6 => (1, MAX_A),  // min
        7 => (1, MAX_A),  // max
        8 => (1, 1),      // round
        9 => (1, 1),      // floor
        10 => (1, 1),     // ceil
        11 => (1, 1),     // sqrt
        12 => (3, 3),     // clamp
        13 => (1, 1),     // sin
        14 => (1, 1),     // cos
        15 => (2, 2),     // atan2
        // #16–#31: Collections & Pipes
        16 => (2, 2),     // keep
        17 => (2, 2),     // map
        18 => (2, 2),     // find
        19 => (3, 3),     // fold
        20 => (1, 2),     // any
        21 => (1, 2),     // all
        22 => (1, 2),     // sort
        23 => (2, 2),     // group
        24 => (1, 1),     // sum
        25 => (1, 1),     // uniq
        26 => (2, 2),     // take
        27 => (2, 2),     // drop
        28 => (1, MAX_A), // concat
        29 => (1, 1),     // rev
        30 => (1, 1),     // keys
        31 => (1, 1),     // vals
        // #32–#47: Strings & Raw TCP I/O
        32 => (2, 2),     // split
        33 => (2, 2),     // join
        34 => (1, 1),     // trim
        35 => (1, 1),     // lower
        36 => (1, 1),     // upper
        37 => (3, 3),     // replace
        38 => (2, 2),     // starts
        39 => (2, 2),     // ends
        40 => (2, 2),     // index
        41 => (2, 2),     // repeat
        42 => (1, 1),     // chr
        43 => (1, 1),     // ord
        44 => (1, 1),     // str.lines
        45 => (2, 3),     // net.read
        46 => (2, 2),     // net.write
        47 => (1, 1),     // net.close
        // #48–#63: http, url & raw TCP sockets
        48 => (0, 0),     // http.app
        49 => (2, 4),     // http.get
        50 => (2, 4),     // http.post
        51 => (2, 4),     // http.put
        52 => (2, 4),     // http.del
        53 => (1, 2),     // http.listen
        54 => (2, 3),     // http.send
        55 => (2, 2),     // http.err
        56 => (1, 2),     // http.fetch
        57 => (2, 4),     // http.patch
        58 => (1, 1),     // http.use
        59 => (1, 1),     // url.encode
        60 => (1, 1),     // url.decode
        61 => (2, 3),     // net.tcp_connect
        62 => (2, 2),     // net.tcp_listen
        63 => (1, 2),     // net.tcp_accept
        // #64–#79: json / fs / env / time
        64 => (1, 1),     // json.parse
        65 => (1, 1),     // json.dump
        66 => (1, 1),     // fs.read
        67 => (2, 2),     // fs.write
        68 => (1, 1),     // fs.exists
        69 => (1, 1),     // fs.list
        70 => (1, 1),     // env.get
        71 => (0, 0),     // env.args
        72 => (0, 0),     // time.now
        73 => (1, 1),     // time.sleep
        74 => (1, 1),     // time.fmt
        75 => (1, 1),     // fs.read_bytes
        76 => (2, 2),     // fs.write_bytes
        77 => (1, 1),     // fs.remove
        78 => (1, 1),     // fs.mkdir
        79 => (1, 1),     // fs.stat
        // #80–#95: Concurrency, Channels, Atoms & Regex
        80 => (1, 1),     // task.all
        81 => (1, 1),     // task.race
        82 => (2, 2),     // task.timeout
        83 => (0, 1),     // chan.new
        84 => (2, 2),     // chan.send
        85 => (1, 2),     // chan.recv
        86 => (1, 1),     // chan.close
        87 => (1, 1),     // atom.new
        88 => (1, 1),     // atom.get
        89 => (2, 2),     // atom.set
        90 => (2, 2),     // atom.swap
        91 => (1, 1),     // re.compile
        92 => (2, 2),     // re.match
        93 => (2, 2),     // re.find
        94 => (2, 2),     // re.find_all
        95 => (3, 3),     // re.replace
        // #96–#125: Extended Stdlib
        96 => (1, 1),     // copy
        97 => (2, 2),     // merge
        98 => (2, 2),     // zip
        99 => (1, 1),     // enum
        100 => (1, 1),    // pop
        101 => (2, 2),    // del
        102 => (0, 0),    // io.stdin
        103 => (0, 0),    // io.read_line
        104 => (2, 3),    // proc.run
        105 => (1, 1),    // proc.exit
        106 => (1, 1),    // bytes.new
        107 => (1, 1),    // bytes.from_str
        108 => (1, 1),    // bytes.to_str
        109 => (1, 1),    // bytes.b64_enc
        110 => (1, 1),    // bytes.b64_dec
        111 => (1, 1),    // bytes.hex_enc
        112 => (1, 1),    // bytes.hex_dec
        113 => (1, 2),    // log
        114 => (1, 1),    // exp
        115 => (0, 0),    // rand
        116 => (1, 1),    // crypto.sha256
        117 => (2, 2),    // crypto.hmac_sha256
        118 => (1, 1),    // crypto.random_bytes
        119 => (2, 2),    // crypto.eq
        120 => (0, 1),    // set
        121 => (2, 2),    // set.add
        122 => (2, 2),    // set.del
        123 => (2, 2),    // set.union
        124 => (2, 2),    // set.inter
        125 => (2, 2),    // set.diff
        _ => return None,
    };
    Some(range)
}

/// Built-in type / schema IDs (T:0..=T:15). User schemas start at T:16.
pub const BUILTIN_TYPES: &[(u16, &str)] = &[
    (0, "int"),
    (1, "flt"),
    (2, "str"),
    (3, "bool"),
    (4, "none"),
    (5, "any"),
    (6, "list"),
    (7, "rec"),
    (8, "dict"),
    (9, "fn"),
    (10, "bytes"),
    (11, "set"),
    (12, "chan"),
    (13, "atom"),
    (14, "regex"),
    (15, "db"),
];

pub const TYPE_INT: u16 = 0;
pub const TYPE_FLT: u16 = 1;
pub const TYPE_STR: u16 = 2;
pub const TYPE_BOOL: u16 = 3;
pub const TYPE_NONE: u16 = 4;
pub const TYPE_ANY: u16 = 5;
pub const TYPE_LIST: u16 = 6;
pub const TYPE_REC: u16 = 7;
pub const TYPE_DICT: u16 = 8;
pub const TYPE_FN: u16 = 9;
pub const TYPE_BYTES: u16 = 10;
pub const TYPE_SET: u16 = 11;
pub const TYPE_CHAN: u16 = 12;
pub const TYPE_ATOM: u16 = 13;
pub const TYPE_REGEX: u16 = 14;
pub const TYPE_DB: u16 = 15;

pub fn lookup_builtin_type(name: &str) -> Option<u16> {
    if name == "float" {
        return Some(TYPE_FLT);
    }
    BUILTIN_TYPES
        .iter()
        .find(|(_, n)| *n == name)
        .map(|(id, _)| *id)
}

pub fn builtin_type_name(id: u16) -> Option<&'static str> {
    BUILTIN_TYPES
        .iter()
        .find(|(i, _)| *i == id)
        .map(|(_, n)| *n)
}

/// Namespaces recognized for dotted intrinsic calls (e.g., `http.send`, `json.parse`).
pub const INTRINSIC_NAMESPACES: &[&str] = &[
    "http", "url", "net", "json", "fs", "env", "time", "task", "chan", "atom", "re", "str", "io",
    "proc", "bytes", "crypto", "set", "db", "list", "zlib",
];

pub fn is_intrinsic_namespace(name: &str) -> bool {
    INTRINSIC_NAMESPACES.contains(&name)
}
