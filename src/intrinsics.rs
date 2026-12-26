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
    // #48–#63: http
    (48, "http.app"),
    (49, "http.get"),
    (50, "http.post"),
    (51, "http.put"),
    (52, "http.del"),
    (53, "http.listen"),
    (54, "http.send"),
    (55, "http.err"),
    (56, "http.fetch"),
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
    // #80–#95: Structured Concurrency
    (80, "task.all"),
    (81, "task.race"),
    // #96–#127: Extended Stdlib (Records, Collections, CLI/OS, Bytes)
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
];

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
    "http", "json", "fs", "env", "time", "task", "str", "io", "proc", "bytes",
];

pub fn is_intrinsic_namespace(name: &str) -> bool {
    INTRINSIC_NAMESPACES.contains(&name)
}
