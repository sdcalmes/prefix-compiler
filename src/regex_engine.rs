//! Pure-Rust, zero-dependency, linear-time Thompson NFA (Pike VM) regular expression engine.
//!
//! Guarantees `O(N * M)` worst-case matching time (immune to catastrophic backtracking / ReDoS)
//! while supporting literals, `.`, character classes (`[...]`, `[^...]`, `\d`, `\w`, `\s`, etc.),
//! quantifiers (`*`, `+`, `?`, `{m,n}`, greedy & lazy), alternation (`|`), capturing & non-capturing
//! groups (`(...)`, `(?:...)`), and anchors (`^`, `$`, `\b`, `\B`).

use std::fmt;

const MAX_NFA_STATES: usize = 16_384;
const MAX_REPEAT_COUNT: usize = 1_000;

#[derive(Debug, Clone)]
enum ClassItem {
    Single(char),
    Range(char, char),
    Digit(bool), // true = \d, false = \D
    Word(bool),  // true = \w, false = \W
    Space(bool), // true = \s, false = \S
}

impl ClassItem {
    #[inline]
    fn matches(&self, ch: char) -> bool {
        match *self {
            ClassItem::Single(c) => ch == c,
            ClassItem::Range(lo, hi) => ch >= lo && ch <= hi,
            ClassItem::Digit(pos) => ch.is_ascii_digit() == pos,
            ClassItem::Word(pos) => (ch.is_ascii_alphanumeric() || ch == '_') == pos,
            ClassItem::Space(pos) => ch.is_whitespace() == pos,
        }
    }
}

#[derive(Debug, Clone)]
enum Inst {
    Char(char),
    Any,
    Class {
        negated: bool,
        items: Vec<ClassItem>,
    },
    AssertStart,
    AssertEnd,
    AssertWordBoundary,
    AssertNonWordBoundary,
    Split(usize, usize),
    Jmp(usize),
    Save(usize),
    Match,
}

#[derive(Debug, Clone)]
enum Ast {
    Empty,
    Char(char),
    Any,
    Class {
        negated: bool,
        items: Vec<ClassItem>,
    },
    AssertStart,
    AssertEnd,
    AssertWordBoundary,
    AssertNonWordBoundary,
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Group {
        index: Option<usize>,
        inner: Box<Ast>,
    },
    Repeat {
        inner: Box<Ast>,
        min: usize,
        max: Option<usize>,
        greedy: bool,
    },
}

/// Match result using 0-based UTF-8 character indices (matching `.plang` string indexing/slicing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexMatch {
    pub text: String,
    pub start: usize,
    pub end: usize,
    pub groups: Vec<Option<String>>,
}

#[derive(Clone)]
pub struct CompiledRegex {
    pub pattern: String,
    prog: Vec<Inst>,
    num_groups: usize,
}

impl fmt::Debug for CompiledRegex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<regex:/{}/>", self.pattern)
    }
}

impl CompiledRegex {
    pub fn compile(pattern: &str) -> Result<Self, String> {
        let chars: Vec<char> = pattern.chars().collect();
        let mut parser = Parser {
            chars: &chars,
            pos: 0,
            num_groups: 0,
        };
        let ast = parser.parse_alt()?;
        if parser.pos < chars.len() {
            return Err(format!(
                "regex syntax error: unexpected `{}` at index {}",
                chars[parser.pos], parser.pos
            ));
        }

        let mut compiler = Compiler { prog: Vec::new() };
        compiler.emit(Inst::Save(0))?;
        compiler.compile_ast(&ast)?;
        compiler.emit(Inst::Save(1))?;
        compiler.emit(Inst::Match)?;

        Ok(Self {
            pattern: pattern.to_string(),
            prog: compiler.prog,
            num_groups: parser.num_groups,
        })
    }

    pub fn is_match(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        self.find_from(&chars, 0).is_some()
    }

    pub fn find(&self, text: &str) -> Option<RegexMatch> {
        let chars: Vec<char> = text.chars().collect();
        self.find_from(&chars, 0)
    }

    pub fn find_all(&self, text: &str) -> Vec<RegexMatch> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos <= chars.len() {
            match self.find_from(&chars, pos) {
                Some(m) => {
                    let next_pos = if m.end > m.start { m.end } else { m.end + 1 };
                    out.push(m);
                    pos = next_pos;
                }
                None => break,
            }
        }
        out
    }

    pub fn replace_all(&self, text: &str, replacement: &str) -> String {
        let chars: Vec<char> = text.chars().collect();
        let matches = self.find_all(text);
        if matches.is_empty() {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        for m in matches {
            for &ch in &chars[last..m.start] {
                out.push(ch);
            }
            expand_replacement(replacement, &m, &mut out);
            last = m.end;
        }
        for &ch in &chars[last..] {
            out.push(ch);
        }
        out
    }

    /// Pike VM leftmost-first search starting at `start_pos` in `O(N * M)` worst-case time.
    fn find_from(&self, chars: &[char], start_pos: usize) -> Option<RegexMatch> {
        let num_insts = self.prog.len();
        let num_slots = (self.num_groups + 1) * 2;
        let mut curr: Vec<(usize, Vec<Option<usize>>)> = Vec::new();
        let mut next: Vec<(usize, Vec<Option<usize>>)> = Vec::new();
        let mut vis_curr = vec![0u64; num_insts];
        let mut vis_next = vec![0u64; num_insts];
        let mut curr_gen = 1u64;
        let mut next_gen = 2u64;
        let mut best: Option<Vec<Option<usize>>> = None;

        for i in start_pos..=chars.len() {
            if best.is_none() {
                self.add_thread(
                    &mut curr,
                    &mut vis_curr,
                    curr_gen,
                    0,
                    vec![None; num_slots],
                    chars,
                    i,
                );
            } else if curr.is_empty() {
                break;
            }

            let cur_ch = chars.get(i).copied();
            for (pc, slots) in curr.drain(..) {
                match &self.prog[pc] {
                    Inst::Match => {
                        best = Some(slots);
                        break;
                    }
                    Inst::Char(c) => {
                        if cur_ch == Some(*c) {
                            self.add_thread(
                                &mut next,
                                &mut vis_next,
                                next_gen,
                                pc + 1,
                                slots,
                                chars,
                                i + 1,
                            );
                        }
                    }
                    Inst::Any => {
                        if let Some(ch) = cur_ch
                            && ch != '\n'
                        {
                            self.add_thread(
                                &mut next,
                                &mut vis_next,
                                next_gen,
                                pc + 1,
                                slots,
                                chars,
                                i + 1,
                            );
                        }
                    }
                    Inst::Class { negated, items } => {
                        if let Some(ch) = cur_ch {
                            let hit = items.iter().any(|it| it.matches(ch));
                            if hit != *negated {
                                self.add_thread(
                                    &mut next,
                                    &mut vis_next,
                                    next_gen,
                                    pc + 1,
                                    slots,
                                    chars,
                                    i + 1,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
            curr.clear();

            if next.is_empty() && best.is_some() {
                break;
            }
            std::mem::swap(&mut curr, &mut next);
            std::mem::swap(&mut vis_curr, &mut vis_next);
            curr_gen = next_gen;
            next_gen += 1;
        }

        let slots = best?;
        let start = slots[0].unwrap_or(start_pos);
        let end = slots[1].unwrap_or(start);
        let text: String = chars[start..end].iter().collect();
        let mut groups = Vec::with_capacity(self.num_groups);
        for g in 1..=self.num_groups {
            let s = slots.get(g * 2).copied().flatten();
            let e = slots.get(g * 2 + 1).copied().flatten();
            match (s, e) {
                (Some(gs), Some(ge)) if gs <= ge && ge <= chars.len() => {
                    groups.push(Some(chars[gs..ge].iter().collect()));
                }
                _ => groups.push(None),
            }
        }
        Some(RegexMatch {
            text,
            start,
            end,
            groups,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn add_thread(
        &self,
        list: &mut Vec<(usize, Vec<Option<usize>>)>,
        visited: &mut [u64],
        epoch: u64,
        pc: usize,
        slots: Vec<Option<usize>>,
        chars: &[char],
        pos: usize,
    ) {
        // Explicit stack avoids Rust call-stack overflow on deeply chained epsilon transitions
        let mut work: Vec<(usize, Vec<Option<usize>>)> = vec![(pc, slots)];
        while let Some((cur_pc, cur_slots)) = work.pop() {
            if cur_pc >= self.prog.len() || visited[cur_pc] == epoch {
                continue;
            }
            visited[cur_pc] = epoch;
            match self.prog[cur_pc] {
                Inst::Jmp(target) => {
                    work.push((target, cur_slots));
                }
                Inst::Split(a, b) => {
                    // Push `b` first so `a` is popped and explored first (leftmost/greedy priority)
                    work.push((b, cur_slots.clone()));
                    work.push((a, cur_slots));
                }
                Inst::Save(slot) => {
                    let mut next_slots = cur_slots;
                    if slot < next_slots.len() {
                        next_slots[slot] = Some(pos);
                    }
                    work.push((cur_pc + 1, next_slots));
                }
                Inst::AssertStart => {
                    if pos == 0 {
                        work.push((cur_pc + 1, cur_slots));
                    }
                }
                Inst::AssertEnd => {
                    if pos == chars.len() {
                        work.push((cur_pc + 1, cur_slots));
                    }
                }
                Inst::AssertWordBoundary => {
                    if is_word_boundary(chars, pos) {
                        work.push((cur_pc + 1, cur_slots));
                    }
                }
                Inst::AssertNonWordBoundary => {
                    if !is_word_boundary(chars, pos) {
                        work.push((cur_pc + 1, cur_slots));
                    }
                }
                _ => {
                    list.push((cur_pc, cur_slots));
                }
            }
        }
    }
}

#[inline]
fn is_word_char(ch: Option<char>) -> bool {
    matches!(ch, Some(c) if c.is_ascii_alphanumeric() || c == '_')
}

#[inline]
fn is_word_boundary(chars: &[char], pos: usize) -> bool {
    let left = pos.checked_sub(1).and_then(|i| chars.get(i).copied());
    let right = chars.get(pos).copied();
    is_word_char(left) != is_word_char(right)
}

fn expand_replacement(repl: &str, m: &RegexMatch, out: &mut String) {
    let bytes = repl.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if next == b'$' {
                out.push('$');
                i += 2;
                continue;
            }
            if next == b'{' {
                if let Some(close) = repl[i + 2..].find('}') {
                    let num_str = &repl[i + 2..i + 2 + close];
                    if let Ok(idx) = num_str.parse::<usize>() {
                        if idx == 0 {
                            out.push_str(&m.text);
                        } else if let Some(Some(g)) = m.groups.get(idx - 1) {
                            out.push_str(g);
                        }
                        i += 2 + close + 1;
                        continue;
                    }
                }
            } else if next.is_ascii_digit() {
                let mut end = i + 1;
                while end < bytes.len() && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                if let Ok(idx) = repl[i + 1..end].parse::<usize>() {
                    if idx == 0 {
                        out.push_str(&m.text);
                    } else if let Some(Some(g)) = m.groups.get(idx - 1) {
                        out.push_str(g);
                    }
                    i = end;
                    continue;
                }
            }
        }
        let ch = repl[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
}

// =============================================================================
// Regex Recursive-Descent Parser
// =============================================================================

struct Parser<'a> {
    chars: &'a [char],
    pos: usize,
    num_groups: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += 1;
        Some(ch)
    }

    fn parse_alt(&mut self) -> Result<Ast, String> {
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Ast::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<Ast, String> {
        let mut items = Vec::new();
        while let Some(ch) = self.peek() {
            if ch == ')' || ch == '|' {
                break;
            }
            items.push(self.parse_quantified()?);
        }
        match items.len() {
            0 => Ok(Ast::Empty),
            1 => Ok(items.pop().unwrap()),
            _ => Ok(Ast::Concat(items)),
        }
    }

    fn parse_quantified(&mut self) -> Result<Ast, String> {
        let mut atom = self.parse_atom()?;
        loop {
            let (min, max) = match self.peek() {
                Some('*') => {
                    self.pos += 1;
                    (0, None)
                }
                Some('+') => {
                    self.pos += 1;
                    (1, None)
                }
                Some('?') => {
                    self.pos += 1;
                    (0, Some(1))
                }
                Some('{') => {
                    if let Some((lo, hi)) = self.try_parse_brace_quantifier()? {
                        (lo, hi)
                    } else {
                        break;
                    }
                }
                _ => break,
            };
            let greedy = if self.peek() == Some('?') {
                self.pos += 1;
                false
            } else {
                true
            };
            atom = Ast::Repeat {
                inner: Box::new(atom),
                min,
                max,
                greedy,
            };
        }
        Ok(atom)
    }

    fn try_parse_brace_quantifier(&mut self) -> Result<Option<(usize, Option<usize>)>, String> {
        let saved = self.pos;
        self.pos += 1; // consume '{'
        let Some(min) = self.read_uint() else {
            self.pos = saved;
            return Ok(None);
        };
        if min > MAX_REPEAT_COUNT {
            return Err(format!("regex quantifier {{{min}}} exceeds limit {MAX_REPEAT_COUNT}"));
        }
        match self.peek() {
            Some('}') => {
                self.pos += 1;
                Ok(Some((min, Some(min))))
            }
            Some(',') => {
                self.pos += 1;
                if self.peek() == Some('}') {
                    self.pos += 1;
                    return Ok(Some((min, None)));
                }
                let Some(max) = self.read_uint() else {
                    self.pos = saved;
                    return Ok(None);
                };
                if self.peek() != Some('}') {
                    self.pos = saved;
                    return Ok(None);
                }
                self.pos += 1;
                if max < min {
                    return Err(format!(
                        "regex quantifier {{{min},{max}}} has max < min"
                    ));
                }
                if max > MAX_REPEAT_COUNT {
                    return Err(format!(
                        "regex quantifier {{{min},{max}}} exceeds limit {MAX_REPEAT_COUNT}"
                    ));
                }
                Ok(Some((min, Some(max))))
            }
            _ => {
                self.pos = saved;
                Ok(None)
            }
        }
    }

    fn read_uint(&mut self) -> Option<usize> {
        let start = self.pos;
        let mut val: usize = 0;
        while let Some(ch) = self.peek() {
            if let Some(d) = ch.to_digit(10) {
                val = val.saturating_mul(10).saturating_add(d as usize);
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start { None } else { Some(val) }
    }

    fn parse_atom(&mut self) -> Result<Ast, String> {
        let ch = self
            .next()
            .ok_or_else(|| "regex syntax error: unexpected end of pattern".to_string())?;
        match ch {
            '.' => Ok(Ast::Any),
            '^' => Ok(Ast::AssertStart),
            '$' => Ok(Ast::AssertEnd),
            '*' | '+' | '?' => Err(format!(
                "regex syntax error: quantifier `{ch}` with nothing to repeat"
            )),
            '(' => {
                let non_cap =
                    self.chars.get(self.pos) == Some(&'?') && self.chars.get(self.pos + 1) == Some(&':');
                let idx = if non_cap {
                    self.pos += 2;
                    None
                } else {
                    self.num_groups += 1;
                    Some(self.num_groups)
                };
                let inner = self.parse_alt()?;
                if self.next() != Some(')') {
                    return Err("regex syntax error: unclosed `(`".to_string());
                }
                Ok(Ast::Group {
                    index: idx,
                    inner: Box::new(inner),
                })
            }
            '[' => self.parse_class(),
            '\\' => self.parse_escape_atom(),
            other => Ok(Ast::Char(other)),
        }
    }

    fn parse_escape_atom(&mut self) -> Result<Ast, String> {
        let ch = self
            .next()
            .ok_or_else(|| "regex syntax error: trailing backslash".to_string())?;
        match ch {
            'd' => Ok(Ast::Class {
                negated: false,
                items: vec![ClassItem::Digit(true)],
            }),
            'D' => Ok(Ast::Class {
                negated: false,
                items: vec![ClassItem::Digit(false)],
            }),
            'w' => Ok(Ast::Class {
                negated: false,
                items: vec![ClassItem::Word(true)],
            }),
            'W' => Ok(Ast::Class {
                negated: false,
                items: vec![ClassItem::Word(false)],
            }),
            's' => Ok(Ast::Class {
                negated: false,
                items: vec![ClassItem::Space(true)],
            }),
            'S' => Ok(Ast::Class {
                negated: false,
                items: vec![ClassItem::Space(false)],
            }),
            'b' => Ok(Ast::AssertWordBoundary),
            'B' => Ok(Ast::AssertNonWordBoundary),
            'n' => Ok(Ast::Char('\n')),
            'r' => Ok(Ast::Char('\r')),
            't' => Ok(Ast::Char('\t')),
            other => Ok(Ast::Char(other)),
        }
    }

    fn parse_class(&mut self) -> Result<Ast, String> {
        let negated = if self.peek() == Some('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut items = Vec::new();
        let mut first = true;
        while let Some(ch) = self.peek() {
            if ch == ']' && !first {
                self.pos += 1;
                return Ok(Ast::Class { negated, items });
            }
            first = false;
            let item = self.parse_class_item()?;
            if let ClassItem::Single(lo) = item
                && self.peek() == Some('-')
                && self.chars.get(self.pos + 1).is_some_and(|&c| c != ']')
            {
                self.pos += 1; // consume '-'
                match self.parse_class_item()? {
                    ClassItem::Single(hi) => {
                        if hi < lo {
                            return Err(format!(
                                "regex syntax error: invalid character range `{lo}-{hi}`"
                            ));
                        }
                        items.push(ClassItem::Range(lo, hi));
                    }
                    other => {
                        items.push(ClassItem::Single(lo));
                        items.push(ClassItem::Single('-'));
                        items.push(other);
                    }
                }
            } else {
                items.push(item);
            }
        }
        Err("regex syntax error: unclosed character class `[`".to_string())
    }

    fn parse_class_item(&mut self) -> Result<ClassItem, String> {
        let ch = self
            .next()
            .ok_or_else(|| "regex syntax error: unclosed character class `[`".to_string())?;
        if ch == '\\' {
            let esc = self
                .next()
                .ok_or_else(|| "regex syntax error: trailing backslash in `[`".to_string())?;
            match esc {
                'd' => Ok(ClassItem::Digit(true)),
                'D' => Ok(ClassItem::Digit(false)),
                'w' => Ok(ClassItem::Word(true)),
                'W' => Ok(ClassItem::Word(false)),
                's' => Ok(ClassItem::Space(true)),
                'S' => Ok(ClassItem::Space(false)),
                'n' => Ok(ClassItem::Single('\n')),
                'r' => Ok(ClassItem::Single('\r')),
                't' => Ok(ClassItem::Single('\t')),
                other => Ok(ClassItem::Single(other)),
            }
        } else {
            Ok(ClassItem::Single(ch))
        }
    }
}

// =============================================================================
// AST -> Thompson NFA Bytecode Compiler
// =============================================================================

struct Compiler {
    prog: Vec<Inst>,
}

impl Compiler {
    fn emit(&mut self, inst: Inst) -> Result<usize, String> {
        if self.prog.len() >= MAX_NFA_STATES {
            return Err(format!(
                "regex too large (exceeded {MAX_NFA_STATES} NFA states)"
            ));
        }
        let idx = self.prog.len();
        self.prog.push(inst);
        Ok(idx)
    }

    fn compile_ast(&mut self, ast: &Ast) -> Result<(), String> {
        match ast {
            Ast::Empty => Ok(()),
            Ast::Char(c) => {
                self.emit(Inst::Char(*c))?;
                Ok(())
            }
            Ast::Any => {
                self.emit(Inst::Any)?;
                Ok(())
            }
            Ast::Class { negated, items } => {
                self.emit(Inst::Class {
                    negated: *negated,
                    items: items.clone(),
                })?;
                Ok(())
            }
            Ast::AssertStart => {
                self.emit(Inst::AssertStart)?;
                Ok(())
            }
            Ast::AssertEnd => {
                self.emit(Inst::AssertEnd)?;
                Ok(())
            }
            Ast::AssertWordBoundary => {
                self.emit(Inst::AssertWordBoundary)?;
                Ok(())
            }
            Ast::AssertNonWordBoundary => {
                self.emit(Inst::AssertNonWordBoundary)?;
                Ok(())
            }
            Ast::Concat(parts) => {
                for p in parts {
                    self.compile_ast(p)?;
                }
                Ok(())
            }
            Ast::Group { index, inner } => {
                if let Some(g) = index {
                    self.emit(Inst::Save(g * 2))?;
                    self.compile_ast(inner)?;
                    self.emit(Inst::Save(g * 2 + 1))?;
                } else {
                    self.compile_ast(inner)?;
                }
                Ok(())
            }
            Ast::Alt(branches) => {
                let mut end_jmps = Vec::with_capacity(branches.len());
                for (i, branch) in branches.iter().enumerate() {
                    if i + 1 < branches.len() {
                        let split_pc = self.emit(Inst::Split(0, 0))?;
                        let left_pc = self.prog.len();
                        self.compile_ast(branch)?;
                        let jmp_pc = self.emit(Inst::Jmp(0))?;
                        end_jmps.push(jmp_pc);
                        let right_pc = self.prog.len();
                        self.prog[split_pc] = Inst::Split(left_pc, right_pc);
                    } else {
                        self.compile_ast(branch)?;
                    }
                }
                let end_pc = self.prog.len();
                for j in end_jmps {
                    self.prog[j] = Inst::Jmp(end_pc);
                }
                Ok(())
            }
            Ast::Repeat {
                inner,
                min,
                max,
                greedy,
            } => {
                // Emit `min` mandatory copies
                for _ in 0..*min {
                    self.compile_ast(inner)?;
                }
                match max {
                    None => {
                        // Zero-or-more loop (`*` / `*?`)
                        let split_pc = self.emit(Inst::Split(0, 0))?;
                        let body_pc = self.prog.len();
                        self.compile_ast(inner)?;
                        self.emit(Inst::Jmp(split_pc))?;
                        let after_pc = self.prog.len();
                        self.prog[split_pc] = if *greedy {
                            Inst::Split(body_pc, after_pc)
                        } else {
                            Inst::Split(after_pc, body_pc)
                        };
                    }
                    Some(hi) => {
                        // `(hi - min)` optional copies (`?` / `??`)
                        for _ in *min..*hi {
                            let split_pc = self.emit(Inst::Split(0, 0))?;
                            let body_pc = self.prog.len();
                            self.compile_ast(inner)?;
                            let after_pc = self.prog.len();
                            self.prog[split_pc] = if *greedy {
                                Inst::Split(body_pc, after_pc)
                            } else {
                                Inst::Split(after_pc, body_pc)
                            };
                        }
                    }
                }
                Ok(())
            }
        }
    }
}
