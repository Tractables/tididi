//! Writers for the [public text format](crate::io#text-format).

use crate::diagram::ChildPair;
use crate::isa::prefetch_line;

use std::io::{Seek, Write};
use std::path::Path;

use crate::diagram::Tdd;

use super::{IoError, TDD_FORMAT_VERSION};
use super::numbering::{number_reachable, LevelNumbering, OMITTED};

/// Write a diagram to a file in `.tdd` text format, creating or truncating
/// the file.
///
/// # Errors
///
/// [`IoError::Format`] if the diagram has a marginal level
/// ([`Tdd::has_marginal_level`]) — the format is structural and cannot express
/// a level that stores per-node values instead of nodes. Nothing is written
/// and no file is created in that case. [`IoError::Io`] if the file cannot be
/// created or a write to it fails; a partial file may then be left behind.
///
/// ```
/// use tididi::vtree::Home;
/// use tididi::{Tdd, Vtree};
/// use tididi::io::{load_tdd, save_tdd};
///
/// let vtree = Home::new(Vtree::balanced(3));
/// let f = Tdd::clause(&vtree, [1, -2])?;
/// let path = std::env::temp_dir().join("tididi-doc-save.tdd");
/// save_tdd(&f, &path)?;
/// let restored = load_tdd(&path, &vtree)?;
/// assert!(restored.equivalent(&f)?);
/// # tididi::test_helpers::assert_canonical(&f);
/// # tididi::test_helpers::assert_canonical(&restored);
/// # std::fs::remove_file(&path)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn save_tdd(f: &Tdd, path: impl AsRef<Path>) -> Result<(), IoError> {
    // Checked before `File::create` so a rejected diagram leaves no stray file.
    super::reject_marginal_levels(f, "save_tdd")?;

    let mut file = std::fs::File::create(path.as_ref())?;
    // Pre-size a large output so that the writes need not each extend the
    // file; a pipe or a device refuses.
    let estimated_bytes = f.pair_count() as u64 * 12;
    let presized = estimated_bytes > 8 << 20 && file.set_len(estimated_bytes).is_ok();
    write_tdd(&mut file, f)?;
    if presized {
        let written = file.stream_position()?;
        file.set_len(written)?;
    }
    Ok(())
}

/// Write a diagram in `.tdd` text format to any writer. `w` is not flushed.
///
/// # Errors
///
/// [`IoError::Format`] if the diagram has a marginal level
/// ([`Tdd::has_marginal_level`]) — the format is structural and cannot express
/// a level that stores per-node values instead of nodes. Nothing is written to
/// `w` in that case. [`IoError::Io`] if a write to `w` fails.
///
/// A diagram on a weighted vtree with no marginal level is written; the
/// file drops the weights, so it reads back in integer mode on the vtree
/// it is read onto.
///
/// Save the vtree and diagram together, then restore them:
///
/// ```
/// use tididi::vtree::Home;
/// use tididi::{Tdd, Vtree};
/// use tididi::io::{read_tdd, write_tdd};
///
/// let vtree = Home::new(Vtree::balanced(3));
/// let f = Tdd::clause(&vtree, [1, -2])?;
/// let vtree_text = vtree.to_text();
/// let mut bytes = Vec::new();
/// write_tdd(&mut bytes, &f)?;
///
/// let loaded_vtree = Home::new(Vtree::from_text(&vtree_text)?);
/// let loaded = read_tdd(&mut bytes.as_slice(), &loaded_vtree)?;
/// let expected = Tdd::clause(&loaded_vtree, [1, -2])?;
/// assert!(loaded.equivalent(&expected)?);
/// # tididi::test_helpers::assert_canonical(&f);
/// # tididi::test_helpers::assert_canonical(&loaded);
/// # tididi::test_helpers::assert_canonical(&expected);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn write_tdd<W: Write>(w: &mut W, tdd: &Tdd) -> Result<(), IoError> {
    super::reject_marginal_levels(tdd, "write_tdd")?;

    let vtree = &tdd.vtree;
    let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
    push_format_header(&mut buf);

    if tdd.is_zero() || tdd.is_one() {
        push_problem_line(&mut buf, tdd, None)?;
        w.write_all(&buf)?;
        return Ok(());
    }

    let numbering = number_reachable(tdd);
    let out_local = numbering[tdd.output.vtree.idx()].local[tdd.output.local.idx()];
    debug_assert_ne!(out_local, OMITTED, "output node must be reachable");

    push_problem_line(&mut buf, tdd, Some(out_local))?;
    w.write_all(&buf)?;
    buf.clear();

    // "L <`vtree_idx`> <var>": the vtree leaf → variable mapping. Each leaf has 3
    // implicit diagram nodes — one(0), pos(1), neg(2) — which are not written.
    for (t, var) in vtree.leaf_bottomup() {
        writeln!(buf, "L {} {}", vtree.topo_pos(t), var.0)?;
    }
    w.write_all(&buf)?;

    write_internal_lines(w, tdd, &numbering)
}

/// A compact record reference travels with the data; the full specification is in rustdoc.
fn push_format_header(buf: &mut Vec<u8>) {
    buf.extend_from_slice(
        b"c tididi: Tree Decision Diagram over a separately stored vtree.\n\
          c Records (whitespace-separated; blank lines and c comments are ignored):\n\
          c   p tdd <version> <num_leaves> <num_vtree_nodes> <out_vtree> <out_local>\n\
          c   L <vtree_idx> <var>\n\
          c   I <vtree_idx> <left_vtree> <right_vtree> <l0> <r0> [<l1> <r1> ...]\n\
          c The p record comes first. This writer uses format version ",
    );
    buf.extend_from_slice(TDD_FORMAT_VERSION.to_string().as_bytes());
    buf.extend_from_slice(
        b".\n\
          c Readers accept only explicitly supported format versions.\n\
          c Output is node (out_vtree, out_local); out_vtree is the vtree root.\n\
          c For false, out_local is ZERO and no L or I records follow.\n\
          c On a vtree with no node, true is ONE.\n\
          c Vtree IDs match Vtree::to_text(); readers match structure, not memory indices.\n\
          c Otherwise every leaf has one L record; var is one-based.\n\
          c Each I record is OR_k(left_k AND right_k), with deterministic pairs.\n\
          c Pair indices are zero-based within their respective child levels.\n\
          c Leaf indices: 0 = true, 1 = positive literal, 2 = negative literal.\n\
          c Internal indices follow I-record order within each vtree level.\n\
          c Writers emit reachable nodes only, children before parents.\n\
          c Weights and marginal values are not stored.\n",
    );
}

/// The `p tdd` line. `out_local` is `None` for a constant, which writes the
/// `ZERO` or `ONE` token in its place and ends the file.
fn push_problem_line(buf: &mut Vec<u8>, tdd: &Tdd, out_local: Option<u32>) -> std::io::Result<()> {
    let (leaves, nodes) = (tdd.vtree.num_leaves(), tdd.vtree.num_nodes());
    let output = if nodes == 0 { 0 } else { tdd.vtree.topo_pos(tdd.output.vtree) };
    write!(buf, "p tdd {TDD_FORMAT_VERSION} {leaves} {nodes} {output} ")?;
    match out_local {
        Some(local) => writeln!(buf, "{local}"),
        None => writeln!(buf, "{}", if tdd.is_one() { "ONE" } else { "ZERO" }),
    }
}

/// The `I` lines: one per reachable internal node, its pairs written through
/// `numbering` so the reader's sequential local indices line up. Marginal
/// levels are refused at entry, so both sides of a pair are node indices.
fn write_internal_lines<W: Write>(w: &mut W, tdd: &Tdd, numbering: &[LevelNumbering]) -> Result<(), IoError> {
    let mut out = Lines { w, buf: vec![0; 64 << 10], pos: 0 };
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (t, left_vtree, right_vtree) in tdd.vtree.internal_bottomup() {
        let local = &numbering[t.idx()].local;
        render(&numbering[left_vtree.idx()].local, &mut left);
        render(&numbering[right_vtree.idx()].local, &mut right);
        let [t_pos, left_pos, right_pos] = [t, left_vtree, right_vtree].map(|v| tdd.vtree.topo_pos(v));
        let head = padded(format!("I {t_pos} {left_pos} {right_pos}").as_bytes());
        let level = tdd.stored_level(t);
        level.try_for_each_node(0..level.nodes().len(), |i, pairs| {
            if local[i] == OMITTED { Ok(()) } else { out.line(&head, pairs, &left, &right) }
        })?;
    }
    out.w.write_all(&out.buf[..out.pos])?;
    Ok(())
}

/// `text` padded to `N` bytes, the last of which holds its length, for
/// [`put`].
pub(super) fn padded<const N: usize>(text: &[u8]) -> [u8; N] {
    let mut slot = [0; N];
    slot[..text.len()].copy_from_slice(text);
    slot[N - 1] = text.len() as u8;
    slot
}

/// Copy a [`padded`] text whole to `at`; returns where the text ends.
#[inline(always)]
fn put<const N: usize>(buf: &mut [u8], at: usize, text: &[u8; N]) -> usize {
    buf[at..at + N].copy_from_slice(text);
    at + text[N - 1] as usize
}

/// A node's line before its pairs: `I` and three vtree positions.
pub(super) const HEAD: usize = 40;

/// A file index after a space.
pub(super) type Text = [u8; 16];

/// The text of each of a level's file indices, rendered once for all the
/// pairs that name the node. The indices are consecutive, so most differ from
/// the one before in their last digit alone.
pub(super) fn render(local: &[u32], out: &mut Vec<Text>) {
    let (mut text, mut slot, mut one) = (vec![b' '], 0, 0);
    let mut digits = itoa::Buffer::new();
    out.clear();
    out.extend(local.iter().map(|&n| {
        if n % 10 == 0 {
            text.truncate(1);
            text.extend_from_slice(digits.format(n).as_bytes());
            slot = u128::from_le_bytes(padded(&text));
            one = 1 << (8 * (text.len() - 1));
        } else if n != OMITTED {
            slot += one;
        }
        slot.to_le_bytes()
    }));
}

/// How many pairs ahead the texts of a pair are asked for, on a level whose
/// two tables of them take [`PREFETCH_BYTES`]: below that the cache holds
/// most and asking costs more than it saves.
const AHEAD: usize = 16;
const PREFETCH_BYTES: usize = 32 << 20;

/// A buffer of fixed length filled up to `pos` and passed to `w` when the
/// next piece would not fit, so a piece is copied at a fixed length and a
/// line may be split across writes.
pub(super) struct Lines<'w, W: Write> {
    pub(super) w: &'w mut W,
    pub(super) buf: Vec<u8>,
    pub(super) pos: usize,
}

impl<W: Write> Lines<'_, W> {
    #[inline(always)]
    fn room(&mut self, n: usize) -> Result<(), IoError> {
        if self.pos + n > self.buf.len() {
            self.w.write_all(&self.buf[..self.pos])?;
            self.pos = 0;
        }
        Ok(())
    }

    /// One node's line: `head`, then the texts of its pairs, whose sides
    /// index `left` and `right`. The room is checked once a block of pairs,
    /// the first with the head's.
    #[inline(always)]
    pub(super) fn line(&mut self, head: &[u8; HEAD], pairs: &[ChildPair], left: &[Text], right: &[Text]) -> Result<(), IoError> {
        const BLOCK: usize = 1024;
        let bytes = |block: &[ChildPair]| block.len() * 2 * size_of::<Text>() + 1;
        let (first, rest) = pairs.split_at(pairs.len().min(BLOCK));
        self.room(HEAD + bytes(first))?;
        self.pos = put(&mut self.buf, self.pos, head);
        self.pairs(first, left, right);
        for block in rest.chunks(BLOCK) {
            self.room(bytes(block))?;
            self.pairs(block, left, right);
        }
        self.buf[self.pos] = b'\n';
        self.pos += 1;
        Ok(())
    }

    #[inline(always)]
    fn pairs(&mut self, pairs: &[ChildPair], left: &[Text], right: &[Text]) {
        let far = size_of_val(left) + size_of_val(right) >= PREFETCH_BYTES;
        let (buf, mut pos) = (&mut self.buf[..], self.pos);
        for (i, pair) in pairs.iter().enumerate() {
            if far && let Some(next) = pairs.get(i + AHEAD) {
                prefetch_line(left.as_ptr().wrapping_add(next.left.0 as usize));
                prefetch_line(right.as_ptr().wrapping_add(next.right.0 as usize));
            }
            pos = put(buf, pos, &left[pair.left.0 as usize]);
            pos = put(buf, pos, &right[pair.right.0 as usize]);
        }
        self.pos = pos;
    }
}
