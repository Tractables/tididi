//! Writers for the [public text format](crate::io#text-format).

use crate::diagram::ChildDecoder;

use std::io::{BufWriter, Seek, Write};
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

    const BUFFER_BYTES: usize = 8 << 20;
    let file = std::fs::File::create(path.as_ref())?;
    let estimated_bytes = f.pair_count() * 12 + 4096;
    let presize = estimated_bytes > BUFFER_BYTES;
    // Pre-size multi-buffer outputs so writes need not each extend the file.
    if presize { let _ = file.set_len(estimated_bytes as u64); }
    let mut writer = BufWriter::with_capacity(BUFFER_BYTES, file);
    write_tdd(&mut writer, f)?;
    writer.flush()?;
    if presize {
        let file = writer.get_mut();
        let written = file.stream_position()?;
        file.set_len(written)?;
    }
    Ok(())
}

/// Append an integer to a byte buffer through `itoa`, without `fmt::Formatter`.
fn push_num<N: itoa::Integer>(buf: &mut Vec<u8>, n: N) {
    let mut b = itoa::Buffer::new();
    buf.extend_from_slice(b.format(n).as_bytes());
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
        push_problem_line(&mut buf, tdd, None);
        w.write_all(&buf)?;
        return Ok(());
    }

    let numbering = number_reachable(tdd);
    let out_local = numbering[tdd.output.vtree.idx()].local[tdd.output.local.idx()];
    debug_assert_ne!(out_local, OMITTED, "output node must be reachable");

    push_problem_line(&mut buf, tdd, Some(out_local));
    w.write_all(&buf)?;
    buf.clear();

    // "L <`vtree_idx`> <var>": the vtree leaf → variable mapping. Each leaf has 3
    // implicit diagram nodes — one(0), pos(1), neg(2) — which are not written.
    for (t, var) in vtree.leaf_bottomup() {
        buf.extend_from_slice(b"L ");
        push_num(&mut buf, vtree.topo_pos(t));
        buf.push(b' ');
        push_num(&mut buf, var.0);
        buf.push(b'\n');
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
    push_num(buf, TDD_FORMAT_VERSION);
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
fn push_problem_line(buf: &mut Vec<u8>, tdd: &Tdd, out_local: Option<u32>) {
    buf.extend_from_slice(b"p tdd ");
    push_num(buf, TDD_FORMAT_VERSION);
    buf.push(b' ');
    push_num(buf, tdd.vtree.num_leaves());
    buf.push(b' ');
    push_num(buf, tdd.vtree.num_nodes());
    buf.push(b' ');
    push_num(buf, if tdd.vtree.num_nodes() == 0 { 0 } else { tdd.vtree.topo_pos(tdd.output.vtree) });
    match out_local {
        Some(local) => {
            buf.push(b' ');
            push_num(buf, local);
        }
        None if tdd.is_one() => buf.extend_from_slice(b" ONE"),
        None => buf.extend_from_slice(b" ZERO"),
    }
    buf.push(b'\n');
}

/// The `I` lines: one per reachable internal node, its pairs written through
/// `numbering` so the reader's sequential local indices line up.
fn write_internal_lines<W: Write>(w: &mut W, tdd: &Tdd, numbering: &[LevelNumbering]) -> Result<(), IoError> {
    let mut out = Lines { w, buf: vec![0; 64 << 10], pos: 0 };
    let mut head = Vec::new();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (t, left_vtree, right_vtree) in tdd.vtree.internal_bottomup() {
        let local = &numbering[t.idx()].local;
        render(&numbering[left_vtree.idx()].local, &mut left);
        render(&numbering[right_vtree.idx()].local, &mut right);
        head.clear();
        head.extend_from_slice(b"I ");
        push_num(&mut head, tdd.vtree.topo_pos(t));
        head.push(b' ');
        push_num(&mut head, tdd.vtree.topo_pos(left_vtree));
        head.push(b' ');
        push_num(&mut head, tdd.vtree.topo_pos(right_vtree));
        for (i, pairs) in tdd.stored_level(t).internal_inputs_iter() {
            if local[i] == OMITTED {
                continue;
            }
            out.bytes(&head)?;
            // Marginal levels are refused at entry, so both sides are plain
            // node indices.
            for pair in pairs {
                let decoder = ChildDecoder::structural();
                out.pair(&left[decoder.node(pair.left).idx()], &right[decoder.node(pair.right).idx()])?;
            }
            out.bytes(b"\n")?;
        }
    }
    out.w.write_all(&out.buf[..out.pos])?;
    Ok(())
}

/// A file index as text after a space, padded; the last byte holds the
/// text's length, so the slot is copied whole and the cursor moved by the
/// length.
pub(super) type Text = [u8; 12];

/// The text of each of a level's file indices, rendered once for all the
/// pairs that name the node.
pub(super) fn render(local: &[u32], out: &mut Vec<Text>) {
    out.clear();
    out.extend(local.iter().map(|&n| {
        let mut slot = [0; 12];
        if n != OMITTED {
            let mut b = itoa::Buffer::new();
            let digits = b.format(n).as_bytes();
            slot[0] = b' ';
            slot[1..=digits.len()].copy_from_slice(digits);
            slot[11] = digits.len() as u8 + 1;
        }
        slot
    }));
}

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

    pub(super) fn bytes(&mut self, b: &[u8]) -> Result<(), IoError> {
        self.room(b.len())?;
        self.buf[self.pos..self.pos + b.len()].copy_from_slice(b);
        self.pos += b.len();
        Ok(())
    }

    #[inline(always)]
    pub(super) fn pair(&mut self, left: &Text, right: &Text) -> Result<(), IoError> {
        self.room(24)?;
        self.buf[self.pos..self.pos + 12].copy_from_slice(left);
        self.pos += left[11] as usize;
        self.buf[self.pos..self.pos + 12].copy_from_slice(right);
        self.pos += right[11] as usize;
        Ok(())
    }
}
