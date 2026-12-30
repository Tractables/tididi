//! The `.vtree` text format, the format of the SDD package: nodes appear
//! children before parents, with 1-indexed variable ids. Both directions live
//! together: what one writes the other has to accept.

use super::{VarId, Vtree, VtreeError, VtreeIdx, VtreeNode};

impl Vtree {
    /// Parse the `.vtree` text format with a fresh execution context.
    ///
    /// Format: `vtree N` header, then N lines of `L <id> <var_1indexed>` or
    /// `I <id> <left> <right>`. Node ids are `0..N`, in any order; variables
    /// are 1-based. The last node listed is the root. Blank lines and lines
    /// whose first token is `c` are ignored, including before the header.
    ///
    /// # Errors
    ///
    /// [`VtreeError::Text`] describing what is wrong with `s`: a missing or
    /// invalid header, a malformed node line, an unparseable id, a node or
    /// variable id outside the range the header declares, a variable carried by
    /// two leaves, a duplicate node id, a node-record count different from the
    /// header, node lines that do not describe a single tree, or a largest
    /// variable id too wide to index a table by. Variable ids may be sparse —
    /// [`to_text`](Vtree::to_text) writes them back unchanged — but the span
    /// they cover is what sizes that table, so it is bounded.
    ///
    /// ```
    /// use tididi::vtree::{Vtree, VtreeError};
    ///
    /// let text = "vtree 3\nL 0 1\nL 1 2\nI 2 0 1\n";
    /// let vtree = Vtree::from_text(text)?;
    /// assert_eq!(vtree.num_leaves(), 2);
    /// assert_eq!(vtree.to_text(), text);
    ///
    /// // A node line naming a child that was never declared is refused.
    /// match Vtree::from_text("vtree 2\nL 0 1\nI 1 0 7\n") {
    ///     Ok(_) => unreachable!(),
    ///     Err(VtreeError::Text(msg)) => assert!(!msg.is_empty()),
    ///     Err(other) => unreachable!("{other}"),
    /// }
    /// # Ok::<(), tididi::vtree::VtreeError>(())
    /// ```
    pub fn from_text(s: &str) -> Result<Self, VtreeError> {
        Self::parse_vtree_text(s).map_err(VtreeError::Text)
    }

    /// The parse itself, reporting a plain sentence.
    fn parse_vtree_text(s: &str) -> Result<Self, String> {
        let mut lines = s.lines().map(str::trim).filter(|line| {
            !matches!(line.split_whitespace().next(), None | Some("c"))
        });
        let n = parse_header(lines.next().ok_or("empty vtree file")?)?;

        let records = lines.clone().count();
        if records != n {
            return Err(format!("header declares {n} nodes but the file contains {records} node records"));
        }
        let mut nodes = vec![None; n];
        let mut last_id = 0usize;
        for line in lines {
            let (id, node) = parse_node(line)?;
            let slot = nodes.get_mut(id).ok_or_else(|| {
                format!("node id {id} is out of range for the {n} nodes the header declares")
            })?;
            if slot.is_some() { return Err(format!("duplicate node id {id}")); }
            *slot = Some(node);
            last_id = id;
        }

        let nodes: Vec<VtreeNode> = nodes
            .into_iter()
            .enumerate()
            .map(|(i, n)| n.ok_or_else(|| format!("missing node {}", i)))
            .collect::<Result<_, _>>()?;

        let num_vars = nodes.iter().filter_map(|node| match node {
            VtreeNode::Leaf { var, .. } => Some(var.0),
            VtreeNode::Internal { .. } => None,
        }).max().unwrap_or(0);
        let root = VtreeIdx(last_id as u32);
        Self::from_nodes(nodes, root, num_vars).map_err(|e| match e {
            VtreeError::Invalid(msg) | VtreeError::Text(msg) => msg,
            other => other.to_string(),
        })
    }

    /// Serialize this vtree in the `.vtree` text format.
    ///
    /// Nodes appear bottom-up (children before parents), with 1-indexed
    /// variable ids.
    ///
    /// The id printed for a node is its position in [`Vtree::bottomup`], which
    /// the format requires to precede its parent's. On a tree that has been
    /// rotated that position is no longer the node's index, so a [`VtreeIdx`]
    /// does not survive the round trip; the tree does. Equal text means equal
    /// tree, but not conversely once a tree has been rotated — compare trees
    /// with [`Vtree::same_tree`].
    ///
    /// A region of a projection ([`VtreeNode::is_region`]) is written
    /// `R <id>`, a record [`Vtree::from_text`] refuses.
    pub fn to_text(&self) -> String {
        let mut out = format!("vtree {}\n", self.num_nodes());
        let mut digits = itoa::Buffer::new();
        let mut line = |record: &str, ids: &[u32]| {
            out.push_str(record);
            for &id in ids {
                out.push(' ');
                out.push_str(digits.format(id));
            }
            out.push('\n');
        };
        for (id, idx) in (0..).zip(self.bottomup()) {
            match *self.node(idx) {
                VtreeNode::Leaf { var: super::REGION_VAR, .. } => line("R", &[id]),
                VtreeNode::Leaf { var, .. } => line("L", &[id, var.0]),
                VtreeNode::Internal { left, right, .. } => {
                    line("I", &[id, self.topo_pos(left), self.topo_pos(right)]);
                }
            }
        }
        out
    }
}

/// The declared node count from the `vtree N` header line.
fn parse_header(header: &str) -> Result<usize, String> {
    let mut fields = header.split_whitespace();
    let (Some("vtree"), Some(count), None) = (fields.next(), fields.next(), fields.next()) else {
        return Err("expected a `vtree N` header".into());
    };
    let n = count.parse().map_err(|_| "invalid node count in header")?;
    if n == 0 {
        return Err("header declares 0 nodes; a vtree has at least one".to_string());
    }
    Ok(n)
}

/// Parse record syntax; `from_nodes` checks variables and child relationships.
fn parse_node(line: &str) -> Result<(usize, VtreeNode), String> {
    let mut fields = line.split_whitespace();
    let record = (fields.next(), fields.next(), fields.next(), fields.next(), fields.next());
    let (id, node) = match record {
        (Some("L"), Some(_), Some("0"), None, None) => return Err(format!("variable ids start at 1, found {line:?}")),
        (Some("L"), Some(id), Some(var), None, None) => (
            id, VtreeNode::Leaf { var: VarId(parse_number(var, "variable")?), parent: None },
        ),
        (Some("I"), Some(id), Some(left), Some(right), None) => (
            id, VtreeNode::Internal {
                left: VtreeIdx(parse_number(left, "left child")?),
                right: VtreeIdx(parse_number(right, "right child")?),
                parent: None,
            },
        ),
        _ => return Err(format!("expected `L <id> <var>` or `I <id> <left> <right>`, found {line:?}")),
    };
    Ok((parse_number(id, "node id")? as usize, node))
}

fn parse_number(token: &str, what: &str) -> Result<u32, String> {
    token.parse().map_err(|_| format!("invalid {what}: {token:?}"))
}

/// The `.vtree` text format, so `vtree.to_string()` writes it.
impl std::fmt::Display for Vtree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_text())
    }
}

/// The `.vtree` text format, so `text.parse::<Vtree>()` reads it.
impl std::str::FromStr for Vtree {
    type Err = VtreeError;

    fn from_str(s: &str) -> Result<Self, VtreeError> {
        Vtree::from_text(s)
    }
}
