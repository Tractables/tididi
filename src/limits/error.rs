//! Errors from checked diagram operations.

/// An invalid operation input or a resource refusal from a checked operation.
///
/// Resource failures are [`OverBudget`](Self::OverBudget),
/// [`OutputCap`](Self::OutputCap), and [`Stopped`](Self::Stopped);
/// [`IndexOverflow`](Self::IndexOverflow) looks like one and is not, since no
/// budget makes it succeed. The other variants identify incompatible operands
/// or invalid literals, variables and levels.
/// Even an engine with no limits installed can report `OverBudget` when a
/// buffer reservation fails.
///
/// Every operation tests the stop before it checks its inputs: with a stop
/// armed, it returns [`Stopped`](Self::Stopped) even for inputs it would
/// otherwise reject.
///
/// Recovery depends on how the operation takes its diagram. A consuming
/// operation such as [`and`](crate::and) drops its operands on
/// error; keep copies before the call if a retry needs them. A borrowed query
/// leaves its input unchanged. An in-place operation such as
/// [`Tdd::minimize`](crate::Tdd::minimize) or
/// [`Tdd::rotation_search`](crate::Tdd::rotation_search) documents which
/// completed edits remain after a refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum OperationError {
    /// A signed integer does not denote a literal; zero is invalid.
    InvalidLiteral(i32),
    /// A reservation failed or exceeded the byte budget.
    /// [`OperationMetrics::refused_reserve_bytes`](crate::limits::OperationMetrics::refused_reserve_bytes)
    /// distinguishes recorded allocator refusals from budget refusals. Raising
    /// the budget or splitting the work is what answers either; a structure too
    /// large to index is [`IndexOverflow`](Self::IndexOverflow) instead.
    OverBudget,
    /// An intermediate structure grew past what a 32-bit index can address.
    ///
    /// Not a resource condition: no budget makes it succeed, and retrying is
    /// pointless. Splitting the operation, or ordering the vtree so the level
    /// it happened at stays narrower, is what answers it.
    IndexOverflow,
    /// The operands are neither on one vtree nor on projections of one home
    /// vtree ([`Vtree::projection`](crate::Vtree::projection)).
    VtreeMismatch,
    /// A [`PairIndex`](crate::diagram::PairIndex) was built from another
    /// diagram than the operand it is read with, or from that diagram
    /// before it changed. Building the index again from the operand is
    /// what answers it.
    IndexMismatch,
    /// The operands use different literal weights or arithmetic, or mix weights with stored integer counts.
    IncompatibleWeights,
    /// A target level index is outside the operand's vtree.
    LevelNotInVtree(crate::vtree::VtreeIdx),
    /// The operation needs structure at a level that has already been summed out.
    MarginalLevel(crate::vtree::VtreeIdx),
    /// The operation reads nodes at a table level
    /// ([`TableRegions`](crate::limits::TableRegions)): of a borrowed
    /// operand, in a fold that keeps a column per level (the incremental
    /// counter, the level count readers, the evaluator), or through the
    /// public level readers ([`Tdd::level`](crate::Tdd::level) and its
    /// siblings);
    /// [`Engine::expand_tables`](crate::Engine::expand_tables) gives a
    /// diagram it takes.
    TableLevel(crate::vtree::VtreeIdx),
    /// Table levels are set on the engine
    /// ([`LimitConfig::with_table_regions`](crate::limits::LimitConfig::with_table_regions))
    /// and the reduced diagram has a summed-out level but is weighted or not
    /// on a counted home.
    TablesUnsupported,
    /// The function merge is on
    /// ([`LimitConfig::with_function_merge`](crate::limits::LimitConfig::with_function_merge))
    /// and a full reduction met a diagram with a summed-out level that is
    /// weighted or not on a counted home.
    FunctionMergeUnsupported,
    /// An operation that reads no coefficients met one at or above 2^31 on
    /// a counted diagram ([`Home::counted`](crate::vtree::Home::counted)),
    /// which it would have to write as that many copies of its pair.
    WideCoefficient,
    /// The sum ([`add`](crate::add)) of two diagrams with no summed-out level
    /// that share a model: the sum counts that model twice, and only a
    /// summed-out level holds a count above one.
    SharedModel,
    /// The installed deadline passed, or the installed stop callback decided that
    /// the operation should stop, at one of the operation's poll points.
    Stopped,
    /// The installed cap on produced output nodes tripped: a deliberate size
    /// cut, not an allocation failure. Conjunction, checked construction,
    /// structural projection, and care rebuilding check the cap against
    /// emitted nodes; compound operations propagate it.
    OutputCap,
    /// The operation names a variable the operand's vtree does not carry,
    /// or, on a projection, needs a value for a home variable the
    /// projection lacks that the column algebra does not give
    /// ([`ColumnAlgebra::free`](crate::diagram::ColumnAlgebra::free)).
    /// Validation timing is stated on the operation; a consumed operand is
    /// not returned on error.
    VariableNotInVtree(crate::vtree::VarId),
    /// An input cube or substitution map names the same source variable more than once.
    DuplicateVariable(crate::vtree::VarId),
    /// A variadic operation was given no operand, so the vtree of the result
    /// is unknown. The constants are built from a vtree instead.
    EmptyOperands,
    /// A packed row buffer is not a whole number of rows.
    RaggedRows {
        /// The words the buffer holds.
        words: usize,
        /// The words one row occupies.
        per_row: usize,
    },
    /// An option was left without the bound the operation needs, so the work
    /// it would do has no size limit.
    ///
    /// Not a resource condition: nothing about the machine makes it succeed.
    /// Setting the named option is what answers it.
    UnboundedSearch {
        /// The option that has no bound.
        option: &'static str,
        /// What needs it bounded.
        needed_by: &'static str,
    },
    /// An option was chosen that the operation cannot honor on these operands,
    /// so it would have had no effect.
    ///
    /// Not a resource condition. Choosing a setting the operands admit, or
    /// leaving the choice to the operation, is what answers it.
    InertOption {
        /// The option as chosen.
        option: &'static str,
        /// What honoring it needs.
        needs: &'static str,
    },
    /// A diagram assembled or reweighted for the operation failed the storage
    /// checks of [`TddBuilder::finish`](crate::diagram::TddBuilder::finish).
    /// `?` on a [`TddBuildError`](crate::diagram::TddBuildError) produces it,
    /// except that its `IncompatibleWeights` becomes
    /// [`IncompatibleWeights`](Self::IncompatibleWeights).
    InvalidDiagram(crate::diagram::TddBuildError),
    /// A column of [`Tdd::model_columns`](crate::Tdd::model_columns) or
    /// [`Tdd::from_columns`](crate::Tdd::from_columns) lists more variables
    /// than a code holds.
    ColumnTooWide {
        /// The column's position.
        column: usize,
        /// The variables it lists.
        bits: usize,
    },
    /// A reachable pair references a literal of a variable that
    /// [`Tdd::model_columns`](crate::Tdd::model_columns) does not list, so
    /// the rows could repeat. Quantify the variable out, or minimize a
    /// diagram that ignores it.
    UnlistedLiteral(crate::vtree::VarId),
    /// The columns of [`Tdd::from_columns`](crate::Tdd::from_columns) are
    /// not one per listed column, all of one length, or its marked rows
    /// hold a flag count other than that length.
    RaggedColumns {
        /// The column's position, or the column count for the flags.
        column: usize,
        /// The entries it holds.
        len: usize,
        /// The entries the first column holds.
        expected: usize,
    },
    /// A row that [`Tdd::from_columns`](crate::Tdd::from_columns) lists is
    /// past the columns' last row.
    RowOutOfRange {
        /// The listed row.
        row: usize,
        /// The rows the columns hold.
        rows: usize,
    },
    /// [`ModelCounter::count_table`](crate::query::ModelCounter::count_table)
    /// was given more variables than its table may list, one count for each
    /// of their assignments.
    TableTooWide {
        /// The variables listed.
        vars: usize,
    },
    /// The vtree is neither a home's root nor a projection of one
    /// ([`Home`](crate::vtree::Home)).
    NotOnHome,
}

impl std::fmt::Display for OperationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OperationError::InvalidLiteral(literal) => write!(f, "{literal} is not a literal; use a nonzero signed integer"),
            OperationError::VtreeMismatch => f.write_str("operands must share one vtree or one home vtree"),
            OperationError::IndexMismatch => f.write_str("the pair index was built from another diagram than its operand"),
            OperationError::IncompatibleWeights => f.write_str("operands require compatible literal weights and arithmetic; stored integer counts cannot be reweighted"),
            OperationError::LevelNotInVtree(level) => write!(f, "level {} is outside the vtree", level.idx()),
            OperationError::MarginalLevel(level) => write!(f, "operation requires structural data at marginal level {}", level.idx()),
            OperationError::TableLevel(level) => write!(f, "operation reads nodes at table level {}; expand the tables first", level.idx()),
            OperationError::TablesUnsupported => write!(f, "table levels need an unweighted diagram on a counted home"),
            OperationError::FunctionMergeUnsupported => f.write_str("the function merge (LimitConfig::with_function_merge) needs an unweighted diagram on a counted home"),
            OperationError::WideCoefficient => f.write_str("a coefficient of 2^31 or more meets an operation that writes coefficients as copies of their pairs"),
            OperationError::SharedModel => f.write_str("the operands share a model, whose count of two needs a summed-out level to hold it"),
            OperationError::OverBudget => f.write_str("memory allocation refused by the byte budget or the allocator"),
            OperationError::IndexOverflow => f.write_str("an intermediate structure outgrew the 32-bit index that addresses it"),
            OperationError::Stopped => f.write_str("operation stopped"),
            OperationError::OutputCap => f.write_str("output node cap exceeded"),
            OperationError::DuplicateVariable(var) => write!(f, "input names variable x{} twice", var.0),
            OperationError::EmptyOperands => write!(f, "a variadic operation needs at least one operand"),
            OperationError::RaggedRows { words, per_row } => {
                write!(f, "{words} words is not a whole number of {per_row}-word rows")
            }
            OperationError::UnboundedSearch { option, needed_by } => {
                write!(f, "{option} has no bound, which {needed_by} requires")
            }
            OperationError::InertOption { option, needs } => {
                write!(f, "{option} has no effect here; it needs {needs}")
            }
            OperationError::InvalidDiagram(source) => write!(f, "invalid diagram: {source}"),
            OperationError::VariableNotInVtree(var) => {
                write!(f, "variable x{} is not in the vtree", var.0)
            }
            OperationError::ColumnTooWide { column, bits } => {
                write!(f, "column {column} lists {bits} variables, past the {} a code holds", crate::query::MAX_COLUMN_BITS)
            }
            OperationError::UnlistedLiteral(var) => {
                write!(f, "the diagram references a literal of x{}, which no column lists", var.0)
            }
            OperationError::RaggedColumns { column, len, expected } => {
                write!(f, "column {column} holds {len} entries where the first holds {expected}")
            }
            OperationError::RowOutOfRange { row, rows } => write!(f, "row {row} is past the {rows} rows the columns hold"),
            OperationError::TableTooWide { vars } => {
                write!(f, "a count table over {vars} variables is past the {} it may list", crate::query::MAX_COUNT_TABLE_VARS)
            }
            OperationError::NotOnHome => f.write_str("the vtree is neither a home's root nor a projection of one"),
        }
    }
}

impl std::error::Error for OperationError {
    /// The storage check that [`InvalidDiagram`](OperationError::InvalidDiagram)
    /// wraps. The other variants carry no inner error.
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            OperationError::InvalidDiagram(source) => Some(source),
            _ => None,
        }
    }
}

/// Typed literals convert infallibly at the same boundary as checked integer inputs.
impl From<std::convert::Infallible> for OperationError {
    fn from(never: std::convert::Infallible) -> Self { match never {} }
}

/// Storage checks fail at the same boundary as invalid operation inputs.
impl From<crate::diagram::TddBuildError> for OperationError {
    fn from(source: crate::diagram::TddBuildError) -> Self {
        match source {
            crate::diagram::TddBuildError::IncompatibleWeights => OperationError::IncompatibleWeights,
            crate::diagram::TddBuildError::OverBudget => OperationError::OverBudget,
            other => OperationError::InvalidDiagram(other),
        }
    }
}
