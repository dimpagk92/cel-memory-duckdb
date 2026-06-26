//! DuckDB embedded backend for [`cel_memory::MemoryProvider`].
//!
//! Phase 0–1 starter: open/migrate, write/get, hybrid vector + lexical
//! retrieval, session lifecycle, and stats. Summarization, aging, export,
//! and governance mutations return [`cel_memory::MemoryError::NotImplemented`]
//! until later phases — see the crate README.

mod error;
mod migrations;
mod provider;
mod util;

pub use error::DuckdbMemoryError;
pub use provider::DuckdbMemoryProvider;

pub use cel_memory::{Embedder, MockEmbedder};
