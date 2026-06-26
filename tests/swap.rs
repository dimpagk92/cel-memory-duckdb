//! Crate-level conformance test: `DuckdbMemoryProvider` through `MemoryProvider`.

use std::sync::Arc;

use cel_memory::{
    assert_retrieve_finds_written, assert_session_lifecycle, assert_write_get_stats, MemoryProvider,
};
use cel_memory_duckdb::{DuckdbMemoryProvider, MockEmbedder};

#[tokio::test]
async fn duckdb_provider_works_through_locked_trait() {
    let embedder = Arc::new(MockEmbedder::new());
    let provider = DuckdbMemoryProvider::open_in_memory(embedder)
        .await
        .expect("open in-memory duckdb");

    let memory: Arc<dyn MemoryProvider> = Arc::new(provider);

    let (_chunk, stats) = assert_write_get_stats(memory.clone(), "user asked about the Q4 report")
        .await
        .unwrap();
    assert_eq!(stats.total_chunks, 1);
    assert_eq!(stats.embedding_model.as_deref(), Some("mock-384"));

    assert_retrieve_finds_written(memory.clone(), "Q4 revenue forecast")
        .await
        .unwrap();
    assert_session_lifecycle(memory).await.unwrap();
}
