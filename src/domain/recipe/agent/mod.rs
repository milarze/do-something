//! Recipe domain agent layer.
//!
//! The domain half of spec 06: [`RecipePromptBuilder`] decides which knowledge
//! sections to inject, and [`RecipeTaskTracker`] tracks scraping progress. The
//! framework session holds the task state as an opaque `DomainTask`; the
//! framework runner polls the [`TaskTracker`] completion hook.

pub mod prompt;
pub mod task;

pub use prompt::RecipePromptBuilder;
pub use task::{FailedUrl, RecipeTaskState, RecipeTaskTracker};
