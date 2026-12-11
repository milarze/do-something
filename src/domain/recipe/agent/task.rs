//! Recipe task state and tracker.
//!
//! Tracks scraping progress: pending / in-progress / completed / failed URLs
//! and scraped recipe count. The framework session holds this as an opaque
//! `DomainTask`; the framework runner polls [`TaskTracker::is_complete`] after
//! each tool batch. The recipe domain updates this state via its own tools and
//! via the methods here.
//!
//! > **Spec:** [`06-agent-runner.md`](../../../../specifications/06-agent-runner.md)
//! > — `domain/recipe/agent/task.rs`. The API takes `&self` with internal
//! > mutability so it is `Send + Sync` and shareable behind `Arc` between the
//! > runner and the recipe tools.

use std::collections::VecDeque;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::framework::agent::runner::TaskTracker;

/// A URL that failed processing, with its error.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FailedUrl {
    /// The URL that failed.
    pub url: String,
    /// Why it failed.
    pub error: String,
}

/// The recipe-scraping task state.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RecipeTaskState {
    /// The user's goal for this task.
    #[serde(default)]
    pub goal: String,
    /// Optional target recipe count.
    #[serde(default)]
    pub target_count: Option<u32>,
    /// URLs discovered but not yet started.
    #[serde(default)]
    pub pending_urls: VecDeque<String>,
    /// URLs currently being processed.
    #[serde(default)]
    pub in_progress_urls: Vec<String>,
    /// URLs successfully processed.
    #[serde(default)]
    pub completed_urls: Vec<String>,
    /// URLs that failed processing.
    #[serde(default)]
    pub failed_urls: Vec<FailedUrl>,
    /// IDs of recipes successfully scraped.
    #[serde(default)]
    pub scraped_recipe_ids: Vec<String>,
}

impl RecipeTaskState {
    /// Whether a URL is already tracked in any of the known sets.
    fn knows(&self, url: &str) -> bool {
        self.pending_urls.iter().any(|u| u == url)
            || self.in_progress_urls.iter().any(|u| u == url)
            || self.completed_urls.iter().any(|u| u == url)
            || self.failed_urls.iter().any(|f| f.url == url)
    }
}

/// Tracks recipe-scraping task state. `Send + Sync`; shareable behind `Arc`.
pub struct RecipeTaskTracker {
    state: Mutex<Option<RecipeTaskState>>,
}

impl RecipeTaskTracker {
    /// Create a tracker with no active task.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(None),
        }
    }

    /// Start a new task, replacing any existing one.
    pub fn start(&self, goal: impl Into<String>, target: Option<u32>) {
        let mut state = self.state.lock().unwrap();
        *state = Some(RecipeTaskState {
            goal: goal.into(),
            target_count: target,
            ..Default::default()
        });
    }

    /// Record newly discovered URLs, deduplicating against all known sets.
    pub fn add_urls(&self, urls: Vec<String>) {
        let mut state = self.state.lock().unwrap();
        let Some(s) = state.as_mut() else {
            return;
        };
        for url in urls {
            if !s.knows(&url) {
                s.pending_urls.push_back(url);
            }
        }
    }

    /// Mark a URL as in progress: move it from pending to in_progress.
    /// No-op if the URL is not pending.
    pub fn start_url(&self, url: &str) {
        let mut state = self.state.lock().unwrap();
        let Some(s) = state.as_mut() else {
            return;
        };
        if let Some(idx) = s.pending_urls.iter().position(|u| u == url) {
            s.pending_urls.remove(idx);
            s.in_progress_urls.push(url.to_string());
        }
    }

    /// Mark a URL as completed: remove from in_progress, add to completed,
    /// and record a scraped recipe id if given.
    pub fn complete_url(&self, url: &str, recipe_id: Option<String>) {
        let mut state = self.state.lock().unwrap();
        let Some(s) = state.as_mut() else {
            return;
        };
        s.in_progress_urls.retain(|u| u != url);
        if !s.completed_urls.iter().any(|u| u == url) {
            s.completed_urls.push(url.to_string());
        }
        if let Some(id) = recipe_id
            && !s.scraped_recipe_ids.contains(&id)
        {
            s.scraped_recipe_ids.push(id);
        }
    }

    /// Mark a URL as failed: remove from in_progress, add to failed_urls.
    pub fn fail_url(&self, url: &str, error: impl Into<String>) {
        let mut state = self.state.lock().unwrap();
        let Some(s) = state.as_mut() else {
            return;
        };
        s.in_progress_urls.retain(|u| u != url);
        if !s.failed_urls.iter().any(|f| f.url == url) {
            s.failed_urls.push(FailedUrl {
                url: url.to_string(),
                error: error.into(),
            });
        }
    }

    /// Whether the task is complete: a task is active and there is nothing
    /// left pending or in progress.
    pub fn is_complete(&self) -> bool {
        let state = self.state.lock().unwrap();
        match state.as_ref() {
            Some(s) => s.pending_urls.is_empty() && s.in_progress_urls.is_empty(),
            None => false,
        }
    }

    /// A human-readable progress summary, or `None` if no task is active.
    pub fn progress_message(&self) -> Option<String> {
        let state = self.state.lock().unwrap();
        let s = state.as_ref()?;
        let scraped = s.scraped_recipe_ids.len();
        let target = match s.target_count {
            Some(t) => format!("/{t}"),
            None => String::new(),
        };
        Some(format!(
            "Scraped {scraped}{target} recipes — {} done, {} in progress, {} pending, {} failed",
            s.completed_urls.len(),
            s.in_progress_urls.len(),
            s.pending_urls.len(),
            s.failed_urls.len(),
        ))
    }
}

impl Default for RecipeTaskTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskTracker for RecipeTaskTracker {
    fn is_complete(&self) -> bool {
        // Delegates to the inherent method (preferred over the trait method).
        RecipeTaskTracker::is_complete(self)
    }

    fn progress_message(&self) -> Option<String> {
        RecipeTaskTracker::progress_message(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn new_tracker_has_no_task() {
        let t = RecipeTaskTracker::new();
        assert!(!t.is_complete());
        assert_eq!(t.progress_message(), None);
    }

    #[test]
    fn start_with_no_urls_is_complete() {
        let t = RecipeTaskTracker::new();
        t.start("scrape dinner ideas", None);
        assert!(t.is_complete());
        let msg = t.progress_message().unwrap();
        assert!(msg.contains("Scraped 0 recipes"));
        assert!(msg.contains("0 done"));
    }

    #[test]
    fn add_urls_queues_pending_and_dedups() {
        let t = RecipeTaskTracker::new();
        t.start("g", None);
        t.add_urls(vec!["a".into(), "b".into(), "a".into()]);
        assert!(!t.is_complete());
        let msg = t.progress_message().unwrap();
        assert!(msg.contains("2 pending"));
        // Re-adding a known URL is a no-op.
        t.add_urls(vec!["a".into()]);
        assert!(msg.contains("2 pending"));
    }

    #[test]
    fn add_urls_before_start_is_noop() {
        let t = RecipeTaskTracker::new();
        t.add_urls(vec!["a".into()]);
        assert!(!t.is_complete());
        assert_eq!(t.progress_message(), None);
    }

    #[test]
    fn start_url_moves_pending_to_in_progress() {
        let t = RecipeTaskTracker::new();
        t.start("g", None);
        t.add_urls(vec!["a".into(), "b".into()]);
        t.start_url("a");
        let msg = t.progress_message().unwrap();
        assert!(msg.contains("1 pending"));
        assert!(msg.contains("1 in progress"));
    }

    #[test]
    fn start_url_unknown_is_noop() {
        let t = RecipeTaskTracker::new();
        t.start("g", None);
        t.add_urls(vec!["a".into()]);
        t.start_url("zzz");
        let msg = t.progress_message().unwrap();
        assert!(msg.contains("1 pending"));
        assert!(msg.contains("0 in progress"));
    }

    #[test]
    fn complete_url_records_recipe_id() {
        let t = RecipeTaskTracker::new();
        t.start("g", Some(2));
        t.add_urls(vec!["a".into()]);
        t.start_url("a");
        t.complete_url("a", Some("rc_1".into()));
        let msg = t.progress_message().unwrap();
        assert!(msg.contains("Scraped 1/2 recipes"));
        assert!(msg.contains("1 done"));
        assert!(t.is_complete());
    }

    #[test]
    fn complete_url_without_recipe_id_still_completes() {
        let t = RecipeTaskTracker::new();
        t.start("g", None);
        t.add_urls(vec!["a".into()]);
        t.start_url("a");
        t.complete_url("a", None);
        let msg = t.progress_message().unwrap();
        assert!(msg.contains("Scraped 0 recipes"));
        assert!(msg.contains("1 done"));
        assert!(t.is_complete());
    }

    #[test]
    fn fail_url_moves_to_failed() {
        let t = RecipeTaskTracker::new();
        t.start("g", None);
        t.add_urls(vec!["a".into()]);
        t.start_url("a");
        t.fail_url("a", "timeout");
        let msg = t.progress_message().unwrap();
        assert!(msg.contains("1 failed"));
        assert!(msg.contains("0 in progress"));
        assert!(t.is_complete()); // nothing pending/in-progress
    }

    #[test]
    fn full_lifecycle_incomplete_then_complete() {
        let t = RecipeTaskTracker::new();
        t.start("scrape 3 recipes", Some(3));
        t.add_urls(vec!["u1".into(), "u2".into(), "u3".into()]);
        assert!(!t.is_complete());
        t.start_url("u1");
        assert!(!t.is_complete());
        t.complete_url("u1", Some("r1".into()));
        assert!(!t.is_complete()); // u2, u3 still pending
        t.start_url("u2");
        t.fail_url("u2", "no_ingredients");
        assert!(!t.is_complete()); // u3 still pending
        t.start_url("u3");
        t.complete_url("u3", Some("r3".into()));
        assert!(t.is_complete());
        let msg = t.progress_message().unwrap();
        assert!(msg.contains("Scraped 2/3 recipes"));
        assert!(msg.contains("2 done"));
        assert!(msg.contains("1 failed"));
    }

    #[test]
    fn start_replaces_existing_task() {
        let t = RecipeTaskTracker::new();
        t.start("first", Some(5));
        t.add_urls(vec!["a".into()]);
        t.start_url("a");
        // Restart with a fresh task; prior state is discarded.
        t.start("second", None);
        let msg = t.progress_message().unwrap();
        assert!(msg.contains("Scraped 0 recipes"));
        assert!(msg.contains("0 pending"));
        assert!(t.is_complete());
    }

    #[test]
    fn complete_and_fail_before_start_are_noops() {
        let t = RecipeTaskTracker::new();
        t.complete_url("a", Some("r".into()));
        t.fail_url("a", "e");
        assert!(!t.is_complete());
        assert_eq!(t.progress_message(), None);
    }

    #[test]
    fn implements_framework_task_tracker_trait() {
        // The recipe tracker is usable as `Arc<dyn TaskTracker>` (the runner's
        // completion hook).
        let t: Arc<dyn TaskTracker> = Arc::new(RecipeTaskTracker::new());
        assert!(!t.is_complete());
        assert_eq!(t.progress_message(), None);
    }
}
