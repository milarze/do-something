//! Generic session state holding an opaque domain task.
//!
//! The framework session stores a domain task as an opaque `T` it never
//! inspects. [`SessionState<T>`] is [`Serialize`] + [`DeserializeOwned`] so it
//! can be persisted via [`SessionStore`](crate::framework::storage::SessionStore).
//!
//! > **Spec:** [`06-agent-runner.md`](../../../specifications/06-agent-runner.md)
//! > — `framework/agent/session.rs`. The id is a plain `String` so the framework
//! > has no ACP dependency; the ACP binding maps between `String` and the
//! > protocol's `SessionId`.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::framework::storage::session_store::HasSessionId;

/// A persisted agent session holding an opaque domain task.
///
/// `T` is the domain task state (e.g. `RecipeTaskState`); the framework treats
/// it as opaque beyond persistence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionState<T> {
    /// Session identifier (opaque to the framework).
    pub id: String,
    /// When the session was created.
    pub created_at: DateTime<Utc>,
    /// When the session was last updated.
    pub updated_at: DateTime<Utc>,
    /// Opaque domain task state.
    pub domain_task: T,
}

impl<T: Serialize + DeserializeOwned> SessionState<T> {
    /// Create a new session with the given id and domain task.
    pub fn new(id: impl Into<String>, domain_task: T) -> Self {
        let now = Utc::now();
        Self {
            id: id.into(),
            created_at: now,
            updated_at: now,
            domain_task,
        }
    }

    /// Mark the session as updated (e.g. after a prompt turn).
    pub fn touch(&mut self) {
        self.updated_at = Utc::now();
    }
}

impl<T: Serialize + DeserializeOwned> HasSessionId for SessionState<T> {
    fn session_id(&self) -> String {
        self.id.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::storage::SessionStore;
    use serde::{Deserialize, Serialize};
    use std::thread;
    use std::time::Duration;
    use tempfile::tempdir;

    #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
    struct ToyTask {
        goal: String,
        count: u32,
    }

    #[test]
    fn new_sets_equal_timestamps_and_fields() {
        let s = SessionState::new(
            "sess_1",
            ToyTask {
                goal: "g".into(),
                count: 3,
            },
        );
        assert_eq!(s.id, "sess_1");
        assert_eq!(
            s.domain_task,
            ToyTask {
                goal: "g".into(),
                count: 3
            }
        );
        assert_eq!(s.created_at, s.updated_at);
    }

    #[test]
    fn touch_advances_updated_at() {
        let mut s = SessionState::new(
            "sess_1",
            ToyTask {
                goal: "g".into(),
                count: 0,
            },
        );
        let before = s.updated_at;
        thread::sleep(Duration::from_millis(2));
        s.touch();
        assert!(s.updated_at > before);
        // created_at is unchanged.
        assert_eq!(s.created_at, before);
    }

    #[test]
    fn has_session_id_returns_id() {
        let s = SessionState::new(
            "sess_42",
            ToyTask {
                goal: "g".into(),
                count: 0,
            },
        );
        assert_eq!(s.session_id(), "sess_42");
    }

    #[test]
    fn serde_roundtrip_preserves_fields() {
        let s = SessionState::new(
            "sess_1",
            ToyTask {
                goal: "g".into(),
                count: 7,
            },
        );
        let json = serde_json::to_string(&s).unwrap();
        let back: SessionState<ToyTask> = serde_json::from_str(&json).unwrap();
        assert_eq!(back.id, "sess_1");
        assert_eq!(
            back.domain_task,
            ToyTask {
                goal: "g".into(),
                count: 7
            }
        );
    }

    #[test]
    fn session_store_roundtrip() {
        let dir = tempdir().unwrap();
        let store: SessionStore<SessionState<ToyTask>> =
            SessionStore::open(dir.path().to_path_buf()).unwrap();

        let state = SessionState::new(
            "sess_1",
            ToyTask {
                goal: "g".into(),
                count: 5,
            },
        );
        store.save(&state).unwrap();
        assert!(store.exists("sess_1").unwrap());

        let loaded = store.load("sess_1").unwrap().unwrap();
        assert_eq!(loaded.id, "sess_1");
        assert_eq!(
            loaded.domain_task,
            ToyTask {
                goal: "g".into(),
                count: 5
            }
        );

        store.delete("sess_1").unwrap();
        assert!(!store.exists("sess_1").unwrap());
    }

    #[test]
    fn session_store_latest_returns_most_recent() {
        let dir = tempdir().unwrap();
        let store: SessionStore<SessionState<ToyTask>> =
            SessionStore::open(dir.path().to_path_buf()).unwrap();

        store
            .save(&SessionState::new(
                "sess_a",
                ToyTask {
                    goal: "a".into(),
                    count: 0,
                },
            ))
            .unwrap();
        thread::sleep(Duration::from_millis(5));
        store
            .save(&SessionState::new(
                "sess_b",
                ToyTask {
                    goal: "b".into(),
                    count: 1,
                },
            ))
            .unwrap();

        let latest = store.latest().unwrap().unwrap();
        assert_eq!(latest.id, "sess_b");
    }
}
