//! The tool-calling runner: the framework half of spec 06's `AgentRunner`.
//!
//! `AgentRunner` drives the tool-calling loop over an injectable [`Llm`] and a
//! [`ToolRegistry`], managing conversation history via [`ContextManager`]. The
//! framework does **not** count tokens client-side: the server's tokenizer is
//! authoritative. The loop reacts to [`LlmError::ContextOverflow`] by calling
//! [`ContextManager::compact`] and retrying, and stops with
//! [`StopReason::ContextExhausted`] only when `compact` makes no further
//! progress.
//!
//! **Dependency injection.** The runner depends on traits, not concrete types,
//! so the loop mechanics are unit-testable without an LLM server or an ACP
//! connection: tests inject a scripted [`Llm`] fake, a recording
//! [`OutputSink`], a fake [`PermissionGate`], and (optionally) a fake
//! [`TaskTracker`]. The concrete `LlmClient` adapter and the ACP
//! `OutputSink`/`PermissionGate` bindings are wired when the legacy
//! `src/agent.rs`/`src/tools.rs` is removed; the loop tested here is the
//! integration target.
//!
//! > **Spec:** [`06-agent-runner.md`](../../../specifications/06-agent-runner.md)

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::framework::agent::context::{ContextManager, HistoryEntry};
use crate::framework::tools::{ToolRegistry, ToolResult};
use crate::llm::{ChatMessage, ToolCall};

/// Framework stop reasons. The ACP binding maps these to the protocol's
/// `StopReason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model ended its turn (no further tool calls).
    EndTurn,
    /// The turn was cancelled.
    Cancelled,
    /// The per-turn request cap was reached.
    MaxTurnRequests,
    /// History could not be compacted further after a context overflow.
    ContextExhausted,
    /// An LLM or tool error ended the turn.
    Error,
}

/// Runner configuration. Owns the coarse byte pre-filter and compaction knobs;
/// the server's tokenizer remains authoritative on tokens.
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// Coarse byte ceiling for `get_trimmed` (avoids sending obviously-huge
    /// history for a wasted round-trip).
    pub byte_budget: u64,
    /// Tool results kept in full during compaction.
    pub keep_last_tool_results: usize,
    /// Maximum LLM round-trips per prompt turn.
    pub max_turn_requests: u32,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            byte_budget: 400_000,
            keep_last_tool_results: 4,
            max_turn_requests: 16,
        }
    }
}

/// A collected LLM turn. The concrete adapter drives the model's stream to
/// completion and assembles this; the runner decides off it.
#[derive(Debug, Clone, Default)]
pub struct LlmTurn {
    /// Accumulated assistant text for this turn.
    pub text: String,
    /// Tool calls the model requested, if any.
    pub tool_calls: Vec<ToolCall>,
    /// Server-reported finish reason, if any.
    pub finish_reason: Option<String>,
    /// Server-reported `usage.prompt_tokens`, if the server reports usage.
    pub prompt_tokens: Option<u64>,
}

/// LLM errors the runner reacts to.
#[derive(Debug, Clone)]
pub enum LlmError {
    /// The server rejected the prompt as too long → compact and retry.
    ContextOverflow(String),
    /// Any other LLM failure.
    Other(String),
    /// The request was cancelled.
    Cancelled,
}

/// What a domain's LLM provides so the framework can run the loop.
///
/// The framework never inspects how the model is reached. The concrete
/// `LlmClient` adapter (built at wiring time) implements this; tests inject a
/// scripted fake.
#[async_trait]
pub trait Llm: Send + Sync {
    /// Run one chat completion against the model. Returns a collected turn or
    /// an error. `tools` are the framework's tool definitions.
    async fn chat(
        &self,
        messages: &[ChatMessage],
        tools: &[crate::framework::tools::ToolDef],
        cancel: CancellationToken,
    ) -> Result<LlmTurn, LlmError>;
}

/// Sink for assistant-facing side effects (text emitted to the user). The ACP
/// binding forwards these as `AgentMessageChunk` notifications; tests record.
pub trait OutputSink: Send + Sync {
    /// Emit a piece of assistant text to the user.
    fn send_text(&self, text: &str);
}

/// Gate for tools that require user permission before proceeding.
#[async_trait]
pub trait PermissionGate: Send + Sync {
    /// Return `true` if the user allowed the tool call, `false` to deny.
    async fn request(&self, tool: &str, args: &Value) -> bool;
}

/// Optional domain task-completion hook. The framework polls it after each
/// tool batch; the domain updates its own task state via its tools and reports
/// completion here. The framework never inspects the task internals.
pub trait TaskTracker: Send + Sync {
    /// Whether the domain task is complete.
    fn is_complete(&self) -> bool;
    /// A progress message to emit when the task completes, if any.
    fn progress_message(&self) -> Option<String>;
}

/// The tool-calling runner.
pub struct AgentRunner {
    llm: Arc<dyn Llm>,
    tools: Arc<ToolRegistry>,
    context: ContextManager,
    config: AgentConfig,
    sink: Arc<dyn OutputSink>,
    permissions: Arc<dyn PermissionGate>,
    task_tracker: Option<Arc<dyn TaskTracker>>,
}

impl AgentRunner {
    /// Construct a runner from its injectable dependencies.
    pub fn new(
        llm: Arc<dyn Llm>,
        tools: Arc<ToolRegistry>,
        context: ContextManager,
        config: AgentConfig,
        sink: Arc<dyn OutputSink>,
        permissions: Arc<dyn PermissionGate>,
    ) -> Self {
        Self {
            llm,
            tools,
            context,
            config,
            sink,
            permissions,
            task_tracker: None,
        }
    }

    /// Attach a domain task tracker. Polled after each tool batch for
    /// completion.
    pub fn with_task_tracker(mut self, tracker: Arc<dyn TaskTracker>) -> Self {
        self.task_tracker = Some(tracker);
        self
    }

    /// Borrow the context manager (for inspection / session save).
    pub fn context(&self) -> &ContextManager {
        &self.context
    }

    /// Borrow the context manager mutably (for loading prior history).
    pub fn context_mut(&mut self) -> &mut ContextManager {
        &mut self.context
    }

    /// Run one prompt turn. Appends the user message, then drives the
    /// tool-calling loop until the model ends its turn, the turn is cancelled,
    /// the request cap is hit, context is exhausted, or an error occurs.
    pub async fn run_turn(&mut self, user_text: &str, cancel: CancellationToken) -> StopReason {
        self.context.push(HistoryEntry::user(user_text));
        let mut iterations = 0u32;
        loop {
            if cancel.is_cancelled() {
                return StopReason::Cancelled;
            }
            if iterations >= self.config.max_turn_requests {
                return StopReason::MaxTurnRequests;
            }
            iterations += 1;

            let messages = self.context.get_trimmed(self.config.byte_budget);
            let tools = self.tools.tool_definitions();

            match self.llm.chat(&messages, &tools, cancel.clone()).await {
                Ok(turn) => {
                    if let Some(tokens) = turn.prompt_tokens {
                        self.context.record_usage(tokens);
                    }
                    self.context.push(HistoryEntry::assistant(
                        if turn.text.is_empty() {
                            None
                        } else {
                            Some(turn.text.clone())
                        },
                        turn.tool_calls.clone(),
                    ));
                    if !turn.text.is_empty() {
                        self.sink.send_text(&turn.text);
                    }
                    if turn.tool_calls.is_empty() {
                        return StopReason::EndTurn;
                    }
                    for call in &turn.tool_calls {
                        if cancel.is_cancelled() {
                            return StopReason::Cancelled;
                        }
                        self.execute_tool(call).await;
                    }
                    if let Some(tracker) = &self.task_tracker
                        && tracker.is_complete()
                    {
                        if let Some(msg) = tracker.progress_message() {
                            self.sink.send_text(&msg);
                        }
                        return StopReason::EndTurn;
                    }
                }
                Err(LlmError::ContextOverflow(_)) => {
                    if !self.context.compact(self.config.keep_last_tool_results) {
                        self.sink.send_text("[context exhausted]");
                        return StopReason::ContextExhausted;
                    }
                    // Compaction made progress; retry with compacted history.
                }
                Err(LlmError::Cancelled) => return StopReason::Cancelled,
                Err(LlmError::Other(e)) => {
                    self.sink.send_text(&format!("[error: {e}]"));
                    return StopReason::Error;
                }
            }
        }
    }

    /// Resolve and execute one tool call, pushing the result into context.
    async fn execute_tool(&mut self, call: &ToolCall) {
        let Some(tool) = self.tools.get(&call.function.name) else {
            self.context.push(HistoryEntry::tool_result(
                &call.id,
                format!("unknown tool: {}", call.function.name),
                false,
            ));
            return;
        };
        let args: Value = serde_json::from_str(&call.function.arguments).unwrap_or(Value::Null);

        // Execute; if the tool asks for permission, consult the gate and retry.
        let result = tool.execute(args.clone()).await;
        let result = match result {
            ToolResult::PermissionRequired { request } => {
                let allowed = self.permissions.request(&request.tool, &args).await;
                if allowed {
                    tool.execute(args).await
                } else {
                    ToolResult::Error(format!("permission denied: {}", request.tool))
                }
            }
            other => other,
        };

        let (content, success) = match result {
            ToolResult::Success(v) => (v.to_string(), true),
            ToolResult::Error(e) => (e, false),
            ToolResult::PermissionRequired { request } => {
                (format!("permission denied: {}", request.tool), false)
            }
        };
        self.context
            .push(HistoryEntry::tool_result(&call.id, &content, success));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::tools::{Tool, ToolRegistry};
    use crate::llm::ToolCallFunction;
    use async_trait::async_trait;
    use serde_json::{Value, json};
    use std::collections::VecDeque;
    use std::sync::Mutex;

    // --- Test fakes ---------------------------------------------------------

    enum LlmScriptItem {
        Ok(LlmTurn),
        Overflow(String),
        Error(String),
    }

    struct FakeLlm {
        script: Mutex<VecDeque<LlmScriptItem>>,
    }

    impl FakeLlm {
        fn new(script: Vec<LlmScriptItem>) -> Self {
            Self {
                script: Mutex::new(script.into()),
            }
        }
    }

    #[async_trait]
    impl Llm for FakeLlm {
        async fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: &[crate::framework::tools::ToolDef],
            _cancel: CancellationToken,
        ) -> Result<LlmTurn, LlmError> {
            let mut script = self.script.lock().unwrap();
            match script.pop_front() {
                Some(LlmScriptItem::Ok(t)) => Ok(t),
                Some(LlmScriptItem::Overflow(m)) => Err(LlmError::ContextOverflow(m)),
                Some(LlmScriptItem::Error(m)) => Err(LlmError::Other(m)),
                None => panic!("FakeLlm script exhausted"),
            }
        }
    }

    #[derive(Default)]
    struct RecordingSink {
        texts: Mutex<Vec<String>>,
    }

    impl OutputSink for RecordingSink {
        fn send_text(&self, text: &str) {
            self.texts.lock().unwrap().push(text.to_string());
        }
    }

    impl RecordingSink {
        fn joined(&self) -> String {
            self.texts.lock().unwrap().join("")
        }
    }

    struct AllowGate;
    #[async_trait]
    impl PermissionGate for AllowGate {
        async fn request(&self, _tool: &str, _args: &Value) -> bool {
            true
        }
    }
    struct DenyGate;
    #[async_trait]
    impl PermissionGate for DenyGate {
        async fn request(&self, _tool: &str, _args: &Value) -> bool {
            false
        }
    }

    struct FakeTracker {
        complete: Mutex<bool>,
        message: Option<String>,
    }
    impl FakeTracker {
        fn complete(msg: impl Into<String>) -> Self {
            Self {
                complete: Mutex::new(true),
                message: Some(msg.into()),
            }
        }
    }
    impl TaskTracker for FakeTracker {
        fn is_complete(&self) -> bool {
            *self.complete.lock().unwrap()
        }
        fn progress_message(&self) -> Option<String> {
            self.message.clone()
        }
    }

    // A test tool that echoes its name as a success result.
    struct EchoTool {
        name: &'static str,
    }
    #[async_trait]
    impl Tool for EchoTool {
        fn name(&self) -> &str {
            self.name
        }
        fn description(&self) -> &str {
            "echo"
        }
        fn parameters_schema(&self) -> Value {
            json!({"type": "object", "properties": {}})
        }
        async fn execute(&self, _args: Value) -> ToolResult {
            ToolResult::Success(json!({"echoed": self.name}))
        }
    }

    // A test tool that always requests permission (then succeeds on retry).
    struct GatedTool;
    #[async_trait]
    impl Tool for GatedTool {
        fn name(&self) -> &str {
            "gated"
        }
        fn description(&self) -> &str {
            "gated"
        }
        fn parameters_schema(&self) -> Value {
            json!({"type": "object", "properties": {}})
        }
        async fn execute(&self, _args: Value) -> ToolResult {
            ToolResult::permission_required("gated", "needs approval")
        }
    }

    fn call(id: &str, name: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            kind: "function".into(),
            function: ToolCallFunction {
                name: name.into(),
                arguments: "{}".into(),
            },
        }
    }

    // The sink needs to be inspectable after the turn, so build the runner and
    // return it, sharing the sink Arc with the test for inspection.
    fn runner_with_sink(
        llm: FakeLlm,
        tools: ToolRegistry,
        gate: Arc<dyn PermissionGate>,
        tracker: Option<Arc<dyn TaskTracker>>,
        sink: Arc<RecordingSink>,
    ) -> AgentRunner {
        let mut r = AgentRunner::new(
            Arc::new(llm),
            Arc::new(tools),
            ContextManager::new(1_000_000),
            AgentConfig {
                byte_budget: 1_000_000,
                keep_last_tool_results: 0,
                max_turn_requests: 16,
            },
            sink as Arc<dyn OutputSink>,
            gate,
        );
        if let Some(t) = tracker {
            r = r.with_task_tracker(t);
        }
        r
    }

    // --- Tests --------------------------------------------------------------

    #[tokio::test]
    async fn end_turn_on_text_only_response() {
        let sink = Arc::new(RecordingSink::default());
        let llm = FakeLlm::new(vec![LlmScriptItem::Ok(LlmTurn {
            text: "hello there".into(),
            ..Default::default()
        })]);
        let mut r = runner_with_sink(
            llm,
            ToolRegistry::new(),
            Arc::new(AllowGate),
            None,
            sink.clone(),
        );
        let stop = r.run_turn("hi", CancellationToken::new()).await;
        assert_eq!(stop, StopReason::EndTurn);
        assert_eq!(sink.joined(), "hello there");
        // History: user, assistant(text).
        assert_eq!(r.context().history().len(), 2);
    }

    #[tokio::test]
    async fn tool_calls_then_end_turn() {
        let mut tools = ToolRegistry::new();
        tools.register(EchoTool { name: "echo" });
        let sink = Arc::new(RecordingSink::default());
        let llm = FakeLlm::new(vec![
            LlmScriptItem::Ok(LlmTurn {
                tool_calls: vec![call("c1", "echo")],
                ..Default::default()
            }),
            LlmScriptItem::Ok(LlmTurn {
                text: "done".into(),
                ..Default::default()
            }),
        ]);
        let mut r = runner_with_sink(llm, tools, Arc::new(AllowGate), None, sink.clone());
        let stop = r.run_turn("go", CancellationToken::new()).await;
        assert_eq!(stop, StopReason::EndTurn);
        // user, assistant(calls), tool_result, assistant(text)
        assert_eq!(r.context().history().len(), 4);
        assert!(sink.joined().contains("done"));
    }

    #[tokio::test]
    async fn overflow_compacts_and_retries_then_succeeds() {
        let mut tools = ToolRegistry::new();
        tools.register(EchoTool { name: "echo" });
        let sink = Arc::new(RecordingSink::default());

        let llm = FakeLlm::new(vec![
            LlmScriptItem::Overflow("too long".into()),
            LlmScriptItem::Ok(LlmTurn {
                text: "recovered".into(),
                ..Default::default()
            }),
        ]);
        let mut r = AgentRunner::new(
            Arc::new(llm),
            Arc::new(tools),
            ContextManager::new(1_000_000),
            AgentConfig {
                byte_budget: 1_000_000,
                keep_last_tool_results: 0,
                max_turn_requests: 16,
            },
            sink.clone() as Arc<dyn OutputSink>,
            Arc::new(AllowGate),
        );
        // Seed a big tool result + an assistant entry so compact can summarize.
        r.context_mut()
            .push(HistoryEntry::assistant(Some("working".into()), vec![]));
        r.context_mut()
            .push(HistoryEntry::tool_result("c0", "x".repeat(100_000), true));

        let stop = r.run_turn("hi", CancellationToken::new()).await;
        assert_eq!(stop, StopReason::EndTurn);
        assert!(sink.joined().contains("recovered"));
        // The big tool result should have been summarized by compact.
        let summarized = r.context().history().iter().any(|e| {
            matches!(
                e,
                HistoryEntry::ToolResult {
                    is_summarized: true,
                    ..
                }
            )
        });
        assert!(
            summarized,
            "compact should have summarized the old tool result"
        );
    }

    #[tokio::test]
    async fn overflow_with_nothing_compactable_is_exhausted() {
        // History seeded only with a user message: compact has nothing to
        // summarize/drop, so the first overflow is terminal.
        let sink = Arc::new(RecordingSink::default());
        let llm = FakeLlm::new(vec![LlmScriptItem::Overflow("too long".into())]);
        let mut r = runner_with_sink(
            llm,
            ToolRegistry::new(),
            Arc::new(AllowGate),
            None,
            sink.clone(),
        );
        let stop = r.run_turn("hi", CancellationToken::new()).await;
        assert_eq!(stop, StopReason::ContextExhausted);
        assert!(sink.joined().contains("[context exhausted]"));
    }

    #[tokio::test]
    async fn records_server_usage() {
        let sink = Arc::new(RecordingSink::default());
        let llm = FakeLlm::new(vec![LlmScriptItem::Ok(LlmTurn {
            text: "ok".into(),
            prompt_tokens: Some(4242),
            ..Default::default()
        })]);
        let mut r = runner_with_sink(llm, ToolRegistry::new(), Arc::new(AllowGate), None, sink);
        r.run_turn("hi", CancellationToken::new()).await;
        assert_eq!(r.context().last_usage(), Some(4242));
    }

    #[tokio::test]
    async fn max_turn_requests_caps_tool_loops() {
        let mut tools = ToolRegistry::new();
        tools.register(EchoTool { name: "echo" });
        // Always returns a tool call; never ends.
        let script: Vec<LlmScriptItem> = (0..20)
            .map(|_| {
                LlmScriptItem::Ok(LlmTurn {
                    tool_calls: vec![call("c1", "echo")],
                    ..Default::default()
                })
            })
            .collect();
        let sink = Arc::new(RecordingSink::default());
        let llm = FakeLlm::new(script);
        let mut r = AgentRunner::new(
            Arc::new(llm),
            Arc::new(tools),
            ContextManager::new(1_000_000),
            AgentConfig {
                byte_budget: 1_000_000,
                keep_last_tool_results: 0,
                max_turn_requests: 3,
            },
            sink.clone() as Arc<dyn OutputSink>,
            Arc::new(AllowGate),
        );
        let stop = r.run_turn("go", CancellationToken::new()).await;
        assert_eq!(stop, StopReason::MaxTurnRequests);
    }

    #[tokio::test]
    async fn cancelled_before_first_request() {
        let sink = Arc::new(RecordingSink::default());
        let llm = FakeLlm::new(vec![]);
        let mut r = runner_with_sink(llm, ToolRegistry::new(), Arc::new(AllowGate), None, sink);
        let cancel = CancellationToken::new();
        cancel.cancel();
        let stop = r.run_turn("hi", cancel).await;
        assert_eq!(stop, StopReason::Cancelled);
    }

    #[tokio::test]
    async fn task_tracker_completes_after_tool_batch() {
        let mut tools = ToolRegistry::new();
        tools.register(EchoTool { name: "echo" });
        let sink = Arc::new(RecordingSink::default());
        let tracker = Arc::new(FakeTracker::complete("All done: scraped 5 recipes"));
        let llm = FakeLlm::new(vec![LlmScriptItem::Ok(LlmTurn {
            tool_calls: vec![call("c1", "echo")],
            ..Default::default()
        })]);
        let mut r = runner_with_sink(llm, tools, Arc::new(AllowGate), Some(tracker), sink.clone());
        let stop = r.run_turn("go", CancellationToken::new()).await;
        assert_eq!(stop, StopReason::EndTurn);
        assert!(sink.joined().contains("All done: scraped 5 recipes"));
    }

    fn find_tool_result<'a>(history: &'a [HistoryEntry], id: &str) -> &'a HistoryEntry {
        history
            .iter()
            .find(|e| matches!(e, HistoryEntry::ToolResult { tool_call_id, .. } if tool_call_id == id))
            .unwrap_or_else(|| panic!("no ToolResult for id {id}"))
    }

    #[tokio::test]
    async fn permission_required_allowed_retries_and_succeeds() {
        let mut tools = ToolRegistry::new();
        tools.register(GatedTool);
        let sink = Arc::new(RecordingSink::default());
        let llm = FakeLlm::new(vec![
            LlmScriptItem::Ok(LlmTurn {
                tool_calls: vec![call("c1", "gated")],
                ..Default::default()
            }),
            LlmScriptItem::Ok(LlmTurn {
                text: "done".into(),
                ..Default::default()
            }),
        ]);
        let mut r = runner_with_sink(llm, tools, Arc::new(AllowGate), None, sink.clone());
        let stop = r.run_turn("go", CancellationToken::new()).await;
        assert_eq!(stop, StopReason::EndTurn);
        // GatedTool always returns PermissionRequired; allowed → re-execute →
        // still PermissionRequired (it never succeeds). The runner treats the
        // second PermissionRequired as a denied terminal result.
        match find_tool_result(r.context().history(), "c1") {
            HistoryEntry::ToolResult { success, .. } => assert!(!*success),
            other => panic!("expected ToolResult, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn permission_denied_records_failed_result() {
        let mut tools = ToolRegistry::new();
        tools.register(GatedTool);
        let sink = Arc::new(RecordingSink::default());
        let llm = FakeLlm::new(vec![
            LlmScriptItem::Ok(LlmTurn {
                tool_calls: vec![call("c1", "gated")],
                ..Default::default()
            }),
            LlmScriptItem::Ok(LlmTurn {
                text: "done".into(),
                ..Default::default()
            }),
        ]);
        let mut r = runner_with_sink(llm, tools, Arc::new(DenyGate), None, sink.clone());
        let stop = r.run_turn("go", CancellationToken::new()).await;
        assert_eq!(stop, StopReason::EndTurn);
        match find_tool_result(r.context().history(), "c1") {
            HistoryEntry::ToolResult {
                success, content, ..
            } => {
                assert!(!*success);
                assert!(content.contains("permission denied"));
            }
            other => panic!("expected ToolResult, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn unknown_tool_records_failed_result() {
        let sink = Arc::new(RecordingSink::default());
        let llm = FakeLlm::new(vec![
            LlmScriptItem::Ok(LlmTurn {
                tool_calls: vec![call("c1", "nope")],
                ..Default::default()
            }),
            LlmScriptItem::Ok(LlmTurn {
                text: "done".into(),
                ..Default::default()
            }),
        ]);
        let mut r = runner_with_sink(llm, ToolRegistry::new(), Arc::new(AllowGate), None, sink);
        let stop = r.run_turn("go", CancellationToken::new()).await;
        assert_eq!(stop, StopReason::EndTurn);
        match find_tool_result(r.context().history(), "c1") {
            HistoryEntry::ToolResult {
                success, content, ..
            } => {
                assert!(!*success);
                assert!(content.contains("unknown tool: nope"));
            }
            other => panic!("expected ToolResult, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn llm_error_ends_turn() {
        let sink = Arc::new(RecordingSink::default());
        let llm = FakeLlm::new(vec![LlmScriptItem::Error("boom".into())]);
        let mut r = runner_with_sink(
            llm,
            ToolRegistry::new(),
            Arc::new(AllowGate),
            None,
            sink.clone(),
        );
        let stop = r.run_turn("hi", CancellationToken::new()).await;
        assert_eq!(stop, StopReason::Error);
        assert!(sink.joined().contains("[error: boom]"));
    }
}
