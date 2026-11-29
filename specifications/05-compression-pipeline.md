# Compression Pipeline

> **Placement**: This layer spans the framework/domain boundary and is the most
> important boundary in the system (see [`00-architecture.md`](./00-architecture.md)).
> - **Framework** (`framework/learning/`): the `LearningDomain` and `DomainStats`
>   traits, `CompressionRunner<D>` (loop orchestration), scheduler (`should_run`),
>   `CompressionConfig` / `CompressionStats`, and confidence utilities
>   (`wilson_score`, `sample_confidence`). The framework never inspects domain
>   signal/pattern/stats internals.
> - **Domain** (`domain/recipe/learning/`): `RecipeLearningDomain` implements
>   `LearningDomain` and owns `aggregate`, `extract_patterns` (including the
>   recipe-specific `infer_action`), and `update_knowledge`.

## Code Style & Guidelines

1. **Test coverage**: Every public function must have test coverage
2. **Unit tests**: Prefer unit tests over integration tests. Use mocks/fakes for dependencies
3. **Dependency injection**: Accept traits as parameters, not concrete types
4. **Relevant tests**: Test behavior and edge cases, not just line coverage. Test each branch
5. **Linting**: Run `cargo clippy --all-targets --all-features -- -D warnings` before committing

## Overview

The compression pipeline distills many noisy signals into reliable knowledge. It
runs a four-stage loop — aggregate, extract patterns, update knowledge, prune —
where the loop mechanics are generic and the three domain stages are
recipe-specific.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                      COMPRESSION RUNNER <D>                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐           │
│   │  AGGREGATE   │    │   EXTRACT    │    │    UPDATE    │           │
│   │  (domain)    │ →  │  PATTERNS    │ →  │  KNOWLEDGE   │           │
│   │              │    │  (domain)    │    │  (domain)    │           │
│   │  signals →   │    │              │    │              │           │
│   │  stats       │    │ patterns     │    │ configs      │           │
│   └──────────────┘    └──────────────┘    └──────────────┘           │
│          │                  │                    │                  │
│          └──────────────────┴────────────────────┘                  │
│                            ↓                                         │
│                    ┌──────────────┐                                 │
│                    │    PRUNE     │  (framework)                    │
│                    │   old data   │                                 │
│                    └──────────────┘                                 │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

The runner drives the loop, scheduling, pruning, checkpointing, and stats. The
domain owns what signals mean, what patterns look like, and how knowledge
updates.

## Framework Components

### `framework/learning/domain.rs`

The contracts a domain implements so the framework can run the loop.

```rust
/// A domain's aggregated statistics (opaque to the framework beyond its count).
pub trait DomainStats {
    fn total_count(&self) -> u64;
}

/// What a domain provides so the framework can run the learning loop.
/// The framework never inspects Signal / Pattern / Stats internals.
pub trait LearningDomain: Send + Sync {
    type Signal: Serialize + DeserializeOwned + Clone + Send + Sync;
    type Pattern: Serialize + DeserializeOwned + Clone + Send + Sync;
    type Stats: DomainStats;

    fn aggregate(&self, signals: &[Self::Signal]) -> Self::Stats;
    fn extract_patterns(&self, stats: &Self::Stats) -> Vec<Self::Pattern>;
    fn update_knowledge(&self, patterns: &[Self::Pattern]) -> u64;
}
```

### `framework/learning/stats.rs`

Configuration and result types.

```rust
#[derive(Clone)]
pub struct CompressionConfig {
    /// Minimum signals required before extraction
    pub min_sample_size: u64,

    /// Confidence threshold for pattern persistence
    pub confidence_threshold: f64,

    /// Days of signals to process
    pub lookback_days: u32,

    /// Retention period for processed signals
    pub retention_days: u32,

    /// Minimum success rate to recommend a method
    pub min_success_rate: f64,
}

impl Default for CompressionConfig {
    fn default() -> Self {
        Self {
            min_sample_size: 10,
            confidence_threshold: 0.7,
            lookback_days: 7,
            retention_days: 30,
            min_success_rate: 0.8,
        }
    }
}

pub struct CompressionStats {
    pub signals_processed: u64,
    pub patterns_extracted: usize,
    pub configs_updated: u64,
    pub signals_pruned: u64,
    pub time_ms: u64,
    pub completed_at: DateTime<Utc>,
}
```

### `framework/learning/runner.rs`

Generic compression loop.

```rust
pub struct CompressionRunner<D: LearningDomain> {
    domain: Arc<D>,
    signal_log: Arc<DailyLog<D::Signal>>,
    config: CompressionConfig,
    checkpoint: CheckpointStore,
}

impl<D: LearningDomain> CompressionRunner<D> {
    pub fn new(
        domain: Arc<D>,
        signal_log: Arc<DailyLog<D::Signal>>,
        config: CompressionConfig,
        checkpoint: CheckpointStore,
    ) -> Self;

    /// Run full compression pipeline:
    /// aggregate (domain) → extract patterns (domain) → update knowledge (domain) →
    /// prune (framework) → checkpoint. Returns timing and counts.
    pub fn run(&self, domain: Option<&str>, days: u32) -> Result<CompressionStats>;
}
```

### `framework/learning/scheduler.rs`

Trigger conditions.

```rust
impl<D: LearningDomain> CompressionRunner<D> {
    /// True when a time trigger (> 7 days since last run) or a signal-count
    /// trigger (>= 100 signals for the domain) fires.
    pub fn should_run(&self, domain: &str) -> Result<bool>;
}
```

Compression runs when any condition is met:

| Condition | Threshold |
|-----------|-----------|
| Signal count for domain | > 100 |
| Time since last run | > 7 days |
| Explicit tool call | `compress_signals()` |
| Repeated failure pattern | Detected |

### `framework/learning/confidence.rs`

Pure statistics utilities.

```rust
/// Wilson score interval lower bound for a binomial proportion.
pub fn wilson_score(successes: u64, total: u64) -> f64;

/// Sample-size confidence factor in [0, 1].
pub fn sample_confidence(n: u64) -> f64;
```

## Domain Components

### `domain/recipe/learning/domain.rs`

`RecipeLearningDomain` implements `LearningDomain`.

```rust
pub struct RecipeLearningDomain {
    knowledge: Arc<RecipeKnowledgeStore>,
    config: CompressionConfig,
}

impl LearningDomain for RecipeLearningDomain {
    type Signal = RecipeSignal;
    type Pattern = RecipePattern;
    type Stats = RecipeAggregatedStats;

    /// Group by domain and ParseMethod; count successes/failures; track common errors.
    fn aggregate(&self, signals: &[RecipeSignal]) -> RecipeAggregatedStats;

    /// Best method per domain (success_rate >= threshold) -> SuccessPattern.
    /// High-failure errors -> AntiPattern via `infer_action`. Confidence via Wilson score.
    fn extract_patterns(&self, stats: &RecipeAggregatedStats) -> Vec<RecipePattern>;

    /// Update SiteConfig.preferred_method where confidence is high; merge new
    /// patterns into RecipePatterns without duplicates. Returns configs updated.
    fn update_knowledge(&self, patterns: &[RecipePattern]) -> u64;
}
```

### `domain/recipe/learning/aggregate.rs`

Recipe signal aggregation.

```rust
pub struct RecipeAggregatedStats {
    pub domain: String,
    pub by_method: HashMap<ParseMethod, MethodStats>,
    pub total_successes: u64,
    pub total_failures: u64,
    pub common_errors: Vec<ErrorFrequency>,
    pub time_period: (DateTime<Utc>, DateTime<Utc>),
}

impl DomainStats for RecipeAggregatedStats {
    fn total_count(&self) -> u64 { self.total_successes + self.total_failures }
}

pub struct MethodStats {
    pub successes: u64,
    pub failures: u64,
    pub avg_time_ms: f64,
    pub errors: HashMap<String, u64>,
}

pub struct ErrorFrequency {
    pub error: String,
    pub count: u64,
    pub percentage: f64,
}

impl RecipeLearningDomain {
    /// Group signals by domain; fold each ParseSuccess/ParseFailure into the
    /// domain's MethodStats. Other signal types contribute as relevant.
    pub fn aggregate(&self, signals: &[RecipeSignal]) -> RecipeAggregatedStats;
}
```

### `domain/recipe/learning/extract.rs`

Pattern extraction, including `infer_action`.

```rust
pub struct ExtractedPatterns {
    pub success_patterns: Vec<SuccessPattern>,
    pub anti_patterns: Vec<AntiPattern>,
}

impl RecipeLearningDomain {
    /// Skip below min_sample_size. Otherwise: find best method per domain
    /// (success_rate >= min_success_rate) → SuccessPattern; turn high-failure
    /// errors into AntiPatterns via `infer_action`. Confidence via Wilson score.
    pub fn extract_patterns(&self, stats: &RecipeAggregatedStats) -> Result<ExtractedPatterns>;

    /// Combine sample confidence with the configured confidence threshold.
    fn compute_confidence(&self, stats: &RecipeAggregatedStats) -> f64;

    /// Maps parse errors to actions. Recipe logic; lives in the domain.
    fn infer_action(&self, error: &str) -> AntiPatternAction;
}
```

### `domain/recipe/learning/update.rs`

Knowledge store updates.

```rust
impl RecipeLearningDomain {
    /// Apply high-confidence success patterns to SiteConfig.preferred_method;
    /// merge new success/anti patterns into RecipePatterns without duplicates;
    /// bump patterns version. Returns the number of configs updated.
    pub fn update_knowledge(&self, patterns: &ExtractedPatterns) -> Result<u64>;
}
```

## Thread Safety

Compression is expensive, so:
- Runs in a background task
- Uses RwLock on the knowledge store
- Logs progress for observability

## Tests

- **Framework**: `CompressionRunner` runs the loop end-to-end with a
  `ToyLearningDomain` (trivial signal/pattern types), proving the loop,
  scheduling, pruning, and checkpointing are reusable without recipe types.
- **Domain**: `aggregate()` groups signals correctly; `extract_patterns()` finds
  valid patterns; `infer_action()` maps errors to actions; `update_knowledge()`
  merges without duplicates; confidence calculation is correct.

## Dependencies

- `framework/learning` — `LearningDomain`, `CompressionRunner<D>`, confidence utils
- `framework/storage` — `DailyLog<T>`, `CheckpointStore`
- `domain/recipe` — knowledge store, models
- `chrono` — time handling
- `tokio` — async runtime

## Size

Estimate: ~700-900 lines
