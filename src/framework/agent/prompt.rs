//! Generic knowledge-context container and prompt assembly.
//!
//! The domain fills labeled [`KnowledgeSection`]s; the framework budgets them
//! within a coarse byte ceiling and assembles them into a prompt fragment. This
//! is the *mechanism* half of prompt injection — the framework never inspects
//! what a section's JSON means, only that it has a label, a blob, and a size.
//!
//! > **Spec:** [`06-agent-runner.md`](../../../specifications/06-agent-runner.md)
//! > — `framework/agent/prompt.rs`. The server's tokenizer is authoritative on
//! > tokens; `byte_budget` is an honest pre-filter, not an exact fit.

use serde::{Deserialize, Serialize};

/// A labeled JSON blob of domain knowledge for prompt injection.
///
/// The domain constructs these; the framework budgets and lays them out.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KnowledgeSection {
    /// Human-readable label, used as the section heading in the prompt.
    pub label: String,
    /// Pre-serialized JSON for the model.
    pub json: String,
    /// Coarse byte estimate (`json.len()`); used for budgeting.
    pub estimated_bytes: u64,
}

impl KnowledgeSection {
    /// Create a section from a label and pre-serialized JSON.
    pub fn new(label: impl Into<String>, json: impl Into<String>) -> Self {
        let json = json.into();
        let estimated_bytes = json.len() as u64;
        Self {
            label: label.into(),
            json,
            estimated_bytes,
        }
    }

    /// Create a section by serializing a value.
    pub fn from_value(
        label: impl Into<String>,
        value: &impl Serialize,
    ) -> serde_json::Result<Self> {
        let json = serde_json::to_string(value)?;
        Ok(Self::new(label, json))
    }
}

/// A byte-budgeted collection of knowledge sections.
///
/// Sections are pushed in priority order (most relevant first); the
/// [`PromptAssembler`] includes as many as fit within `byte_budget`.
#[derive(Debug, Clone)]
pub struct KnowledgeContext {
    /// Sections in push order (most relevant first).
    pub sections: Vec<KnowledgeSection>,
    /// Coarse byte ceiling for the assembled knowledge (pre-filter only).
    pub byte_budget: u64,
    /// Sum of all section `estimated_bytes`.
    pub estimated_bytes: u64,
}

impl KnowledgeContext {
    /// New empty context with the given byte budget.
    pub fn new(byte_budget: u64) -> Self {
        Self {
            sections: Vec::new(),
            byte_budget,
            estimated_bytes: 0,
        }
    }

    /// Append a section. Updates `estimated_bytes`.
    pub fn push_section(&mut self, section: KnowledgeSection) {
        self.estimated_bytes += section.estimated_bytes;
        self.sections.push(section);
    }

    /// Whether the total estimated bytes is within the budget.
    pub fn is_within_budget(&self) -> bool {
        self.estimated_bytes <= self.byte_budget
    }
}

/// Assembles a [`KnowledgeContext`] into a prompt string within its budget.
///
/// The framework provides the mechanism; the domain provides the sections.
pub trait PromptAssembler: Send + Sync {
    /// Assemble `ctx` into a single prompt fragment.
    fn assemble(&self, ctx: &KnowledgeContext) -> String;
}

/// Default assembler: an optional header followed by `## {label}` sections,
/// including sections in priority order while they fit within `byte_budget`.
#[derive(Debug, Clone, Default)]
pub struct SectionAssembler {
    /// Header text emitted before the sections.
    pub header: String,
}

impl SectionAssembler {
    /// Create an assembler with a custom header.
    pub fn new(header: impl Into<String>) -> Self {
        Self {
            header: header.into(),
        }
    }
}

impl PromptAssembler for SectionAssembler {
    fn assemble(&self, ctx: &KnowledgeContext) -> String {
        let mut out = String::new();
        if !self.header.is_empty() {
            out.push_str(&self.header);
            out.push_str("\n\n");
        }
        let mut used = 0u64;
        for section in &ctx.sections {
            if used + section.estimated_bytes > ctx.byte_budget {
                break;
            }
            used += section.estimated_bytes;
            out.push_str("## ");
            out.push_str(&section.label);
            out.push('\n');
            out.push_str(&section.json);
            out.push_str("\n\n");
        }
        out.trim_end_matches(|c: char| c.is_whitespace())
            .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_new_estimates_bytes_from_json_len() {
        let s = KnowledgeSection::new("Site Configs", r#"{"domain":"x.com"}"#);
        assert_eq!(s.label, "Site Configs");
        assert_eq!(s.json, r#"{"domain":"x.com"}"#);
        assert_eq!(s.estimated_bytes, r#"{"domain":"x.com"}"#.len() as u64);
    }

    #[test]
    fn section_from_value_serializes() {
        let s = KnowledgeSection::from_value("User", &serde_json::json!({"k": 1})).unwrap();
        assert!(s.json.contains("\"k\":1"));
        assert_eq!(s.estimated_bytes, s.json.len() as u64);
    }

    #[test]
    fn empty_context_is_within_budget() {
        let ctx = KnowledgeContext::new(100);
        assert!(ctx.sections.is_empty());
        assert_eq!(ctx.estimated_bytes, 0);
        assert!(ctx.is_within_budget());
    }

    #[test]
    fn push_section_accumulates_bytes_and_sections() {
        let mut ctx = KnowledgeContext::new(100);
        ctx.push_section(KnowledgeSection::new("A", "aaaa")); // 4
        ctx.push_section(KnowledgeSection::new("B", "bb")); // 2
        assert_eq!(ctx.sections.len(), 2);
        assert_eq!(ctx.estimated_bytes, 6);
        assert!(ctx.is_within_budget());
    }

    #[test]
    fn push_section_exceeding_budget_reports_not_within() {
        let mut ctx = KnowledgeContext::new(5);
        ctx.push_section(KnowledgeSection::new("A", "aaaaaa")); // 6 > 5
        assert!(!ctx.is_within_budget());
    }

    #[test]
    fn assembler_empty_context_emits_header_only() {
        let asm = SectionAssembler::new("You know things:");
        let out = asm.assemble(&KnowledgeContext::new(100));
        assert_eq!(out, "You know things:");
    }

    #[test]
    fn assembler_empty_context_with_no_header_is_empty() {
        let asm = SectionAssembler::default();
        let out = asm.assemble(&KnowledgeContext::new(100));
        assert!(out.is_empty());
    }

    #[test]
    fn assembler_includes_all_sections_within_budget() {
        let mut ctx = KnowledgeContext::new(100);
        ctx.push_section(KnowledgeSection::new("Site Configurations", "cfg"));
        ctx.push_section(KnowledgeSection::new("Known Patterns", "pat"));
        let out = SectionAssembler::default().assemble(&ctx);
        assert!(out.contains("## Site Configurations"));
        assert!(out.contains("cfg"));
        assert!(out.contains("## Known Patterns"));
        assert!(out.contains("pat"));
    }

    #[test]
    fn assembler_drops_section_that_exceeds_budget() {
        let mut ctx = KnowledgeContext::new(4);
        ctx.push_section(KnowledgeSection::new("A", "ab")); // 2
        ctx.push_section(KnowledgeSection::new("B", "cd")); // 2  (total 4, fits)
        ctx.push_section(KnowledgeSection::new("C", "ef")); // 2  (total 6 > 4, dropped)
        let out = SectionAssembler::default().assemble(&ctx);
        assert!(out.contains("## A"));
        assert!(out.contains("## B"));
        assert!(!out.contains("## C"));
    }

    #[test]
    fn assembler_drops_all_sections_when_budget_zero() {
        let mut ctx = KnowledgeContext::new(0);
        ctx.push_section(KnowledgeSection::new("A", "ab"));
        let out = SectionAssembler::new("hdr").assemble(&ctx);
        // No section fits under a zero budget; only the header remains.
        assert_eq!(out, "hdr");
    }

    #[test]
    fn assembler_keeps_priority_order() {
        let mut ctx = KnowledgeContext::new(100);
        ctx.push_section(KnowledgeSection::new("First", "1"));
        ctx.push_section(KnowledgeSection::new("Second", "2"));
        let out = SectionAssembler::default().assemble(&ctx);
        let first_pos = out.find("## First").unwrap();
        let second_pos = out.find("## Second").unwrap();
        assert!(first_pos < second_pos);
    }
}
