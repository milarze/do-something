//! Recipe prompt builder.
//!
//! [`RecipePromptBuilder`] decides which knowledge sections to inject into the
//! system prompt and their labels, using the framework's [`KnowledgeContext`]
//! container. It loads site configs, patterns, and the default user model from
//! the [`RecipeKnowledgeStore`] and packs them into labeled sections; the
//! framework budgets and assembles them.
//!
//! > **Spec:** [`06-agent-runner.md`](../../../../specifications/06-agent-runner.md)
//! > — `domain/recipe/agent/prompt.rs`. This is the domain half of prompt
//! > injection: the *mechanism* (budgeted section assembly) lives in the
//! > framework; the *content* (which sections, which labels) is recipe
//! > knowledge.

use std::sync::Arc;

use crate::domain::recipe::storage::{KnowledgeStorage, RecipeKnowledgeStore};
use crate::framework::agent::prompt::{KnowledgeContext, KnowledgeSection};

/// Builds a [`KnowledgeContext`] of recipe knowledge for prompt injection.
pub struct RecipePromptBuilder {
    /// Base system prompt text prepended to the knowledge sections.
    base_prompt: String,
    /// Knowledge store to load from.
    knowledge: Arc<RecipeKnowledgeStore>,
    /// Coarse byte ceiling for the assembled knowledge sections.
    byte_budget: u64,
}

impl RecipePromptBuilder {
    /// Create a builder with a base prompt, knowledge store, and byte budget.
    pub fn new(
        base_prompt: impl Into<String>,
        knowledge: Arc<RecipeKnowledgeStore>,
        byte_budget: u64,
    ) -> Self {
        Self {
            base_prompt: base_prompt.into(),
            knowledge,
            byte_budget,
        }
    }

    /// The base system prompt text.
    pub fn base_prompt(&self) -> &str {
        &self.base_prompt
    }

    /// Build labeled knowledge sections for the given domain (or all, if
    /// `None`). Sections are pushed in priority order: site configurations,
    /// known patterns, then user preferences.
    pub fn build_context(
        &self,
        domain: Option<&str>,
    ) -> crate::framework::storage::Result<KnowledgeContext> {
        let mut ctx = KnowledgeContext::new(self.byte_budget);

        // Site configurations: load the requested domain's config if given.
        if let Some(d) = domain
            && let Some(config) = self.knowledge.get_site_config(d)?
        {
            ctx.push_section(KnowledgeSection::from_value(
                "Site Configurations",
                &config,
            )?);
        }

        // Known patterns: only if there is something learned.
        let patterns = self.knowledge.get_patterns()?;
        if !patterns.success_patterns.is_empty() || !patterns.anti_patterns.is_empty() {
            ctx.push_section(KnowledgeSection::from_value("Known Patterns", &patterns)?);
        }

        // User preferences: the default user model, if present.
        if let Some(user_model) = self.knowledge.get_user_model("default")? {
            ctx.push_section(KnowledgeSection::from_value(
                "User Preferences",
                &user_model,
            )?);
        }

        Ok(ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::domain::recipe::models::{
        AntiPattern, AntiPatternAction, ParseMethod, SiteConfig, SuccessPattern, UserModel,
    };
    use crate::domain::recipe::storage::KnowledgeStorage;
    use crate::framework::agent::prompt::{PromptAssembler, SectionAssembler};

    /// Open a knowledge store in a unique temp dir (leaked for the test) so
    /// subsequent writes succeed without a TempDir guard.
    fn store() -> RecipeKnowledgeStore {
        let dir = std::env::temp_dir().join(format!(
            "do-something-test-{}",
            uuid::Uuid::new_v4().simple()
        ));
        RecipeKnowledgeStore::open(dir).unwrap()
    }

    #[test]
    fn empty_store_builds_no_sections() {
        let kb = Arc::new(store());
        let builder = RecipePromptBuilder::new("you scrape recipes", kb, 100_000);
        let ctx = builder.build_context(None).unwrap();
        assert!(ctx.sections.is_empty());
        assert_eq!(ctx.estimated_bytes, 0);
    }

    #[test]
    fn build_context_with_domain_includes_site_config() {
        let kb = Arc::new(store());
        kb.save_site_config(&SiteConfig::new("allrecipes.com"))
            .unwrap();

        let builder = RecipePromptBuilder::new("base", kb, 100_000);
        let ctx = builder.build_context(Some("allrecipes.com")).unwrap();

        let labels: Vec<&str> = ctx.sections.iter().map(|s| s.label.as_str()).collect();
        assert!(labels.contains(&"Site Configurations"));
    }

    #[test]
    fn build_context_without_domain_omits_site_config() {
        let kb = Arc::new(store());
        kb.save_site_config(&SiteConfig::new("allrecipes.com"))
            .unwrap();

        let builder = RecipePromptBuilder::new("base", kb, 100_000);
        let ctx = builder.build_context(None).unwrap();

        let labels: Vec<&str> = ctx.sections.iter().map(|s| s.label.as_str()).collect();
        assert!(!labels.contains(&"Site Configurations"));
    }

    #[test]
    fn build_context_includes_patterns_when_learned() {
        let kb = Arc::new(store());
        let mut patterns = kb.get_patterns().unwrap();
        patterns.success_patterns.push(SuccessPattern {
            description: "Schema.org works".into(),
            sites: vec!["allrecipes.com".into()],
            method: ParseMethod::SchemaOrg,
            success_rate: 0.9,
            sample_size: 50,
            confidence: 0.85,
        });
        kb.save_patterns(&patterns).unwrap();

        let builder = RecipePromptBuilder::new("base", kb, 100_000);
        let ctx = builder.build_context(None).unwrap();
        let labels: Vec<&str> = ctx.sections.iter().map(|s| s.label.as_str()).collect();
        assert!(labels.contains(&"Known Patterns"));
    }

    #[test]
    fn build_context_includes_user_preferences_when_present() {
        let kb = Arc::new(store());
        kb.save_user_model(&UserModel::default_user()).unwrap();

        let builder = RecipePromptBuilder::new("base", kb, 100_000);
        let ctx = builder.build_context(None).unwrap();
        let labels: Vec<&str> = ctx.sections.iter().map(|s| s.label.as_str()).collect();
        assert!(labels.contains(&"User Preferences"));
    }

    #[test]
    fn sections_are_in_priority_order() {
        let kb = Arc::new(store());
        kb.save_site_config(&SiteConfig::new("allrecipes.com"))
            .unwrap();
        let mut patterns = kb.get_patterns().unwrap();
        patterns.anti_patterns.push(AntiPattern {
            description: "/video".into(),
            sites: vec!["tasty.co".into()],
            failure_rate: 0.95,
            action: AntiPatternAction::SkipUrl,
            sample_size: 10,
            confidence: 0.8,
        });
        kb.save_patterns(&patterns).unwrap();
        kb.save_user_model(&UserModel::default_user()).unwrap();

        let builder = RecipePromptBuilder::new("base", kb, 100_000);
        let ctx = builder.build_context(Some("allrecipes.com")).unwrap();
        let labels: Vec<&str> = ctx.sections.iter().map(|s| s.label.as_str()).collect();
        assert_eq!(
            labels,
            vec!["Site Configurations", "Known Patterns", "User Preferences"]
        );
    }

    #[test]
    fn tight_byte_budget_drops_later_sections_when_assembled() {
        let kb = Arc::new(store());
        kb.save_site_config(&SiteConfig::new("allrecipes.com"))
            .unwrap();
        kb.save_user_model(&UserModel::default_user()).unwrap();

        // One-byte budget: no section can fit, so the assembler emits only the
        // base prompt header (and not even that, since we pass an empty
        // header here). The context still carries all sections, but the
        // assembled prompt is empty.
        let builder = RecipePromptBuilder::new("", kb, 1);
        let ctx = builder.build_context(None).unwrap();
        assert_eq!(ctx.sections.len(), 1); // User Preferences pushed
        let out = SectionAssembler::default().assemble(&ctx);
        assert!(out.is_empty());
    }
}
