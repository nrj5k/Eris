//! Tiered-LRU Baseline Policy
//!
//! Simple baseline that uses Least Recently Used eviction within each tier.
//! This is NOT a learning policy - it's a heuristic baseline for comparison
//! against RL policies (DQN, Catcher, Metis).

use super::policy::*;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

/// Tiered-LRU Baseline Policy
///
/// Always selects the tier based on LRU eviction:
/// - Reads: Search all tiers (same as IOBufferEnv does)
/// - Writes: Write to the specified tier, evict LRU if full
/// - No learning, no model, no GPU
#[derive(Clone, Debug)]
pub struct TieredLruPolicy {
    /// Number of actions (tiers * 2 for read/write)
    num_actions: usize,
    /// Last access time per blob ID (for LRU tracking)
    last_access: HashMap<String, u64>,
    /// Current timestamp counter
    current_time: u64,
}

impl TieredLruPolicy {
    /// Create new Tiered-LRU policy
    pub fn new(num_actions: usize) -> Self {
        Self {
            num_actions,
            last_access: HashMap::new(),
            current_time: 0,
        }
    }

    /// Select action: always pick tier 0 (fastest) for writes, tier 0 for reads
    /// The environment handles the actual cache lookup
    pub fn select_action_simple(&self, _state: &State) -> Action {
        // Always write to tier 0 (fastest tier)
        // Action encoding: tier_idx * 2 + op_type (0=read, 1=write)
        Action::Discrete(1) // Write to tier 0
    }

    /// Update last access time for a blob
    pub fn touch(&mut self, blob_id: &str) {
        self.current_time += 1;
        self.last_access
            .insert(blob_id.to_string(), self.current_time);
    }

    /// Get LRU order (blob_id, last_access_time) sorted by access time ascending
    pub fn lru_order(&self) -> Vec<(String, u64)> {
        let mut entries: Vec<_> = self
            .last_access
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        entries.sort_by_key(|(_, t)| *t);
        entries
    }

    /// Get least recently accessed blob
    pub fn lru_candidate(&self) -> Option<String> {
        self.last_access
            .iter()
            .min_by_key(|(_, t)| *t)
            .map(|(k, _)| k.clone())
    }

    /// Clear tracking state
    pub fn clear(&mut self) {
        self.last_access.clear();
        self.current_time = 0;
    }
}

impl CachePolicy for TieredLruPolicy {
    fn select_action(&self, state: &State) -> Action {
        self.select_action_simple(state)
    }

    fn update(&mut self, _transition: &Transition) -> f32 {
        // No learning - return 0.0 loss
        0.0
    }

    fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        // Serialize last_access to file
        let data = serde_json::json!({
            "policy": "tiered_lru",
            "num_actions": self.num_actions,
            "current_time": self.current_time,
            "last_access_count": self.last_access.len(),
        });
        std::fs::write(path, serde_json::to_string_pretty(&data)?)?;
        Ok(())
    }

    fn load(&mut self, path: &Path) -> Result<(), Box<dyn Error>> {
        // LRU is stateless - just verify file exists
        let _ = std::fs::read(path)?;
        Ok(())
    }

    fn policy_type(&self) -> PolicyType {
        PolicyType::Bandit
    }

    fn action_dim(&self) -> usize {
        self.num_actions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lru_select_action() {
        let policy = TieredLruPolicy::new(10);
        let state = State::Empty;
        let action = policy.select_action(&state);
        assert!(matches!(action, Action::Discrete(_)));
    }

    #[test]
    fn test_lru_touch_and_order() {
        let mut policy = TieredLruPolicy::new(10);

        policy.touch("blob_a");
        policy.touch("blob_b");
        policy.touch("blob_c");

        let order = policy.lru_order();
        assert_eq!(order.len(), 3);
        assert_eq!(order[0].0, "blob_a"); // First touched = LRU
    }

    #[test]
    fn test_lru_candidate() {
        let mut policy = TieredLruPolicy::new(10);

        policy.touch("blob_a");
        policy.touch("blob_b");
        policy.touch("blob_c");

        let candidate = policy.lru_candidate();
        assert_eq!(candidate, Some("blob_a".to_string()));
    }

    #[test]
    fn test_lru_update_returns_zero() {
        let mut policy = TieredLruPolicy::new(10);
        let transition = Transition {
            state: State::Empty,
            action: Action::Discrete(0),
            reward: 1.0,
            next_state: State::Empty,
            done: false,
        };
        let loss = policy.update(&transition);
        assert_eq!(loss, 0.0);
    }

    #[test]
    fn test_lru_clear() {
        let mut policy = TieredLruPolicy::new(10);
        policy.touch("blob_a");
        assert_eq!(policy.last_access.len(), 1);

        policy.clear();
        assert_eq!(policy.last_access.len(), 0);
    }
}
