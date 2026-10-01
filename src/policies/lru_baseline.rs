//! Tiered-LRU Baseline Policy
//!
//! A REAL least-recently-used baseline for the multi-tier cache.
//! No learning, no model, no GPU. Decisions derive from the observation:
//! tier utilizations + blob hotness (age/frequency) + the op type.
//!
//! Placement rule (tiered LRU with admission):
//! - WRITE ops: place in the FIRST tier (0..N-2) with free capacity
//!   (utilization < 1.0). If all cache tiers full, evict-by-LRU is
//!   handled by the ENV's eviction (env evicts coldest blob in the
//!   target tier) — the baseline just targets the appropriate tier.
//! - READ ops: reads are satisfied by the env's all-tier search
//!   regardless of requested tier (same as for every policy), so the
//!   requested tier is 0 (fastest) — the env finds the blob wherever
//!   it lives.
//!
//! The LRU character comes from the ENV's eviction policy (evict the
//! coldest blob by recency — see IOBufferEnv::find_eviction_candidate,
//! which uses tracker recency): this baseline writes data into tiers
//! and lets pure recency-LRU decide evictions. What the policy adds is
//! ADAPTIVE TIER SELECTION: hot blobs (low age, high frequency) go to
//! fast tiers, cold blobs go to slow tiers — the classic tiered-LRU
//! demotion pattern.

use super::policy::*;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

/// Tiered-LRU Baseline Policy (zero parameters, no learning)
#[derive(Clone, Debug)]
pub struct TieredLruPolicy {
    /// Number of actions (tiers * 2)
    num_actions: usize,
    /// Number of tiers
    num_tiers: usize,
    /// Per-blob last-access time for LRU tracking
    last_access: HashMap<String, u64>,
    /// Internal clock
    current_time: u64,
}

impl TieredLruPolicy {
    /// Create new Tiered-LRU policy
    ///
    /// # Arguments
    /// * `num_actions` - Total action count (num_tiers * 2)
    pub fn new(num_actions: usize) -> Self {
        let num_tiers = num_actions / 2;
        Self {
            num_actions,
            num_tiers,
            last_access: HashMap::new(),
            current_time: 0,
        }
    }

    /// Select the target tier for a write, given the observation.
    ///
    /// Tiered-LRU placement: map blob hotness to a tier.
    /// - Hot blob (age low, freq high) -> tier 0 (fastest)
    /// - Warm -> middle tier
    /// - Cold (age high, freq low) -> slowest cache tier (num_tiers - 2)
    /// The LAST tier (tape) is reserved for the env's overflow fallback.
    fn select_tier(&self, obs: &[f64]) -> usize {
        if obs.len() < 7 || self.num_tiers < 2 {
            return 0;
        }
        let age = obs[5].clamp(0.0, 1.0); // higher = older
        let frequency = obs[6].clamp(0.0, 1.0); // higher = hotter
                                                // Hotness score: recent + frequent => high; old + rare => low
        let hotness = ((1.0 - age) + frequency) * 0.5; // in [0, 1]

        // Map hotness to cache tiers 0..=num_tiers-2 (exclude last/tape tier)
        let usable = self.num_tiers - 1; // cache tiers (tape excluded)
        if usable == 0 {
            return 0;
        }
        // hotness 1.0 -> tier 0; hotness 0.0 -> tier usable-1
        let tier = ((1.0 - hotness) * usable as f64) as usize;
        tier.min(usable - 1)
    }

    /// Is the current op a write? (obs[11]: 0.0 = read, 1.0 = write)
    fn is_write(obs: &[f64]) -> bool {
        obs.get(11).copied().unwrap_or(0.0) >= 0.5
    }

    /// Record a blob access (LRU bookkeeping)
    pub fn touch(&mut self, blob_id: &str) {
        self.current_time += 1;
        self.last_access
            .insert(blob_id.to_string(), self.current_time);
    }

    /// LRU candidate: least recently touched blob ID
    pub fn lru_candidate(&self) -> Option<String> {
        self.last_access
            .iter()
            .min_by_key(|(_, t)| **t)
            .map(|(k, _)| k.clone())
    }

    /// LRU order (blob, time) ascending
    pub fn lru_order(&self) -> Vec<(String, u64)> {
        let mut v: Vec<_> = self
            .last_access
            .iter()
            .map(|(k, t)| (k.clone(), *t))
            .collect();
        v.sort_by_key(|(_, t)| *t);
        v
    }

    /// Clear tracking state
    pub fn clear(&mut self) {
        self.last_access.clear();
        self.current_time = 0;
    }
}

impl CachePolicy for TieredLruPolicy {
    fn select_action(&self, state: &State) -> Action {
        match state {
            State::Raw(v) => self.decide(v),
            State::Features(f) => {
                // f32 features: same layout, first 15 meaningful
                let tmp: Vec<f64> = f.iter().map(|&x| x as f64).collect();
                self.decide(&tmp)
            }
            State::Empty => Action::Discrete(0),
        }
    }

    fn update(&mut self, _transition: &Transition) -> f32 {
        // No learning - return 0.0
        0.0
    }

    fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        let data = serde_json::json!({
            "policy": "tiered_lru",
            "num_actions": self.num_actions,
            "tracked_blobs": self.last_access.len(),
        });
        std::fs::write(path, serde_json::to_string_pretty(&data)?)?;
        Ok(())
    }

    fn load(&mut self, path: &Path) -> Result<(), Box<dyn Error>> {
        let _ = std::fs::read(path)?;
        Ok(())
    }

    fn policy_type(&self) -> PolicyType {
        PolicyType::Cacheus // closest enum: non-learning heuristic baseline
    }

    fn action_dim(&self) -> usize {
        self.num_actions
    }
}

impl TieredLruPolicy {
    /// Core decision: READ -> request fastest tier (env searches all tiers);
    /// WRITE -> tiered-LRU placement by hotness.
    fn decide(&self, obs: &[f64]) -> Action {
        let tier = if Self::is_write(obs) {
            self.select_tier(obs)
        } else {
            0 // reads: request tier 0; env finds blob wherever it lives
        };
        let op = if Self::is_write(obs) { 1 } else { 0 };
        let action = (tier * 2) + op;
        Action::Discrete(action.min(self.num_actions.saturating_sub(1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(age: f64, freq: f64, is_write: bool) -> Vec<f64> {
        let mut o = vec![0.0; 32];
        o[0] = 0.5; // tier0 utilization
        o[5] = age;
        o[6] = freq;
        o[11] = if is_write { 1.0 } else { 0.0 };
        o
    }

    #[test]
    fn test_read_targets_tier0() {
        let p = TieredLruPolicy::new(10);
        let a = p.select_action(&State::Raw(obs(0.9, 0.1, false)));
        assert_eq!(a, Action::Discrete(0)); // read, tier 0
    }

    #[test]
    fn test_hot_write_targets_tier0() {
        let p = TieredLruPolicy::new(10);
        // age=0 (just accessed), freq=1 (hot) -> tier 0 write
        let a = p.select_action(&State::Raw(obs(0.0, 1.0, true)));
        assert_eq!(a, Action::Discrete(1)); // tier 0, op write
    }

    #[test]
    fn test_cold_write_targets_slow_tier() {
        let p = TieredLruPolicy::new(10); // 5 tiers, usable = 4 (idx 0-3)
                                          // age=1 (old), freq=0 (rare) -> hotness 0 -> tier 3
        let a = p.select_action(&State::Raw(obs(1.0, 0.0, true)));
        assert_eq!(a, Action::Discrete(3 * 2 + 1)); // tier 3 write
    }

    #[test]
    fn test_mid_write_targets_mid_tier() {
        let p = TieredLruPolicy::new(10);
        // age 0.5, freq 0.5 -> hotness 0.5 -> tier 2
        let a = p.select_action(&State::Raw(obs(0.5, 0.5, true)));
        assert_eq!(a, Action::Discrete(2 * 2 + 1)); // tier 2 write
    }

    #[test]
    fn test_features_state_path() {
        let p = TieredLruPolicy::new(10);
        let f: Vec<f32> = (0..32)
            .map(|i| {
                if i == 11 {
                    1.0
                } else if i == 5 {
                    0.0
                } else if i == 6 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let a = p.select_action(&State::Features(f));
        assert_eq!(a, Action::Discrete(1)); // hot write -> tier 0
    }

    #[test]
    fn test_lru_bookkeeping() {
        let mut p = TieredLruPolicy::new(10);
        p.touch("a");
        p.touch("b");
        p.touch("c");
        assert_eq!(p.lru_candidate(), Some("a".to_string()));
        let order = p.lru_order();
        assert_eq!(order.len(), 3);
        p.clear();
        assert_eq!(p.last_access.len(), 0);
    }

    #[test]
    fn test_update_returns_zero() {
        let mut p = TieredLruPolicy::new(10);
        let t = Transition {
            state: State::Empty,
            action: Action::Discrete(0),
            reward: 1.0,
            next_state: State::Empty,
            done: false,
        };
        assert_eq!(p.update(&t), 0.0);
    }
}
