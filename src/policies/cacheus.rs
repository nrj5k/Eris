//! CACHEUS-inspired expert-competition policy (Rodriguez et al., FAST '21).
//!
//! Two experts — SR-LRU (recency-mapped tier placement) and CR-LFU
//! (frequency-mapped) — compete via a hill-climbed stochastic partition
//! weight, adapted from single-tier replacement to eris's tier-placement
//! action space. NOT the original CACHEUS: no SR-LRU/CR-LFU cache
//! structures or admission queues; the experts are tier-mapping
//! heuristics competing via per-blob reward attribution (EMA per expert,
//! hill-climb every HILL_EVERY write steps). Supersedes the internal
//! softmax-bandit stub, which was not CACHEUS.

use super::policy::{Action, CachePolicy, PolicyType, State};
use rand::RngExt;
use rand::SeedableRng;
use rand_pcg::Pcg64;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

pub const HILL_DELTA: f64 = 0.05; // hill-climb step
pub const HILL_EVERY: u64 = 100; // climb cadence (write steps)
pub const RESTART_PROB: f64 = 0.01; // random restart probability
pub const EMA_ALPHA: f64 = 0.01; // per-expert reward EMA
pub const W_MIN: f64 = 0.05;
pub const W_MAX: f64 = 0.95;

pub struct CacheusPolicy {
    num_actions: usize,
    num_tiers: usize,
    /// P(SR-LRU expert) — the hill-climbed partition weight (init 0.5).
    partition_w: f64,
    /// Per-expert reward EMA: 0 = SR-LRU, 1 = CR-LFU.
    ema_recency: f64,
    ema_frequency: f64,
    /// blob id → placing expert (0 = SR-LRU, 1 = CR-LFU); per-episode.
    attribution: HashMap<String, u8>,
    write_steps: u64,
    last_u: Cell<f64>,
    last_expert: Cell<u8>,
    current_blob: Option<String>,
    // RefCell: select_action takes &self per the CachePolicy trait;
    // the light loop is single-threaded.
    rng: RefCell<Pcg64>,
    seed: u64,
}

impl CacheusPolicy {
    pub fn new(num_actions: usize, seed: u64) -> Self {
        let num_tiers = num_actions / 2;
        Self {
            num_actions,
            num_tiers,
            partition_w: 0.5,
            ema_recency: 0.0,
            ema_frequency: 0.0,
            attribution: HashMap::new(),
            write_steps: 0,
            last_u: Cell::new(0.0),
            last_expert: Cell::new(0),
            current_blob: None,
            rng: RefCell::new(Pcg64::seed_from_u64(seed)),
            seed,
        }
    }

    /// Linear hotness→tier mapping, exactly the Tiered-LRU rule
    /// (lru_baseline.rs:65-82): hot → fast tier, cold → slowest cache
    /// tier; the LAST tier (tape) is excluded.
    fn hotness_to_tier(&self, h: f64) -> usize {
        let usable = self.num_tiers - 1; // cache tiers (tape excluded)
        if usable == 0 {
            return 0;
        }
        (((1.0 - h.clamp(0.0, 1.0)) * usable as f64) as usize).min(usable - 1)
    }

    /// Is the current op a write? (obs[11]: 0.0 = read, 1.0 = write)
    fn is_write(obs: &[f64]) -> bool {
        obs.get(11).copied().unwrap_or(0.0) >= 0.5
    }

    /// Test support: which expert placed this blob (0 = SR-LRU, 1 = CR-LFU)?
    pub fn expert_for(&self, id: &str) -> Option<u8> {
        self.attribution.get(id).copied()
    }

    /// Test support: the current partition weight.
    pub fn partition_w(&self) -> f64 {
        self.partition_w
    }

    /// Test support: (ema_recency, ema_frequency).
    pub fn emas(&self) -> (f64, f64) {
        (self.ema_recency, self.ema_frequency)
    }

    /// Test support: set the partition weight (for deterministic tests).
    pub fn set_partition_w(&mut self, w: f64) {
        self.partition_w = w;
    }
}

impl CachePolicy for CacheusPolicy {
    fn select_action(&self, state: &State) -> Action {
        let obs: Vec<f64> = match state {
            State::Raw(v) => v.clone(),
            State::Features(f) => f.iter().map(|&x| x as f64).collect(),
            State::Empty => return Action::Discrete(0),
        };
        if !Self::is_write(&obs) {
            return Action::Discrete(0); // reads: tier-0 request; all-tier search finds it
        }
        let (u, expert, hotness) = {
            let mut rng = self.rng.borrow_mut();
            let u = rng.random::<f64>();
            let (expert, hotness) = if u < self.partition_w {
                // SR-LRU: recency expert — recently accessed → hot
                (
                    0u8,
                    1.0 - obs.get(5).copied().unwrap_or(0.0).clamp(0.0, 1.0),
                )
            } else {
                // CR-LFU: frequency expert — often accessed → hot
                (1u8, obs.get(6).copied().unwrap_or(0.0).clamp(0.0, 1.0))
            };
            (u, expert, hotness)
        };
        self.last_u.set(u);
        self.last_expert.set(expert);
        let tier = self.hotness_to_tier(hotness);
        Action::Discrete(tier * 2 + 1) // write action for the chosen tier
    }

    fn update(&mut self, transition: &super::policy::Transition) -> f32 {
        let obs: Vec<f64> = match &transition.state {
            State::Raw(v) => v.clone(),
            State::Features(f) => f.iter().map(|&x| x as f64).collect(),
            State::Empty => return 0.0,
        };
        let is_write = Self::is_write(&obs);

        if is_write {
            // Record which expert placed this blob (from select_action's
            // last_u/last_expert — the inter-task contract).
            if let Some(id) = &self.current_blob {
                self.attribution.insert(id.clone(), self.last_expert.get());
            }
            self.write_steps += 1;
            if self.write_steps.is_multiple_of(HILL_EVERY) {
                // Hill-climb toward the currently-winning expert.
                if self.ema_recency > self.ema_frequency {
                    self.partition_w += HILL_DELTA;
                } else {
                    self.partition_w -= HILL_DELTA;
                }
                // Random restart (escapes local optima, FAST '21 style).
                let restart = {
                    let mut rng = self.rng.borrow_mut();
                    rng.random::<f64>() < RESTART_PROB
                };
                if restart {
                    let w = {
                        let mut rng = self.rng.borrow_mut();
                        W_MIN + rng.random::<f64>() * (W_MAX - W_MIN)
                    };
                    self.partition_w = w;
                }
                self.partition_w = self.partition_w.clamp(W_MIN, W_MAX);
            }
            0.0
        } else {
            // READ: update the placing expert's reward EMA.
            if let Some(id) = &self.current_blob {
                if let Some(&expert) = self.attribution.get(id) {
                    match expert {
                        0 => {
                            self.ema_recency +=
                                EMA_ALPHA * (transition.reward as f64 - self.ema_recency)
                        }
                        _ => {
                            self.ema_frequency +=
                                EMA_ALPHA * (transition.reward as f64 - self.ema_frequency)
                        }
                    }
                }
            }
            0.0
        }
    }

    fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        let payload = serde_json::json!({
            "policy": "cacheus-inspired",
            "num_actions": self.num_actions,
            "partition_w": self.partition_w,
            "ema_recency": self.ema_recency,
            "ema_frequency": self.ema_frequency,
            "write_steps": self.write_steps,
            "seed": self.seed,
            "attribution_len": self.attribution.len(),
        });
        std::fs::write(path, serde_json::to_string_pretty(&payload)?)?;
        Ok(())
    }

    fn load(&mut self, path: &Path) -> Result<(), Box<dyn Error>> {
        let text = std::fs::read_to_string(path)?;
        let payload: serde_json::Value = serde_json::from_str(&text)?;
        if let Some(v) = payload.get("partition_w").and_then(|x| x.as_f64()) {
            self.partition_w = v;
        }
        if let Some(v) = payload.get("ema_recency").and_then(|x| x.as_f64()) {
            self.ema_recency = v;
        }
        if let Some(v) = payload.get("ema_frequency").and_then(|x| x.as_f64()) {
            self.ema_frequency = v;
        }
        if let Some(v) = payload.get("write_steps").and_then(|x| x.as_u64()) {
            self.write_steps = v;
        }
        if let Some(v) = payload.get("seed").and_then(|x| x.as_u64()) {
            self.seed = v;
            self.rng = std::cell::RefCell::new(Pcg64::seed_from_u64(v));
        }
        self.attribution.clear(); // placements are per-episode
        Ok(())
    }

    fn on_episode_start(&mut self) {
        // Per-episode: placements die with the episode; w and the expert
        // EMAs persist across episodes.
        self.attribution.clear();
    }

    fn training_diagnostics(&self) -> String {
        format!(
            "w={:.3} ema_lru={:.3} ema_lfu={:.3}",
            self.partition_w, self.ema_recency, self.ema_frequency
        )
    }

    fn policy_type(&self) -> PolicyType {
        PolicyType::Cacheus
    }

    fn action_dim(&self) -> usize {
        self.num_actions
    }

    fn note_current_blob(&mut self, id: Option<&str>) {
        self.current_blob = id.map(|s| s.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policies::policy::{Action, State, Transition};
    use crate::policies::CachePolicy;

    fn make_obs(op_bit: f64, age: f64, freq: f64) -> Vec<f64> {
        let mut obs = vec![0.0; 32];
        obs[5] = age;
        obs[6] = freq;
        obs[11] = op_bit;
        obs
    }

    #[test]
    fn test_cacheus_creation() {
        let policy = CacheusPolicy::new(10, 42);
        assert_eq!(policy.partition_w(), 0.5);
        assert_eq!(policy.emas(), (0.0, 0.0));
        assert_eq!(policy.expert_for("nobody"), None);
        assert_eq!(policy.action_dim(), 10);
    }

    #[test]
    fn test_read_returns_action_zero() {
        let policy = CacheusPolicy::new(10, 42);
        let action = policy.select_action(&State::Raw(make_obs(0.0, 0.5, 0.5)));
        assert_eq!(action, Action::Discrete(0));
    }

    #[test]
    fn test_write_selects_valid_write_action_and_records_expert() {
        let mut policy = CacheusPolicy::new(10, 42);
        policy.set_partition_w(1.0);
        policy.note_current_blob(Some("a"));

        let obs = make_obs(1.0, 0.0, 1.0);
        let action = policy.select_action(&State::Raw(obs.clone()));
        if let Action::Discrete(a) = action {
            assert!(a % 2 == 1, "expected odd write action, got {}", a);
            assert!((1..=9).contains(&a), "action {} out of range", a);
        } else {
            panic!("expected Discrete action");
        }

        let t = Transition {
            state: State::Raw(obs.clone()),
            action,
            reward: 0.0,
            next_state: State::Raw(obs),
            done: false,
        };
        policy.update(&t);
        assert_eq!(policy.expert_for("a"), Some(0));
    }

    #[test]
    fn test_sr_lru_hot_to_fast_cold_to_slow() {
        let mut policy = CacheusPolicy::new(10, 42);
        policy.set_partition_w(1.0);

        let hot = policy.select_action(&State::Raw(make_obs(1.0, 0.0, 0.5)));
        assert_eq!(hot, Action::Discrete(1));

        let cold = policy.select_action(&State::Raw(make_obs(1.0, 1.0, 0.5)));
        assert_eq!(cold, Action::Discrete(7));
    }

    #[test]
    fn test_cr_lfu_frequency_mapping() {
        let mut policy = CacheusPolicy::new(10, 42);
        policy.set_partition_w(0.0);

        let hot = policy.select_action(&State::Raw(make_obs(1.0, 0.5, 1.0)));
        assert_eq!(hot, Action::Discrete(1));

        let cold = policy.select_action(&State::Raw(make_obs(1.0, 0.5, 0.0)));
        assert_eq!(cold, Action::Discrete(7));
    }

    #[test]
    fn test_hill_climb_nudges_toward_winning_expert() {
        let mut policy = CacheusPolicy::new(10, 42);
        policy.set_partition_w(1.0);

        for i in 0..100 {
            policy.note_current_blob(Some(&format!("blob_{}", i)));
            let write_obs = make_obs(1.0, 0.2, 0.2);
            let a = policy.select_action(&State::Raw(write_obs.clone()));
            let t_write = Transition {
                state: State::Raw(write_obs.clone()),
                action: a,
                reward: 0.0,
                next_state: State::Raw(write_obs.clone()),
                done: false,
            };
            policy.update(&t_write);

            let read_obs = make_obs(0.0, 0.2, 0.2);
            let t_read = Transition {
                state: State::Raw(read_obs.clone()),
                action: Action::Discrete(0),
                reward: 1.0,
                next_state: State::Raw(read_obs),
                done: false,
            };
            policy.update(&t_read);
        }

        // Deterministic outcome for Pcg64(42) after 100 write draws:
        // ema_recency wins (≈0.634 > 0.0), so w climbs by +0.05 from 1.0
        // to 1.05. The 0.01-probability restart draw did NOT fire at this
        // RNG state, so the final clamp to [0.05, 0.95] pins w at 0.95.
        const PINNED: f64 = 0.950000000000;
        assert!(
            (policy.partition_w() - PINNED).abs() < 1e-12,
            "w={}",
            policy.partition_w()
        );
        let (er, ef) = policy.emas();
        assert!(er > 0.6 && er < 0.65, "er={}", er);
        assert_eq!(ef, 0.0);
    }

    #[test]
    fn test_save_load_roundtrip() {
        let mut policy = CacheusPolicy::new(10, 42);
        policy.set_partition_w(0.7);
        policy.note_current_blob(Some("x"));

        let write_obs = make_obs(1.0, 0.3, 0.3);
        let action = policy.select_action(&State::Raw(write_obs.clone()));
        let t_write = Transition {
            state: State::Raw(write_obs.clone()),
            action,
            reward: 0.0,
            next_state: State::Raw(write_obs),
            done: false,
        };
        policy.update(&t_write);

        let read_obs = make_obs(0.0, 0.3, 0.3);
        let t_read = Transition {
            state: State::Raw(read_obs.clone()),
            action: Action::Discrete(0),
            reward: 0.5,
            next_state: State::Raw(read_obs),
            done: false,
        };
        policy.update(&t_read);

        let (pre_er, pre_ef) = policy.emas();
        let path = std::env::temp_dir().join("eris_d3c_roundtrip.json");
        policy.save(&path).unwrap();

        let mut loaded = CacheusPolicy::new(10, 999);
        loaded.load(&path).unwrap();
        assert_eq!(loaded.partition_w(), 0.7);
        assert_eq!(loaded.emas(), (pre_er, pre_ef));
        let diag = loaded.training_diagnostics();
        assert!(diag.contains("w=0.700"), "diag={}", diag);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_episode_clear_keeps_w() {
        let mut policy = CacheusPolicy::new(10, 42);
        policy.set_partition_w(1.0);
        policy.note_current_blob(Some("a"));

        let obs = make_obs(1.0, 0.0, 1.0);
        let action = policy.select_action(&State::Raw(obs.clone()));
        let t = Transition {
            state: State::Raw(obs.clone()),
            action,
            reward: 0.0,
            next_state: State::Raw(obs),
            done: false,
        };
        policy.update(&t);

        policy.on_episode_start();
        assert_eq!(policy.expert_for("a"), None);
        assert_eq!(policy.partition_w(), 1.0);
    }
}
