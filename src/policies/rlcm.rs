//! RLCM: tabular Q-learning tier-placement policy.
//!
//! An honest representative of the RLCM family (cut-dicl RL Cache Manager,
//! SMACC system) trained under eris's identical semantics — NOT a
//! reimplementation of the original system. Per the family's cited
//! hyperparameters: α = 0.1, γ = 0.7. State = (T0, T1, T2 utilization
//! buckets × hotness bucket), 3 buckets each → 81 context keys. Actions =
//! the 5 write tiers; reads always request tier 0 (op is forced from the
//! trace, ENV_SEMANTICS §1). Per-tier initial Q values: cache tiers
//! (0–2) = 0.0, backend tiers (3–4) = −0.5 (the backend read penalty
//! prior). Read rewards are attributed to the blob's most recent write
//! placement (pending-attribution map, cleared per episode) — the honest
//! adaptation of write-reward-neutrality (§2).

use super::policy::{Action, CachePolicy, PolicyType, State};
use rand::RngExt;
use rand::SeedableRng;
use rand_pcg::Pcg64;
use std::cell::RefCell;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

pub const RLCM_ALPHA: f64 = 0.1;
pub const RLCM_GAMMA: f64 = 0.7;

pub struct RlcmPolicy {
    num_actions: usize,
    num_tiers: usize,
    q: HashMap<[u8; 4], [f64; 5]>,
    epsilon: f64,
    current_blob: Option<String>,
    pending: HashMap<String, ([u8; 4], usize)>,
    // RefCell: select_action takes &self per the CachePolicy trait;
    // the light loop is single-threaded.
    rng: RefCell<Pcg64>,
    seed: u64,
}

impl RlcmPolicy {
    /// Create a new RLCM policy. `num_actions` = tiers × 2 (the env action
    /// space); `seed` drives the exploration RNG for reproducibility.
    pub fn new(num_actions: usize, seed: u64) -> Self {
        let num_tiers = num_actions / 2;
        Self {
            num_actions,
            num_tiers,
            q: HashMap::new(),
            epsilon: 1.0,
            current_blob: None,
            pending: HashMap::new(),
            rng: RefCell::new(Pcg64::seed_from_u64(seed)),
            seed,
        }
    }

    /// Discretize the observation into a context key:
    /// (T0, T1, T2 utilization buckets × hotness bucket), 3 buckets each.
    pub fn context_key(obs: &[f64]) -> [u8; 4] {
        let bucket = |v: f64| {
            if v < 0.34 {
                0
            } else if v < 0.67 {
                1
            } else {
                2
            }
        };
        if obs.len() < 15 {
            return [0, 0, 0, 0];
        }
        let age = obs[5].clamp(0.0, 1.0);
        let freq = obs[6].clamp(0.0, 1.0);
        // Same hotness formula as lru_baseline.rs:72
        let hotness = ((1.0 - age) + freq) * 0.5;
        [
            bucket(obs[0]),
            bucket(obs[1]),
            bucket(obs[2]),
            bucket(hotness),
        ]
    }

    /// Q value for (context, tier). Missing entries use the per-tier
    /// initial Q: cache tiers 0.0, backend tiers −0.5.
    pub fn q_value(&self, key: [u8; 4], tier: usize) -> f64 {
        const INITIAL: [f64; 5] = [0.0, 0.0, 0.0, -0.5, -0.5];
        match self.q.get(&key) {
            Some(row) => row[tier],
            None => INITIAL[tier],
        }
    }

    pub fn set_epsilon(&mut self, e: f64) {
        self.epsilon = e;
    }

    /// Is the current op a write? (obs[11]: 0.0 = read, 1.0 = write)
    fn is_write(obs: &[f64]) -> bool {
        obs.get(11).copied().unwrap_or(0.0) >= 0.5
    }

    /// Test support: number of pending write attributions.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

impl CachePolicy for RlcmPolicy {
    fn select_action(&self, state: &State) -> Action {
        let obs: &[f64] = match state {
            State::Raw(v) => v,
            State::Features(f) => {
                // f32 features: same layout, first 15 meaningful
                let tmp: Vec<f64> = f.iter().map(|&x| x as f64).collect();
                return self.select_action(&State::Raw(tmp));
            }
            State::Empty => return Action::Discrete(0),
        };
        if !Self::is_write(obs) {
            return Action::Discrete(0);
        } // reads: tier-0 request; all-tier search finds the blob
        let key = Self::context_key(obs);
        // ε-greedy over the num_tiers write tiers
        let mut rng = self.rng.borrow_mut();
        let tier = if rng.random::<f64>() < self.epsilon {
            // explore: uniform over ALL tiers (including backend — admission control)
            rng.random_range(0..self.num_tiers)
        } else {
            // greedy: argmax over q_value(key, tier) for tier in 0..num_tiers
            (0..self.num_tiers)
                .max_by(|a, b| self.q_value(key, *a).total_cmp(&self.q_value(key, *b)))
                .unwrap_or(0)
        };
        Action::Discrete(tier * 2 + 1) // write action for the chosen tier
    }

    fn update(&mut self, transition: &super::policy::Transition) -> f32 {
        // Determine op from the state observation (obs[11]: 0.0 = read, 1.0 = write)
        let obs: Vec<f64> = match &transition.state {
            State::Raw(v) => v.clone(),
            State::Features(f) => f.iter().map(|&x| x as f64).collect(),
            State::Empty => return 0.0,
        };
        let is_write = obs.get(11).copied().unwrap_or(0.0) >= 0.5;

        if is_write {
            // Attribute this placement to the blob: remember (context, tier) so the
            // next read of this blob can credit the placement decision.
            if let Some(id) = &self.current_blob {
                let tier = match &transition.action {
                    Action::Discrete(idx) => idx / 2,
                    _ => return 0.0,
                };
                let key = Self::context_key(&obs);
                self.pending.insert(id.clone(), (key, tier));
            }
            // ε decays per WRITE step (repo convention: ×0.995, floor 0.01)
            self.epsilon = (self.epsilon * 0.995).max(0.01);
            0.0
        } else {
            // READ: credit the blob's most recent write placement.
            let id = match &self.current_blob {
                Some(id) => id.clone(),
                None => return 0.0,
            };
            let (s, a) = match self.pending.get(&id) {
                Some(&pair) => pair,
                None => return 0.0,
            };
            // Next-state context for the bootstrap
            let next_obs: Vec<f64> = match &transition.next_state {
                State::Raw(v) => v.clone(),
                State::Features(f) => f.iter().map(|&x| x as f64).collect(),
                State::Empty => return 0.0,
            };
            let s_next = Self::context_key(&next_obs);
            let max_next = (0..self.num_tiers)
                .map(|t| self.q_value(s_next, t))
                .fold(f64::NEG_INFINITY, f64::max);
            let td = transition.reward as f64 + RLCM_GAMMA * max_next - self.q_value(s, a);
            let row = self.q.entry(s).or_insert([0.0, 0.0, 0.0, -0.5, -0.5]);
            row[a] += RLCM_ALPHA * td;
            td as f32
        }
    }

    fn on_episode_start(&mut self) {
        // Per-episode bookkeeping: pending placements die with the episode;
        // the Q-table and ε persist across episodes.
        self.pending.clear();
    }

    fn eviction_threshold(&self) -> Option<f32> {
        // The RLCM "Eviction agent": sweep untracked/demoted blobs
        // (score 0.0) under write pressure before legacy eviction.
        Some(1.0)
    }

    fn training_diagnostics(&self) -> String {
        format!("epsilon={:.3} q_entries={}", self.epsilon, self.q.len())
    }

    fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        let payload = serde_json::json!({
            "policy": "rlcm",
            "num_actions": self.num_actions,
            "alpha": RLCM_ALPHA,
            "gamma": RLCM_GAMMA,
            "epsilon": self.epsilon,
            "seed": self.seed,
            "q": self.q.iter()
                .map(|(k, v)| (k.to_vec(), v.to_vec()))
                .collect::<Vec<(Vec<u8>, Vec<f64>)>>(),
            "pending": self.pending.len(),
        });
        std::fs::write(path, serde_json::to_string_pretty(&payload)?)?;
        Ok(())
    }

    fn load(&mut self, path: &Path) -> Result<(), Box<dyn Error>> {
        let text = std::fs::read_to_string(path)?;
        let payload: serde_json::Value = serde_json::from_str(&text)?;
        if let Some(v) = payload.get("epsilon").and_then(|x| x.as_f64()) {
            self.epsilon = v;
        }
        if let Some(v) = payload.get("seed").and_then(|x| x.as_u64()) {
            self.seed = v;
            self.rng = std::cell::RefCell::new(Pcg64::seed_from_u64(v));
        }
        self.q.clear();
        if let Some(entries) = payload.get("q").and_then(|x| x.as_array()) {
            for entry in entries {
                let pair = entry.as_array().ok_or("q entry not an array")?;
                let k: Vec<u8> = pair[0]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_u64().map(|v| v as u8))
                            .collect()
                    })
                    .ok_or("q key")?;
                let v: Vec<f64> = pair[1]
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                    .ok_or("q row")?;
                if k.len() == 4 && v.len() == 5 {
                    self.q
                        .insert([k[0], k[1], k[2], k[3]], [v[0], v[1], v[2], v[3], v[4]]);
                }
            }
        }
        self.pending.clear(); // placements are per-episode; a fresh run re-attributes
        Ok(())
    }

    fn policy_type(&self) -> PolicyType {
        PolicyType::Rlcm
    }

    fn action_dim(&self) -> usize {
        self.num_actions
    }

    fn note_current_blob(&mut self, id: Option<&str>) {
        self.current_blob = id.map(|s| s.to_string());
    }
}
