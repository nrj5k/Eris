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
                                       // attribution recording happens in update() (task D3b) — select_action
                                       // takes &self and cannot mutate the map; the loop hands the blob id
                                       // via note_current_blob and update() records the placing expert.
    }

    // NOTE on attribution: recording the placing expert needs &mut self, so
    // it lives in update() — which reads self.current_blob (set by
    // note_current_blob) and reconstructs the expert choice from the action.
    // D3b implements update() with: expert = if last_u < w ... — to make
    // that possible, store the LAST sampled u and the chosen expert here:
    // add fields `last_u: f64` and `last_expert: u8` to the struct (private),
    // set them in select_action before returning, and have D3b's update()
    // read them. (This is the locked inter-task contract.)

    fn update(&mut self, _transition: &super::policy::Transition) -> f32 {
        0.0 // D3b implements the hill-climb + attribution EMA
    }

    fn save(&self, _path: &Path) -> Result<(), Box<dyn Error>> {
        Ok(()) // D3b implements custom JSON serialization
    }

    fn load(&mut self, _path: &Path) -> Result<(), Box<dyn Error>> {
        Ok(()) // D3b implements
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
