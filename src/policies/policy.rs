//! Unified interface for all cache policies (Metis, CACHEUS, Catcher)

use std::error::Error;
use std::path::Path;

/// State representation (unified for all policies)
#[derive(Clone, Debug, PartialEq)]
pub enum State {
    /// Discrete features (for Metis, CACHEUS)
    Features(Vec<f32>),
    /// Raw observation (for Catcher - address history)
    Raw(Vec<f64>),
    /// Empty state
    Empty,
}

impl State {
    /// Convert this state to an `f64` observation vector.
    ///
    /// `State::Features` is cast element-wise; `State::Raw` is cloned. This is
    /// the single implementation of the historic `f.iter().map(|&x| x as f64)`
    /// snippet that was copied across the baseline policies.
    pub fn as_f64(&self) -> Option<Vec<f64>> {
        match self {
            State::Features(f) => Some(f.iter().map(|&x| x as f64).collect()),
            State::Raw(v) => Some(v.clone()),
            State::Empty => None,
        }
    }
}

/// Action types (discrete for Metis/CACHEUS, continuous for Catcher)
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// Discrete action (arm selection)
    Discrete(usize),
    /// Continuous action (cache importance score)
    Continuous(Vec<f32>),
}

/// Policy type enumeration
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PolicyType {
    Metis,
    Cacheus,
    Catcher,
    Bandit,
    Dqn,

    /// RLCM: tabular Q-learning tier-placement light-loop baseline
    Rlcm,
}

/// Transition for policy updates
#[derive(Clone, Debug)]
pub struct Transition {
    pub state: State,
    pub action: Action,
    pub reward: f32,
    pub next_state: State,
    pub done: bool,
}

/// Base trait for all cache policies
pub trait CachePolicy {
    /// Select action given current state
    fn select_action(&self, state: &State) -> Action;

    /// Update policy with transition, return loss/regret
    fn update(&mut self, transition: &Transition) -> f32;

    /// Save policy to path
    fn save(&self, path: &Path) -> Result<(), Box<dyn Error>>;

    /// Load policy from path
    fn load(&mut self, path: &Path) -> Result<(), Box<dyn Error>>;

    /// Get policy type
    fn policy_type(&self) -> PolicyType;

    /// Get number of actions (for discrete policies)
    fn action_dim(&self) -> usize;

    /// Light-loop side channel: identity of the trace blob about to be
    /// processed this step (None if unavailable). Default: no-op.
    fn note_current_blob(&mut self, _id: Option<&str>) {}

    /// Light-loop per-episode bookkeeping hook (called at every
    /// env.reset() by the light loop). Default: no-op.
    fn on_episode_start(&mut self) {}

    /// Light-loop proactive-eviction threshold handed to
    /// IOBufferEnv::set_evict_below_score each step by the light loop.
    /// Default: None (legacy eviction only).
    fn eviction_threshold(&self) -> Option<f32> {
        None
    }

    /// Extra per-policy fields appended to light-loop progress prints.
    /// Default: empty string.
    fn training_diagnostics(&self) -> String {
        String::new()
    }
}

/// Marker trait for online learning policies (no replay buffer)
pub trait OnlinePolicy: CachePolicy {
    /// Learning rate for online updates
    fn learning_rate(&self) -> f64;

    /// Set learning rate
    fn set_learning_rate(&mut self, lr: f64);
}

/// Trait for replay-based policies
pub trait ReplayPolicy: CachePolicy {
    /// Train on batch from replay buffer
    fn train_step(&mut self, batch: &[Transition]) -> f32;

    /// Get batch size
    fn batch_size(&self) -> usize;

    /// Update target network (if applicable)
    fn update_target(&mut self);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_policy_default_hooks() {
        // A minimal CachePolicy impl to verify the default side-channel methods
        // are no-ops and the trait remains object-safe.
        struct Dummy;
        impl CachePolicy for Dummy {
            fn select_action(&self, _state: &State) -> Action {
                Action::Discrete(0)
            }

            fn update(&mut self, _transition: &Transition) -> f32 {
                0.0
            }

            fn save(&self, _path: &Path) -> Result<(), Box<dyn Error>> {
                Ok(())
            }

            fn load(&mut self, _path: &Path) -> Result<(), Box<dyn Error>> {
                Ok(())
            }

            fn policy_type(&self) -> PolicyType {
                PolicyType::Rlcm
            }

            fn action_dim(&self) -> usize {
                1
            }
        }

        let mut d = Dummy;
        let dynref: &mut dyn CachePolicy = &mut d;
        dynref.note_current_blob(Some("blob-1"));
        dynref.on_episode_start();
        assert_eq!(dynref.eviction_threshold(), None);
        assert_eq!(dynref.training_diagnostics(), "");
        assert!(PolicyType::Rlcm != PolicyType::Cacheus);
    }
}
