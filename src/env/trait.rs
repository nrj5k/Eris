use crate::space::{BoxSpace, DiscreteSpace};
pub use burnme_rly::env::{Info, StepResult};

/// Trait for RL environments.
///
/// Defines the interface for reinforcement learning environments,
/// similar to OpenAI Gym's Env interface.
///
/// # Type Parameters
///
/// * `Observation` - The observation type (typically `Vec<f64>`)
/// * `Action` - The action type (typically `usize` for discrete actions)
///
/// # Environment Lifecycle
///
/// ```
/// use eris::env::Environment;
/// use eris::training::MockEnv;
///
/// let mut env = MockEnv::new_with_dims(10, 50, 20);
///
/// // Reset to start episode
/// let observation = env.reset();
///
/// // Take steps in the environment. MockEnv's inherent legacy `step`
/// // returns a tuple, so call the trait method explicitly:
/// let action = 0;
/// let result = Environment::step(&mut env, action);
/// println!("Reward: {}", result.reward);
///
/// // Episode ends when done is true
/// if result.done {
///     Environment::reset(&mut env); // Start new episode
/// }
/// ```
///
/// # Dynamic Dimensions
///
/// The trait supports dynamic dimensions instead of hardcoded constants:
///
/// ```
/// use eris::env::Environment;
/// use eris::space::Space;
///
/// fn get_environment_dims<E: Environment>(env: &E) -> (usize, usize) {
///     let obs_dim = env.observation_space().dim();
///     let action_dim = env.action_space().n;
///     (obs_dim, action_dim)
/// }
/// ```
pub trait Environment {
    /// The observation type
    type Observation;
    /// The action type
    type Action;

    /// Reset the environment and return the initial observation.
    ///
    /// # Returns
    ///
    /// The initial observation for a new episode.
    ///
    /// # Example
    ///
    /// ```
    /// use eris::env::Environment;
    /// use eris::training::MockEnv;
    ///
    /// let mut env = MockEnv::new(10);
    /// let observation = env.reset();
    /// ```
    fn reset(&mut self) -> Self::Observation;

    /// Get tier utilization states [0.0, 1.0] for visualization.
    ///
    /// # Returns
    ///
    /// Vector of tier utilization values, or empty vector if not applicable.
    fn get_tier_utilization(&self) -> Vec<f32> {
        Vec::new() // Default implementation returns empty vector
    }

    /// Take a step in the environment.
    ///
    /// # Arguments
    ///
    /// * `action` - The action to take
    ///
    /// # Returns
    ///
    /// A [`StepResult`] containing:
    /// - `observation`: The new observation
    /// - `reward`: The reward for taking the action
    /// - `done`: Whether the episode is finished
    /// - `info`: Additional information
    ///
    /// # Example
    ///
    /// ```
    /// use eris::env::{Environment, StepResult};
    /// use eris::training::MockEnv;
    ///
    /// let mut env = MockEnv::new(10);
    /// let _ = env.reset();
    ///
    /// // MockEnv has legacy inherent methods with the same names; the
    /// // trait method is called trait-qualified here.
    /// let result: StepResult = Environment::step(&mut env, 0);
    /// println!("Observation: {:?}", result.observation);
    /// println!("Reward: {}", result.reward);
    /// ```
    fn step(&mut self, action: Self::Action) -> StepResult;

    /// Get the observation space.
    ///
    /// This defines the shape and bounds of observations.
    ///
    /// # Returns
    ///
    /// A [`BoxSpace`] defining valid observation ranges.
    ///
    /// # Example
    ///
    /// ```
    /// use eris::env::Environment;
    /// use eris::space::Space;
    /// use eris::training::MockEnv;
    ///
    /// let env = MockEnv::new_with_dims(10, 50, 20);
    /// let obs_space = Environment::observation_space(&env);
    /// assert_eq!(obs_space.dim(), 50);
    /// ```
    fn observation_space(&self) -> BoxSpace;

    /// Get the action space.
    ///
    /// This defines the number and type of possible actions.
    ///
    /// # Returns
    ///
    /// A [`DiscreteSpace`] defining valid action indices.
    ///
    /// # Example
    ///
    /// ```
    /// use eris::env::Environment;
    /// use eris::space::Space;
    /// use eris::training::MockEnv;
    ///
    /// let env = MockEnv::new_with_dims(10, 50, 20);
    /// let action_space = Environment::action_space(&env);
    /// assert_eq!(action_space.n, 20);
    /// ```
    fn action_space(&self) -> DiscreteSpace;

    /// Set the random seed for reproducibility.
    ///
    /// # Arguments
    ///
    /// * `seed` - The random seed
    ///
    /// # Example
    ///
    /// ```
    /// use eris::env::Environment;
    /// use eris::training::MockEnv;
    ///
    /// let mut env = MockEnv::new(10);
    /// env.seed(42);
    /// ```
    fn seed(&mut self, seed: u64);

    /// Render the environment (optional).
    ///
    /// This is optional and can be used for visualization.
    /// Default implementation is a no-op.
    fn render(&mut self) {
        // Default: no-op
    }

    /// Close the environment and cleanup resources (optional).
    /// Default implementation is a no-op.
    fn close(&mut self) {
        // Default: no-op
    }
}
