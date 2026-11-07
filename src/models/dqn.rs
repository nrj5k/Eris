use crate::training::checkpoint::{CheckpointMetadata, Checkpointable};
use burn::{
    config::Config,
    module::Module,
    nn::{Linear, LinearConfig, Relu},
    prelude::*,
};

/// Q-Network with dueling architecture
///
/// This implements a dueling DQN architecture that separates the estimation of:
/// - V(s): Value of being in state s
/// - A(s, a): Advantage of taking action a in state s
///
/// The final Q-values are: Q(s, a) = V(s) + A(s, a) - mean(A(s, a'))
///
/// This architecture helps with value function approximation by allowing
/// the network to learn the value of states independently from the advantage
/// of actions.
#[derive(Module, Debug)]
pub struct QNetwork<B: Backend> {
    // Shared feature extraction layers
    fc1: Linear<B>,
    fc2: Linear<B>,

    // Value stream: V(s)
    value_fc1: Linear<B>,
    value_fc2: Linear<B>,

    // Advantage stream: A(s, a)
    advantage_fc1: Linear<B>,
    advantage_fc2: Linear<B>,

    activation: Relu,

    // Store dimensions
    input_dim: usize,
    hidden_dim: usize,
    action_dim: usize,
}

#[derive(Config, Debug)]
pub struct QNetworkConfig {
    /// Input dimension (features from bandit)
    pub input_dim: usize,
    /// Hidden layer dimension
    pub hidden_dim: usize,
    /// Action dimension (5 tiers × 2 ops = 10 actions)
    pub action_dim: usize,
    /// Whether to include bias in linear layers
    #[config(default = true)]
    pub bias: bool,
}

impl QNetworkConfig {
    /// Initialize the Q-Network
    ///
    /// # Arguments
    /// * `device` - Device to initialize the network on
    ///
    /// # Returns
    /// Initialized QNetwork with random weights
    ///
    /// # Deprecation Notice
    ///
    /// This config type is deprecated. Use `eris::config::DQNConfig` with the builder pattern instead:
    /// ```rust,ignore
    /// use eris::config::DQNConfig;
    /// use eris::training::mock_env::MockEnv;
    ///
    /// // Get dimensions from environment
    /// let env = MockEnv::new_with_dims(100, 50, 20);
    /// let action_dim = env.action_space().n;
    /// let feature_dim = 20;
    ///
    /// let config = DQNConfig::builder()
    ///     .input_dim(feature_dim)
    ///     .hidden_layers(vec![128, 128])
    ///     .action_dim(action_dim)
    ///     .dueling(true)
    ///     .build()?;
    /// ```
    #[deprecated(
        since = "0.2.0",
        note = "Use `eris::config::DQNConfig` with builder pattern instead"
    )]
    pub fn init<B: Backend>(&self, device: &B::Device) -> QNetwork<B> {
        log::warn!(
            "QNetworkConfig is deprecated. Use eris::config::DQNConfig with builder pattern"
        );

        QNetwork {
            fc1: LinearConfig::new(self.input_dim, self.hidden_dim)
                .with_bias(self.bias)
                .init(device),
            fc2: LinearConfig::new(self.hidden_dim, self.hidden_dim)
                .with_bias(self.bias)
                .init(device),

            value_fc1: LinearConfig::new(self.hidden_dim, self.hidden_dim)
                .with_bias(self.bias)
                .init(device),
            value_fc2: LinearConfig::new(self.hidden_dim, 1)
                .with_bias(self.bias)
                .init(device),

            advantage_fc1: LinearConfig::new(self.hidden_dim, self.hidden_dim)
                .with_bias(self.bias)
                .init(device),
            advantage_fc2: LinearConfig::new(self.hidden_dim, self.action_dim)
                .with_bias(self.bias)
                .init(device),

            activation: Relu::new(),

            input_dim: self.input_dim,
            hidden_dim: self.hidden_dim,
            action_dim: self.action_dim,
        }
    }
}

impl<B: Backend> QNetwork<B> {
    /// Forward pass for Q-network with dueling architecture
    ///
    /// # Arguments
    /// * `x` - Input tensor of shape [batch_size, input_dim]
    ///
    /// # Returns
    /// * Q-values of shape [batch_size, action_dim]
    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        // Shared feature extraction
        let x = self.activation.forward(self.fc1.forward(x));
        let x = self.activation.forward(self.fc2.forward(x));

        // Value stream: V(s)
        let value = self.activation.forward(self.value_fc1.forward(x.clone()));
        let value = self.value_fc2.forward(value); // [batch, 1]

        // Advantage stream: A(s, a)
        let advantage = self.activation.forward(self.advantage_fc1.forward(x));
        let advantage = self.advantage_fc2.forward(advantage); // [batch, action_dim]

        // Combine: Q(s, a) = V(s) + A(s, a) - mean(A(s, a'))
        // Broadcasting: value [batch, 1] + advantage [batch, action_dim] - mean_advantage [batch, 1]
        let mean_advantage = advantage.clone().mean_dim(1);
        let q_values = value + (advantage - mean_advantage);

        q_values
    }
}

impl<B: Backend> Checkpointable<B> for QNetwork<B> {
    fn checkpoint_name(&self) -> &str {
        "q_network"
    }

    fn checkpoint_metadata(&self) -> CheckpointMetadata {
        // For the standalone policy (RLCache) the QNetwork consumes the
        // raw observation, so input_dim IS the state dim. feature_dim is
        // a bandit-trunk concept — a standalone QNetwork has none, so it
        // is recorded as unknown (check_dimensions skips None fields).
        // The pre-review code stuffed hidden_dim into the feature_dim
        // slot (review WP-1.6).
        let mut metadata = CheckpointMetadata::new_with_dims(
            "QNetwork".to_string(),
            0, // epoch - will be updated by training loop
            self.input_dim,
            self.action_dim,
            0,
        );
        metadata.feature_dim = None;
        metadata
    }

    fn model(&self) -> &impl Module<B> {
        self
    }
}
