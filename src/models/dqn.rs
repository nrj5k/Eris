use crate::training::checkpoint::{CheckpointMetadata, Checkpointable};
use burn::{
    config::Config,
    module::Module,
    nn::{Linear, LinearConfig, Relu},
    prelude::*,
};

/// Q-Network with optional dueling architecture and real multi-layer support.
///
/// This implements a dueling DQN architecture that separates the estimation of:
/// - V(s): Value of being in state s
/// - A(s, a): Advantage of taking action a in state s
///
/// The final Q-values are: Q(s, a) = V(s) + A(s, a) - mean(A(s, a'))
///
/// The shared trunk is now a `Vec<Linear>` so an arbitrary number of hidden
/// layers can be configured.  When `dueling` is disabled the network falls back
/// to a plain `last_hidden → action_dim` output head.
#[derive(Module, Debug)]
pub struct QNetwork {
    // Shared feature extraction layers
    hidden_layers: Vec<Linear>,

    // Dueling value stream: V(s). Empty when dueling is disabled.
    value_layers: Vec<Linear>,

    // Dueling advantage stream: A(s, a). Empty when dueling is disabled.
    advantage_layers: Vec<Linear>,

    // Plain output head used when dueling is disabled.
    output_layers: Vec<Linear>,

    activation: Relu,

    // Store dimensions
    input_dim: usize,
    action_dim: usize,
    dueling: bool,
}

#[derive(Config, Debug)]
pub struct QNetworkConfig {
    /// Input dimension (features from bandit)
    pub input_dim: usize,
    /// Hidden layer dimensions for the shared trunk
    pub hidden_layers: Vec<usize>,
    /// Action dimension (5 tiers × 2 ops = 10 actions)
    pub action_dim: usize,
    /// Whether to include bias in linear layers
    #[config(default = true)]
    pub bias: bool,
    /// Whether to use dueling architecture
    #[config(default = true)]
    pub dueling: bool,
}

impl QNetworkConfig {
    /// Initialize the Q-Network
    ///
    /// # Arguments
    /// * `device` - Device to initialize the network on
    ///
    /// # Returns
    /// Initialized QNetwork with random weights
    #[allow(deprecated)]
    pub fn init(&self, device: &Device) -> QNetwork {
        log::warn!(
            "QNetworkConfig is deprecated. Use eris::config::DQNConfig with builder pattern"
        );

        assert!(
            !self.hidden_layers.is_empty(),
            "QNetworkConfig must have at least one hidden layer"
        );

        // Shared multi-layer trunk.
        let mut prev_dim = self.input_dim;
        let mut hidden_layers = Vec::with_capacity(self.hidden_layers.len());
        for &hidden_dim in &self.hidden_layers {
            hidden_layers.push(
                LinearConfig::new(prev_dim, hidden_dim)
                    .with_bias(self.bias)
                    .init(device),
            );
            prev_dim = hidden_dim;
        }
        let last_hidden = prev_dim;

        // Build dueling streams or a plain output head.
        let (value_layers, advantage_layers, output_layers) = if self.dueling {
            let value_fc1 = LinearConfig::new(last_hidden, last_hidden)
                .with_bias(self.bias)
                .init(device);
            let value_fc2 = LinearConfig::new(last_hidden, 1)
                .with_bias(self.bias)
                .init(device);

            let advantage_fc1 = LinearConfig::new(last_hidden, last_hidden)
                .with_bias(self.bias)
                .init(device);
            let advantage_fc2 = LinearConfig::new(last_hidden, self.action_dim)
                .with_bias(self.bias)
                .init(device);

            (
                vec![value_fc1, value_fc2],
                vec![advantage_fc1, advantage_fc2],
                Vec::new(),
            )
        } else {
            let output_fc = LinearConfig::new(last_hidden, self.action_dim)
                .with_bias(self.bias)
                .init(device);
            (Vec::new(), Vec::new(), vec![output_fc])
        };

        QNetwork {
            hidden_layers,
            value_layers,
            advantage_layers,
            output_layers,
            activation: Relu::new(),
            input_dim: self.input_dim,
            action_dim: self.action_dim,
            dueling: self.dueling,
        }
    }
}

impl QNetwork {
    /// Forward pass for Q-network with optional dueling architecture.
    ///
    /// # Arguments
    /// * `x` - Input tensor of shape [batch_size, input_dim]
    ///
    /// # Returns
    /// * Q-values of shape [batch_size, action_dim]
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        // Shared feature extraction
        let mut x = x;
        for layer in &self.hidden_layers {
            x = self.activation.forward(layer.forward(x));
        }

        if self.dueling {
            // Value stream: V(s)
            let mut value = x.clone();
            for (i, layer) in self.value_layers.iter().enumerate() {
                value = layer.forward(value);
                if i != self.value_layers.len() - 1 {
                    value = self.activation.forward(value);
                }
            }

            // Advantage stream: A(s, a)
            let mut advantage = x;
            for (i, layer) in self.advantage_layers.iter().enumerate() {
                advantage = layer.forward(advantage);
                if i != self.advantage_layers.len() - 1 {
                    advantage = self.activation.forward(advantage);
                }
            }

            // Combine: Q(s, a) = V(s) + A(s, a) - mean(A(s, a'))
            let mean_advantage = advantage.clone().mean_dim(1);
            value + (advantage - mean_advantage)
        } else {
            let output = &self.output_layers[0];
            output.forward(x)
        }
    }
}

impl Checkpointable for QNetwork {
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

    fn model(&self) -> &impl Module {
        self
    }
}
