// Pinned parameter counts for the Aneris camera-ready architecture answer.
//
// Verified counts:
//   MetisV2: bandit 32→64→128→{feature 20, score 1} + dueling DQN 20→128→128→{V 1, A 10} = 66,784 trainable ✅
//   DQN: standalone dueling Q-network 32→[128,128]→{V 1, A 10} = 55,179 trainable
//        (corrected from the paper rebuttal's 53,776 hand-count miscount; see ADJUDICATION comment below)
//   Catcher: DDPG actor 32→256→128→1 + critic (32,1)→128→128→1 = 78,978 trainable ✅
//
// A mismatch here is a paper-blocking deviation — do NOT edit the assertions to make them pass;
// investigate the model construction, then escalate to the orchestrator for adjudication.

use burn::backend::NdArray;
use burn::module::Module;

/// Count trainable parameters in a Burn module.
///
/// Uses Burn 0.21's idiomatic `Module::num_params()`, which recursively sums
/// `tensor.shape().num_elements()` over all float parameter tensors (weights and
/// biases). Integer parameters and non-parameter buffers are excluded.
fn count_params<M: Module<NdArray>>(model: &M) -> usize {
    model.num_params()
}

#[test]
fn test_metis_v2_param_count() {
    use burnme_rly::models::metis_v2_model::MetisV2Model;

    let device = Default::default();
    let model = MetisV2Model::<NdArray>::new(32, 20, 10, &device);
    let count = count_params(&model);

    println!("MODEL=MetisV2 PARAMS={}", count);
    assert_eq!(
        count, 66_784,
        "MetisV2 trainable parameter count mismatch (expected 66,784)"
    );
}

#[test]
fn test_dqn_param_count() {
    use eris::config::DQNConfig;
    use eris::models::QNetwork;

    let device = Default::default();
    let dqn_config = DQNConfig::builder()
        .input_dim(32)
        .hidden_layers(vec![128, 128])
        .action_dim(10)
        .dueling(true)
        .build()
        .expect("valid production DQN config");

    let model: QNetwork<NdArray> = dqn_config.init(&device);
    let count = count_params(&model);

    // ADJUDICATED 2026-10-24: the paper rebuttal quoted 53,776 for the
    // standalone DQN — a hand-count miscount. The deployed-era artifact
    // (checkpoints/dqn_final/q_network.mpk, 2026-10-08) loads into the
    // current QNetwork and counts 55,179 (verify_checkpoint --policy dqn),
    // matching this construction and the source decomposition:
    // fc1 4,224 + fc2 16,512 + value 16,641 + advantage 17,802 = 55,179.
    // The camera-ready must quote 55,179 (Aneris Ask 6 correction).

    println!("MODEL=DQN PARAMS={}", count);
    assert_eq!(
        count, 55_179,
        "DQN trainable parameter count mismatch (expected 55,179)"
    );
}

#[test]
fn test_catcher_param_count() {
    use eris::policies::catcher::{ActorConfig, CriticConfig};

    let device = Default::default();

    // Production Catcher actor-critic dims: state_dim=32, continuous action_dim=1.
    // The target network copies are deployment memory only and are NOT additional
    // trainable parameters, so we count only online actor + online critic.
    let actor_config = ActorConfig::new().with_state_dim(32);
    let critic_config = CriticConfig::new().with_state_dim(32);

    let actor = actor_config.init::<NdArray>(&device);
    let critic = critic_config.init::<NdArray>(&device);

    let actor_count = count_params(&actor);
    let critic_count = count_params(&critic);
    let total = actor_count + critic_count;

    println!(
        "MODEL=Catcher ACTOR_PARAMS={} CRITIC_PARAMS={} TOTAL={}",
        actor_count, critic_count, total
    );
    assert_eq!(
        total, 78_978,
        "Catcher actor+critic trainable parameter count mismatch (expected 78,978)"
    );
}

#[test]
fn test_param_counts_match_paper() {
    // Convenience summary test that re-runs all three counts and prints a table.
    // The per-model tests above hold the durable assertions; this test exists so
    // camera-ready output can capture the full table in one invocation.
    test_metis_v2_param_count();
    test_dqn_param_count();
    test_catcher_param_count();

    println!("+-----------+--------+");
    println!("| Model     | Params |");
    println!("+-----------+--------+");
    println!("| MetisV2   | 66,784 |");
    println!("| DQN       | 55,179 |");
    println!("| Catcher   | 78,978 |");
    println!("+-----------+--------+");
}
