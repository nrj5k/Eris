use burn::backend::{Autodiff, NdArray};
use burn::tensor::{Tensor, TensorData};
use burnme_rly::models::metis_v2_model::MetisV2Model;
use burnme_rly::models::metis_v2_policy::{MetisV2Config, MetisV2Policy};

type B = Autodiff<NdArray>;

fn vmrss_kb() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    for line in s.lines() {
        if line.starts_with("VmRSS:") {
            let parts: Vec<_> = line.split_whitespace().collect();
            return parts[1].parse().unwrap();
        }
    }
    0
}

fn main() {
    let device = Default::default();
    let state_dim = 10usize;
    let action_dim = 5usize;

    // Fused MetisV2 model: bandit + dueling DQN in a single module.
    const METIS_FEATURE_DIM: usize = 20;
    let model = MetisV2Model::<B>::new(state_dim, METIS_FEATURE_DIM, action_dim, &device);
    let config = MetisV2Config::default()
        .with_batch_size(2048)
        .with_warmup_batch_size(256);

    let mut policy = MetisV2Policy::new(model, config, device.clone()).unwrap();

    let batch_size = 2048usize;

    let states = Tensor::<B, 2>::random(
        [batch_size, state_dim],
        burn::tensor::Distribution::Default,
        &device,
    );
    let next_states = Tensor::<B, 2>::random(
        [batch_size, state_dim],
        burn::tensor::Distribution::Default,
        &device,
    );
    let actions = Tensor::<B, 2, burn::tensor::Int>::from_data(
        TensorData::new(vec![0i64; batch_size], [batch_size, 1]),
        &device,
    );
    let rewards = Tensor::<B, 2>::random(
        [batch_size, 1],
        burn::tensor::Distribution::Default,
        &device,
    );
    let dones = Tensor::<B, 2>::zeros([batch_size, 1], &device);

    let batch = burnme_rly::buffer::TensorTransitionBatch {
        states,
        actions,
        rewards,
        next_states,
        dones,
    };

    let start = vmrss_kb();
    eprintln!("Initial VmRSS: {} KB", start);
    for step in 0..600 {
        let _ = policy.train_step_gpu_impl(&batch);
        if (step + 1) % 100 == 0 {
            eprintln!("Step {}: VmRSS delta = {} KB", step + 1, vmrss_kb() - start);
        }
    }
}
