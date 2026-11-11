use std::collections::VecDeque;

/// Transition for experience replay
// NOT deprecated (review P3): the replay-buffer types are the LIVE data
// types of the legacy CombinedAgent path (--model metis) and of mock_env's
// test helpers; burnme-rly's buffers are the production-path replacement,
// not a drop-in for this path. The earlier #[deprecated] attributes
// generated ~130 warnings inside live code, making the deprecation
// noise rather than signal.
// KISS/DRY review finding D5 (plan P03c, 2026-11-11): Transition aliased to burnme_rly::buffer::Transition (field-for-field identical); ReplayBuffer + TransitionBatch stay per R6 (pinned contract differences).
pub use burnme_rly::buffer::Transition;

/// Experience replay buffer for DQN training
// NOT deprecated (review P3): the replay-buffer types are the LIVE data
// types of the legacy CombinedAgent path (--model metis) and of mock_env's
// test helpers; burnme-rly's buffers are the production-path replacement,
// not a drop-in for this path. The earlier #[deprecated] attributes
// generated ~130 warnings inside live code, making the deprecation
// noise rather than signal.
pub struct ReplayBuffer {
    buffer: VecDeque<Transition>,
    capacity: usize,
}

impl ReplayBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            buffer: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    /// Add transition to buffer
    pub fn push(&mut self, transition: Transition) {
        if self.buffer.len() == self.capacity {
            self.buffer.pop_front();
        }
        self.buffer.push_back(transition);
    }

    /// Sample random batch
    pub fn sample(&self, batch_size: usize) -> Vec<&Transition> {
        use rand::prelude::*;
        use rand::rng;

        let batch_size = batch_size.min(self.buffer.len());

        let items: Vec<&Transition> = self.buffer.iter().collect();

        let mut rng = rng();
        items.sample(&mut rng, batch_size).copied().collect()
    }

    /// Sample batch with conversion to tensors (for burn)
    pub fn sample_batch(&self, batch_size: usize) -> Option<TransitionBatch> {
        if self.buffer.len() < batch_size {
            return None;
        }

        let transitions = self.sample(batch_size);

        let states: Vec<Vec<f32>> = transitions.iter().map(|t| t.state.clone()).collect();

        let actions: Vec<usize> = transitions.iter().map(|t| t.action).collect();

        let rewards: Vec<f32> = transitions.iter().map(|t| t.reward).collect();

        let next_states: Vec<Vec<f32>> = transitions.iter().map(|t| t.next_state.clone()).collect();

        let dones: Vec<bool> = transitions.iter().map(|t| t.done).collect();

        Some(TransitionBatch {
            states,
            actions,
            rewards,
            next_states,
            dones,
        })
    }

    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    pub fn is_full(&self) -> bool {
        self.buffer.len() == self.capacity
    }
}

/// Batch of transitions for training
// NOT deprecated (review P3): the replay-buffer types are the LIVE data
// types of the legacy CombinedAgent path (--model metis) and of mock_env's
// test helpers; burnme-rly's buffers are the production-path replacement,
// not a drop-in for this path. The earlier #[deprecated] attributes
// generated ~130 warnings inside live code, making the deprecation
// noise rather than signal.
#[derive(Debug, Clone)]
pub struct TransitionBatch {
    pub states: Vec<Vec<f32>>,
    pub actions: Vec<usize>,
    pub rewards: Vec<f32>,
    pub next_states: Vec<Vec<f32>>,
    pub dones: Vec<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buffer_push_pop() {
        let mut buffer = ReplayBuffer::new(10);

        for i in 0..15 {
            buffer.push(Transition {
                state: vec![i as f32],
                action: i % 10,
                reward: i as f32,
                next_state: vec![i as f32],
                done: false,
            });
        }

        assert_eq!(buffer.len(), 10); // Capacity enforced
    }

    #[test]
    fn test_buffer_sample() {
        let mut buffer = ReplayBuffer::new(20);

        for i in 0..20 {
            buffer.push(Transition {
                state: vec![i as f32],
                action: i % 10,
                reward: i as f32,
                next_state: vec![i as f32],
                done: i == 19,
            });
        }

        let sample = buffer.sample(5);
        assert_eq!(sample.len(), 5);
    }

    #[test]
    fn test_sample_batch() {
        let mut buffer = ReplayBuffer::new(20);

        let obs_dim = 15;
        let num_actions = 10;

        for i in 0..20 {
            buffer.push(Transition {
                state: vec![i as f32; obs_dim],
                action: i % num_actions,
                reward: i as f32,
                next_state: vec![(i + 1) as f32; obs_dim],
                done: i == 19,
            });
        }

        let batch = buffer.sample_batch(5);
        assert!(batch.is_some());

        let batch = batch.unwrap();
        assert_eq!(batch.states.len(), 5);
        assert_eq!(batch.actions.len(), 5);
        assert_eq!(batch.rewards.len(), 5);
        assert_eq!(batch.next_states.len(), 5);
        assert_eq!(batch.dones.len(), 5);
    }

    // ==================== Data-integrity tests (audit 2026-11-11) ====================
    //
    // Module context (live-legacy, review ruling R6): ReplayBuffer is LIVE for
    // the `--model metis` paper path (and mock_env test helpers), so its ring
    // invariants deserve the same data-integrity pins as the hybrid buffers.
    // Note: ReplayBuffer has no clear() method — clear-reuse is not
    // applicable. tests/test_training.rs already pins sample()'s min-clamp
    // and the empty-buffer None; these tests pin the rest.

    /// f32 bits (u32) of a slice — f32 `==` would let -0.0 / +0.0 corruption
    /// and partial writes pass unnoticed.
    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// Deterministic transition contents derived from a unique id (every
    /// field exactly representable in f32 from small-integer arithmetic).
    fn transition_of(id: usize) -> Transition {
        Transition {
            state: vec![
                id as f32,
                (id % 97) as f32 * 0.5,
                -(id as f32),
                0.25 + (id % 7) as f32 * 0.5,
            ],
            action: id % 10,
            reward: match id % 3 {
                0 => 0.0,
                1 => (id % 13) as f32 * 0.5,
                _ => -((id % 11) as f32) * 0.25,
            },
            next_state: vec![(id as f32) * 0.5, 0.0, -0.0, (id % 5) as f32],
            done: id.is_multiple_of(5),
        }
    }

    /// Assert a sampled batch row equals the canonical transition for `id`.
    fn assert_row_matches(batch: &TransitionBatch, row: usize, id: usize) {
        let expected = transition_of(id);
        assert_eq!(
            bits(&batch.states[row]),
            bits(&expected.state),
            "state id {}",
            id
        );
        assert_eq!(batch.actions[row], expected.action, "action id {}", id);
        assert_eq!(
            batch.rewards[row].to_bits(),
            expected.reward.to_bits(),
            "reward id {}",
            id
        );
        assert_eq!(
            bits(&batch.next_states[row]),
            bits(&expected.next_state),
            "next_state id {}",
            id
        );
        assert_eq!(batch.dones[row], expected.done, "done id {}", id);
    }

    /// Invariant (data loss): at the exact wrap boundaries (c-1, c, c+1, 2c,
    /// 2c+1 pushes) the buffer keeps exactly the last `capacity` pushes in
    /// FIFO order — the oldest k are evicted and never sampled again.
    /// (test_training.rs deleted the earlier capacity test when its
    /// eviction-order assertion was lost; this restores that pin.)
    #[test]
    fn test_replay_buffer_wrap_boundaries_overwrite_fifo() {
        const CAP: usize = 16;
        for &pushes in &[CAP - 1, CAP, CAP + 1, 2 * CAP, 2 * CAP + 1] {
            let mut buffer = ReplayBuffer::new(CAP);
            for id in 0..pushes {
                buffer.push(transition_of(id));
            }
            assert_eq!(buffer.len(), pushes.min(CAP), "len after {} pushes", pushes);
            assert_eq!(buffer.is_full(), pushes >= CAP);

            // sample() draws without replacement, so a batch of len is a
            // full, distinct read of live storage.
            let batch = buffer
                .sample_batch(pushes.min(CAP))
                .expect("batch == len must sample");
            let mut ids: Vec<usize> = batch.states.iter().map(|s| s[0] as usize).collect();
            for (row, &id) in ids.iter().enumerate() {
                assert_row_matches(&batch, row, id);
            }
            ids.sort_unstable();
            let expected: Vec<usize> = (pushes.saturating_sub(CAP)..pushes).collect();
            assert_eq!(ids, expected, "FIFO survivors, {} pushes", pushes);
        }
    }

    /// Invariant (corruption): every sampled transition must bit-equal the
    /// pushed transition it claims to be — no index aliasing, no partial
    /// writes — across many partial samples.
    #[test]
    fn test_replay_buffer_sampled_content_fidelity() {
        let mut buffer = ReplayBuffer::new(40);
        for id in 0..40 {
            buffer.push(transition_of(id));
        }
        for _ in 0..30 {
            let batch = buffer.sample_batch(7).expect("len >= batch_size");
            assert_eq!(batch.states.len(), 7);
            let mut ids: Vec<usize> = Vec::with_capacity(7);
            for row in 0..7 {
                let id = batch.states[row][0] as usize;
                assert_row_matches(&batch, row, id);
                ids.push(id);
            }
            let distinct: std::collections::HashSet<_> = ids.iter().collect();
            assert_eq!(distinct.len(), 7, "rows within a batch must be distinct");
        }
    }

    /// Invariant (sampling contract): `sample_batch` returns None when
    /// batch_size > len (the documented failure mode — never a panic or short
    /// batch) and returns ALL contents exactly once when batch_size == len.
    #[test]
    fn test_replay_buffer_sample_batch_contract() {
        let mut buffer = ReplayBuffer::new(10);
        for id in 0..10 {
            buffer.push(transition_of(id));
        }
        assert!(
            buffer.sample_batch(11).is_none(),
            "batch_size > len must be None"
        );
        let batch = buffer.sample_batch(10).expect("batch == len must sample");
        let mut ids: Vec<usize> = batch.states.iter().map(|s| s[0] as usize).collect();
        for (row, &id) in ids.iter().enumerate() {
            assert_row_matches(&batch, row, id);
        }
        ids.sort_unstable();
        assert_eq!(
            ids,
            (0..10).collect::<Vec<usize>>(),
            "full coverage, once each"
        );
    }

    /// Invariant (edges): capacity 1 and 2 keep exactly the newest
    /// transition(s); the oldest is evicted as soon as the buffer is full.
    #[test]
    fn test_replay_buffer_capacity_one_and_two() {
        let mut one = ReplayBuffer::new(1);
        one.push(transition_of(0));
        one.push(transition_of(1));
        assert_eq!(one.len(), 1);
        assert!(one.is_full());
        assert!(one.sample_batch(2).is_none(), "batch > len must be None");
        let batch = one.sample_batch(1).expect("batch == len must sample");
        assert_row_matches(&batch, 0, 1); // id 0 must be gone

        let mut two = ReplayBuffer::new(2);
        for id in 0..3 {
            two.push(transition_of(id));
        }
        assert_eq!(two.len(), 2);
        assert!(two.is_full());
        let batch = two.sample_batch(2).expect("batch == len must sample");
        let mut ids: Vec<usize> = batch.states.iter().map(|s| s[0] as usize).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2], "oldest id 0 must be evicted");
    }
}
