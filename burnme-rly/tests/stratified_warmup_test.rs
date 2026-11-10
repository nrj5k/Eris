// SWEEP (2026-11-10, decision #5): disabled — review finding F4 (stratified-warmup subsystem is test-only; body preserved below)
// NOTE: warmup wiring in burnme-rly/src/lib.rs and buffer fill methods were NOT disabled
// because production code still calls fill_with_strategy (coordinator.rs:281, hybrid_buffer.rs:481).
// This test file is stubbed to a compilable, test-free harness.

// use burnme_rly::{CpuRingBuffer, WarmupConfig, WarmupStrategy};

// /// Calculate coverage metric: fraction of [0,1] bins with samples
// fn calculate_coverage(buffer: &CpuRingBuffer, num_bins: usize) -> f32 {
//     if buffer.is_empty() {
//         return 0.0;
//     }
//
//     // Sample states from buffer
//     let samples: Vec<f32> = (0..buffer.len().min(1000))
//         .filter_map(|_| buffer.sample(1))
//         .flat_map(|transitions| transitions.into_iter().flat_map(|trans| trans.state))
//         .collect();
//
//     if samples.is_empty() {
//         return 0.0;
//     }
//
//     // Count bins with samples
//     let mut bins = vec![false; num_bins];
//     for value in samples {
//         let bin = ((value + 1.0) / 2.0 * (num_bins - 1) as f32) as usize;
//         let bin = bin.min(num_bins - 1);
//         bins[bin] = true;
//     }
//
//     let covered_bins = bins.iter().filter(|&&b| b).count();
//     covered_bins as f32 / num_bins as f32
// }
//
// #[test]
// fn test_stratified_vs_random_coverage() {
//     let action_dim = 10;
//     let state_dim = 20;
//     let num_transitions = 800; // Same total for fair comparison
//
//     // Create random warmup buffer
//     let mut random_buffer = CpuRingBuffer::new(1000);
//     random_buffer.fill_random(num_transitions, action_dim, state_dim);
//
//     // Create stratified warmup buffer (100 per stratum * 8 strata = 800)
//     let mut stratified_buffer = CpuRingBuffer::new(1000);
//     let strat_config =
//         WarmupConfig::new(action_dim, state_dim).with_strategy(WarmupStrategy::stratified(100));
//     stratified_buffer.fill_stratified(&strat_config);
//
//     // Calculate coverage
//     let num_bins = 20;
//     let random_coverage = calculate_coverage(&random_buffer, num_bins);
//     let stratified_coverage = calculate_coverage(&stratified_buffer, num_bins);
//
//     println!("Random coverage: {:.2}", random_coverage);
//     println!("Stratified coverage: {:.2}", stratified_coverage);
//
//     // Stratified should have equal or better coverage
//     assert!(
//         stratified_coverage >= random_coverage * 0.9, // Allow 10% tolerance
//         "Stratified coverage ({:.2}) should be close to random ({:.2})",
//         stratified_coverage,
//         random_coverage
//     );
// }
//
// #[test]
// fn test_zipfian_warmup() {
//     let action_dim = 100;
//     let state_dim = 20;
//
//     let mut buffer = CpuRingBuffer::new(1000);
//     let config =
//         WarmupConfig::new(action_dim, state_dim).with_strategy(WarmupStrategy::zipfian(500));
//
//     buffer.fill_stratified(&config);
//
//     // Sample and check action distribution
//     let mut action_counts = vec![0usize; action_dim];
//     for _ in 0..100 {
//         if let Some(transitions) = buffer.sample(1) {
//             if let Some(trans) = transitions.into_iter().next() {
//                 if trans.action < action_dim {
//                     action_counts[trans.action] += 1;
//                 }
//             }
//         }
//     }
//
//     // Zipfian: first few actions should be more frequent
//     let hot_actions: usize = action_counts.iter().take(10).sum();
//     let cold_actions: usize = action_counts.iter().skip(10).sum();
//
//     println!("Hot actions (0-9): {}", hot_actions);
//     println!("Cold actions (10+): {}", cold_actions);
//
//     // Hot items should have more samples than cold (on average)
//     assert!(
//         hot_actions > cold_actions / 2,
//         "Zipfian should favor hot actions"
//     );
// }
//
// #[test]
// fn test_coordinator_integration() {
//     // This test verifies the coordinator can be configured with stratified warmup
//     use burnme_rly::TrainingConfig;
//
//     let config =
//         TrainingConfig::new(100, 500, 32).with_warmup_strategy(WarmupStrategy::stratified(50));
//
//     match &config.warmup_strategy {
//         WarmupStrategy::Stratified {
//             samples_per_stratum,
//         } => {
//             assert_eq!(*samples_per_stratum, 50);
//         }
//         _ => panic!("Expected Stratified strategy"),
//     }
//
//     // Verify warmup_config generation
//     let warmup_config = config.warmup_config(10, 20);
//     assert_eq!(warmup_config.action_dim, 10);
//     assert_eq!(warmup_config.state_dim, 20);
// }
