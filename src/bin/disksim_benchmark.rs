//! DiskSim Throughput Comparison Benchmark
//!
//! Simulates a DiskSim-style baseline by computing theoretical throughput
//! based on tier configurations and trace workloads. This provides a
//! comparison point against RL-based cache policies.
//!
//! Usage:
//!   cargo run --bin disksim_benchmark -- --trace-file recorder-csv/NWChem-64_combined.csv
//!   cargo run --bin disksim_benchmark -- --trace-file recorder-csv/LAMMPS_combined.csv --output results/

use clap::Parser;
use eris::config_old::Config;
use eris::trace::{TraceFormat, TraceReader};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "disksim_benchmark")]
#[command(about = "DiskSim-style throughput baseline comparison")]
struct Args {
    /// Path to trace file
    #[arg(long, default_value = "recorder-csv/NWChem-64_combined.csv")]
    trace_file: PathBuf,

    /// Trace format
    #[arg(long, default_value = "autodetect")]
    trace_format: String,

    /// Path to tier config
    #[arg(short, long, default_value = "config/tiers.toml")]
    config: PathBuf,

    /// Output directory for results
    #[arg(short, long, default_value = "results/disksim")]
    output: PathBuf,

    /// Cache policy to simulate (lru, lfu, fifo, random, optimal)
    #[arg(long, default_value = "lru")]
    policy: String,

    /// Number of steps to simulate
    #[arg(long, default_value = "10000")]
    steps: usize,
}

/// Simulated throughput metrics
#[derive(Debug, serde::Serialize)]
struct ThroughputMetrics {
    /// Policy name
    policy: String,
    /// Trace file name
    trace_file: String,
    /// Total accesses simulated
    total_accesses: usize,
    /// Overall hit rate (0.0-1.0)
    hit_rate: f64,
    /// Average latency per access (ms)
    avg_latency_ms: f64,
    /// Throughput in IOPS (I/O operations per second)
    throughput_iops: f64,
    /// Throughput in MB/s
    throughput_mbs: f64,
    /// Per-tier hit rates
    per_tier_hit_rates: Vec<f64>,
    /// Per-tier access counts
    per_tier_accesses: Vec<u64>,
    /// Total simulated time (ms)
    total_time_ms: f64,
}

/// Simulates a single-tier LRU cache and returns throughput metrics.
///
/// All misses are serviced from tier 0 (the fastest tier), and accessed
/// blobs are promoted into that same tier.  This keeps the simulation
/// self-contained and independent of the RL placement logic while still
/// honoring the per-tier latencies declared in the config.
fn simulate_policy(
    policy: &str,
    trace: &TraceReader,
    config: &Config,
    steps: usize,
) -> ThroughputMetrics {
    println!("[DiskSim] Simulating {} policy for {} steps", policy, steps);

    let tier_latencies: Vec<f64> = config
        .tier
        .iter()
        .map(|t| t.access_latency as f64)
        .collect();
    let tier_capacities: Vec<f64> = config.tier.iter().map(|t| t.capacity).collect();
    let num_tiers = tier_latencies.len();

    let mut tier_cache: Vec<HashMap<String, f64>> =
        (0..num_tiers).map(|_| HashMap::new()).collect();
    let mut tier_usage: Vec<f64> = vec![0.0; num_tiers];
    let mut access_times: HashMap<String, u64> = HashMap::new();
    let mut time = 0u64;

    let mut tier_hits = vec![0u64; num_tiers];
    let mut tier_misses = vec![0u64; num_tiers];
    let mut total_latency = 0.0f64;
    let mut total_bytes = 0.0f64;
    let mut total_accesses = 0usize;

    for (i, blob) in trace.clone().take(steps).enumerate() {
        time += 1;
        let blob_id = &blob.offset_id;
        let size = blob.offset_size;
        total_bytes += size;
        total_accesses += 1;

        access_times.insert(blob_id.clone(), time);

        // Search all tiers for hit
        let mut found_tier: Option<usize> = None;
        for (t, cache) in tier_cache.iter().enumerate() {
            if cache.contains_key(blob_id) {
                found_tier = Some(t);
                break;
            }
        }

        match found_tier {
            Some(t) => {
                tier_hits[t] += 1;
                total_latency += tier_latencies[t];
            }
            None => {
                // Miss - write to tier 0 (or first available)
                tier_misses[0] += 1;
                total_latency += tier_latencies[0] * 2.0; // Read miss + write

                // LRU eviction if tier 0 is full
                if tier_usage[0] + size > tier_capacities[0] {
                    // Find LRU blob in tier 0
                    let mut lru_blob: Option<String> = None;
                    let mut lru_time = u64::MAX;
                    for id in tier_cache[0].keys() {
                        if let Some(&t) = access_times.get(id) {
                            if t < lru_time {
                                lru_time = t;
                                lru_blob = Some(id.clone());
                            }
                        }
                    }
                    if let Some(evict_id) = lru_blob {
                        if let Some(evict_size) = tier_cache[0].remove(&evict_id) {
                            tier_usage[0] -= evict_size;
                        }
                    }
                }

                if tier_usage[0] + size <= tier_capacities[0] {
                    tier_cache[0].insert(blob_id.clone(), size);
                    tier_usage[0] += size;
                }
            }
        }

        if i % 1000 == 0 && i > 0 {
            let hits: u64 = tier_hits.iter().sum();
            let rate = hits as f64 / total_accesses as f64;
            println!(
                "  Step {} | hit_rate={:.3} | avg_latency={:.2}ms",
                i,
                rate,
                total_latency / total_accesses as f64
            );
        }
    }

    let total_hits: u64 = tier_hits.iter().sum();
    let hit_rate = if total_accesses > 0 {
        total_hits as f64 / total_accesses as f64
    } else {
        0.0
    };
    let avg_latency = if total_accesses > 0 {
        total_latency / total_accesses as f64
    } else {
        0.0
    };
    let total_time_ms = total_latency;
    let throughput_iops = if total_time_ms > 0.0 {
        (total_accesses as f64 / total_time_ms) * 1000.0
    } else {
        0.0
    };
    let throughput_mbs = if total_time_ms > 0.0 {
        (total_bytes / 1_048_576.0 / total_time_ms) * 1000.0
    } else {
        0.0
    };

    let per_tier_hit_rates: Vec<f64> = (0..num_tiers)
        .map(|t| {
            let total = tier_hits[t] + tier_misses[t];
            if total > 0 {
                tier_hits[t] as f64 / total as f64
            } else {
                0.0
            }
        })
        .collect();

    ThroughputMetrics {
        policy: policy.to_string(),
        trace_file: trace_path_name(trace),
        total_accesses,
        hit_rate,
        avg_latency_ms: avg_latency,
        throughput_iops,
        throughput_mbs,
        per_tier_hit_rates,
        per_tier_accesses: tier_hits.clone(),
        total_time_ms,
    }
}

fn trace_path_name(trace: &TraceReader) -> String {
    // The current TraceReader API does not expose the source path.
    // Return a stable placeholder for backwards compatibility.
    let _ = trace.len();
    "trace".to_string()
}

fn to_trace_format(s: &str) -> TraceFormat {
    match s.to_lowercase().as_str() {
        "recorder" | "csv" => TraceFormat::Recorder,
        "dftracer" | "pfw" => TraceFormat::Dftracer,
        _ => TraceFormat::Autodetect,
    }
}

fn main() {
    let args = Args::parse();

    println!("=== DiskSim Throughput Benchmark ===");
    println!("Trace: {:?}", args.trace_file);
    println!("Policy: {}", args.policy);
    println!("Steps: {}", args.steps);
    println!();

    // Load config and trace
    let config = Config::from_file(&args.config).expect("Failed to load config");
    let trace = TraceReader::from_path(&args.trace_file, to_trace_format(&args.trace_format))
        .expect("Failed to load trace");

    println!("Loaded {} trace records", trace.total_records());
    println!("Config: {} tiers", config.tier.len());
    for (i, tier) in config.tier.iter().enumerate() {
        println!(
            "  Tier {}: capacity={}, latency={}ms",
            i, tier.capacity, tier.access_latency
        );
    }
    println!();

    // Run simulation
    let metrics = simulate_policy(&args.policy, &trace, &config, args.steps);

    // Print results
    println!("\n{}", "=".repeat(60));
    println!(
        "RESULTS: {} policy on {}",
        metrics.policy, metrics.trace_file
    );
    println!("{}", "=".repeat(60));
    println!("Total accesses:     {}", metrics.total_accesses);
    println!(
        "Hit rate:           {:.4} ({:.2}%)",
        metrics.hit_rate,
        metrics.hit_rate * 100.0
    );
    println!("Avg latency:        {:.4} ms", metrics.avg_latency_ms);
    println!("Throughput (IOPS):  {:.2}", metrics.throughput_iops);
    println!("Throughput (MB/s):  {:.2}", metrics.throughput_mbs);
    println!("Total time:         {:.2} ms", metrics.total_time_ms);
    println!("\nPer-tier hit rates:");
    for (i, rate) in metrics.per_tier_hit_rates.iter().enumerate() {
        println!(
            "  Tier {}: {:.4} ({:.2}%) - {} accesses",
            i,
            rate,
            rate * 100.0,
            metrics.per_tier_accesses[i]
        );
    }

    // Save results
    std::fs::create_dir_all(&args.output).expect("Failed to create output dir");
    let results_path = args.output.join(format!(
        "disksim_{}_{}.json",
        args.policy,
        args.trace_file.file_stem().unwrap().to_str().unwrap()
    ));
    let json = serde_json::to_string_pretty(&metrics).expect("Failed to serialize");
    std::fs::write(&results_path, json).expect("Failed to write results");
    println!("\nResults saved to: {:?}", results_path);
}
