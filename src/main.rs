//! CLI runner for the Aegis-MM Adversarial Market-Making Tournament & Benchmarks.

use std::env;
use std::path::PathBuf;
use std::process;

use aegis_mm::arena::{TournamentConfig, run_tournament};
use aegis_mm::market::ScenarioProfile;
use aegis_mm::telemetry::{MultiSeedSummary, print_console_report, write_reports};

struct CliArgs {
    seed: u64,
    steps: u64,
    profile: ScenarioProfile,
    oos_seeds: usize,
    out_dir: PathBuf,
}

fn parse_args() -> CliArgs {
    let mut cfg = CliArgs {
        seed: 2026_12_06,
        steps: 3_000,
        profile: ScenarioProfile::DynamicAdversarialMix,
        oos_seeds: 20,
        out_dir: PathBuf::from("reports"),
    };

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                i += 1;
                cfg.seed = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(cfg.seed);
            }
            "--steps" => {
                i += 1;
                cfg.steps = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(cfg.steps);
            }
            "--scenario" => {
                i += 1;
                if let Some(s) = args.get(i).and_then(|v| ScenarioProfile::from_str(v)) {
                    cfg.profile = s;
                }
            }
            "--oos-seeds" => {
                i += 1;
                cfg.oos_seeds = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(cfg.oos_seeds);
            }
            "--out-dir" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    cfg.out_dir = PathBuf::from(p);
                }
            }
            "--help" | "-h" => {
                println!(
                    "Usage: aegis-mm [--seed N] [--steps N] [--scenario mix|calm|gauntlet|flash] [--oos-seeds N] [--out-dir DIR]"
                );
                process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }
    cfg
}

fn run_oos_validation(base_seed: u64, seed_count: usize, steps: u64, profile: ScenarioProfile) -> MultiSeedSummary {
    let mut aegis_pnl = 0.0;
    let mut vanilla_pnl = 0.0;
    let mut naive_pnl = 0.0;
    let mut aegis_sh = 0.0;
    let mut vanilla_sh = 0.0;
    let mut naive_sh = 0.0;
    let mut aegis_mk = 0.0;
    let mut vanilla_mk = 0.0;
    let mut naive_mk = 0.0;
    let mut wins_vanilla = 0usize;
    let mut wins_naive = 0usize;
    let mut all_ok = true;

    for k in 0..seed_count {
        let seed = base_seed.wrapping_add((k as u64 + 1) * 7919);
        let res = run_tournament(&TournamentConfig {
            seed,
            steps,
            profile,
            ..TournamentConfig::default()
        })
        .expect("Tournament execution failed");

        if !res.invariants.all_passed() {
            all_ok = false;
        }
        let a = &res.agents[0];
        let v = &res.agents[1];
        let n = &res.agents[2];

        aegis_pnl += a.final_equity_ticks;
        vanilla_pnl += v.final_equity_ticks;
        naive_pnl += n.final_equity_ticks;
        aegis_sh += a.sharpe_annualized;
        vanilla_sh += v.sharpe_annualized;
        naive_sh += n.sharpe_annualized;
        aegis_mk += a.avg_markout_5t_bps;
        vanilla_mk += v.avg_markout_5t_bps;
        naive_mk += n.avg_markout_5t_bps;

        if a.final_equity_ticks > v.final_equity_ticks {
            wins_vanilla += 1;
        }
        if a.final_equity_ticks > n.final_equity_ticks {
            wins_naive += 1;
        }
    }

    let denom = seed_count.max(1) as f64;
    MultiSeedSummary {
        profile_name: profile.name().to_string(),
        seed_count,
        steps_per_seed: steps,
        aegis_mean_pnl: aegis_pnl / denom,
        vanilla_mean_pnl: vanilla_pnl / denom,
        naive_mean_pnl: naive_pnl / denom,
        aegis_win_rate_vs_vanilla: wins_vanilla as f64 / denom,
        aegis_win_rate_vs_naive: wins_naive as f64 / denom,
        aegis_mean_markout_bps: aegis_mk / denom,
        vanilla_mean_markout_bps: vanilla_mk / denom,
        naive_mean_markout_bps: naive_mk / denom,
        aegis_mean_sharpe: aegis_sh / denom,
        vanilla_mean_sharpe: vanilla_sh / denom,
        naive_mean_sharpe: naive_sh / denom,
        all_invariants_passed: all_ok,
    }
}

fn main() {
    let args = parse_args();
    let cfg = TournamentConfig {
        seed: args.seed,
        steps: args.steps,
        profile: args.profile,
        ..TournamentConfig::default()
    };

    let res = match run_tournament(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Fatal arena error: {e}");
            process::exit(1);
        }
    };

    let mc = if args.oos_seeds > 0 {
        Some(run_oos_validation(args.seed, args.oos_seeds, 2_000, args.profile))
    } else {
        None
    };

    print_console_report(&res, mc.as_ref());

    match write_reports(&args.out_dir, &res, mc.as_ref()) {
        Ok((json_path, html_path)) => {
            println!("  Artifacts generated:");
            println!("    - JSON Metrics   : {json_path}");
            println!("    - HTML Dashboard : {html_path}");
        }
        Err(e) => {
            eprintln!("Warning: could not write report files: {e}");
            process::exit(1);
        }
    }

    if !res.invariants.all_passed() || mc.as_ref().is_some_and(|m| !m.all_invariants_passed) {
        eprintln!("Invariant audit failed!");
        process::exit(1);
    }
}
