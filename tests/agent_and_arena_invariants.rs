//! Edge-case, adversarial stress, determinism, and invariant tests for Aegis-MM and the Arena.

use aegis_mm::agent::MarketMaker;
use aegis_mm::agent::aegis::{AegisConfig, AegisMm};
use aegis_mm::arena::{TournamentConfig, run_tournament};
use aegis_mm::market::ScenarioProfile;
use aegis_mm::types::{AccountState, BookSnapshot, Fill, Level2, Side};

#[test]
fn aegis_handles_empty_one_sided_and_single_tick_spread_books() {
    let mut agent = AegisMm::new(
        1,
        AegisConfig {
            q_max: 1,
            quote_qty: 4,
            ..AegisConfig::default()
        },
    );
    let flat = AccountState::default();

    // 1. Empty book edge case (no bids, no asks, no last trade).
    let empty = BookSnapshot {
        timestamp: 0,
        bids: vec![],
        asks: vec![],
        last_trade_price: None,
        last_trade_qty: 0,
        last_trade_side: None,
        step_buy_volume: 0,
        step_sell_volume: 0,
        step_trade_count: 0,
    };
    let q0 = agent.on_tick(&empty, &flat, &[]);
    assert!(q0.bid_qty <= 1 && q0.ask_qty <= 1);
    if let (Some(b), Some(a)) = (q0.bid_price, q0.ask_price) {
        assert!(b < a);
    }

    // 2. Single-tick spread (bid=1000, ask=1001) + maxed long inventory (inv=+1 == q_max).
    let tight = BookSnapshot {
        timestamp: 1,
        bids: vec![Level2 {
            price: 1000,
            total_qty: 10,
            order_count: 1,
        }],
        asks: vec![Level2 {
            price: 1001,
            total_qty: 10,
            order_count: 1,
        }],
        last_trade_price: Some(1000),
        last_trade_qty: 2,
        last_trade_side: Some(Side::Ask),
        step_buy_volume: 0,
        step_sell_volume: 2,
        step_trade_count: 1,
    };
    let max_long = AccountState {
        inventory: 1,
        ..AccountState::default()
    };
    let q1 = agent.on_tick(&tight, &max_long, &[]);
    assert_eq!(q1.bid_qty, 0, "Must never bid when inventory == q_max");
    assert!(q1.ask_qty <= 2 && max_long.inventory - q1.ask_qty >= -1);
    if let Some(ap) = q1.ask_price {
        assert!(ap > 1000, "PostOnly ask must not cross best bid");
    }
}

#[test]
fn extreme_toxic_shock_triggers_derisk_circuit_breaker() {
    let mut agent = AegisMm::new(1, AegisConfig::default());
    let mut acct = AccountState {
        inventory: 12,
        ..AccountState::default()
    };

    // Simulate repeated adverse fills (we bought at 10_000 while price crashes to 9_960)
    // plus massive one-sided sell volume on public tape.
    for t in 0..25u64 {
        let price = 10_000 - (t as i64) * 2;
        let snap = BookSnapshot {
            timestamp: t,
            bids: vec![Level2 {
                price: price - 1,
                total_qty: 5,
                order_count: 1,
            }],
            asks: vec![Level2 {
                price: price + 2,
                total_qty: 30,
                order_count: 3,
            }],
            last_trade_price: Some(price),
            last_trade_qty: 10,
            last_trade_side: Some(Side::Ask),
            step_buy_volume: 0,
            step_sell_volume: 20,
            step_trade_count: 8,
        };
        let fill = Fill {
            timestamp: t,
            maker_order_id: t + 1,
            taker_order_id: t + 100,
            maker_id: 1,
            taker_id: 103,
            taker_side: Side::Ask, // toxic seller hit our bid
            price: price + 3,
            qty: 4,
            maker_fee_micros: 0,
            taker_fee_micros: 0,
        };
        let intent = agent.on_tick(&snap, &acct, &[fill]);
        if agent.circuit_breaker_trips() > 0 {
            assert_eq!(
                intent.bid_qty, 0,
                "DeRiskOnly must shut off inventory-increasing bids when long"
            );
        }
        acct.inventory = (acct.inventory - 1).max(1);
    }

    assert!(
        agent.circuit_breaker_trips() > 0,
        "Sustained toxic crash must trigger DeRiskOnly circuit breaker"
    );
    assert!(agent.last_toxicity() > 0.75);
}

#[test]
fn deterministic_bit_for_bit_reproducibility() {
    let cfg = TournamentConfig {
        seed: 99_887_766,
        steps: 1_000,
        profile: ScenarioProfile::DynamicAdversarialMix,
        ..TournamentConfig::default()
    };
    let r1 = run_tournament(&cfg).expect("Run 1 failed");
    let r2 = run_tournament(&cfg).expect("Run 2 failed");

    assert!(r1.invariants.all_passed());
    assert_eq!(r1.total_exchange_fills, r2.total_exchange_fills);
    for (a, b) in r1.agents.iter().zip(r2.agents.iter()) {
        assert_eq!(a.final_equity_ticks.to_bits(), b.final_equity_ticks.to_bits());
        assert_eq!(a.total_volume, b.total_volume);
        assert_eq!(a.final_inventory, b.final_inventory);
    }
}

#[test]
fn adversarial_stress_and_out_of_sample_generalization_invariants() {
    // 1. Stress Gauntlet & Flash Crash must hold all exchange + risk invariants.
    for profile in [
        ScenarioProfile::PredatorGauntlet,
        ScenarioProfile::FlashCrashStress,
        ScenarioProfile::CalmBaseline,
    ] {
        let res = run_tournament(&TournamentConfig {
            seed: 42_4242,
            steps: 1_500,
            q_max: 16,
            profile,
            ..TournamentConfig::default()
        })
        .expect("Stress tournament failed");

        assert!(
            res.invariants.all_passed(),
            "Invariant violation in {:?}: {:?}",
            profile,
            res.invariants
        );
        for ag in &res.agents {
            assert!(
                ag.max_abs_inventory <= 16,
                "{} breached Q_max=16: {}",
                ag.name,
                ag.max_abs_inventory
            );
        }
    }

    // 2. Out-of-sample generalization over 10 unseen seeds in DynamicAdversarialMix.
    let mut aegis_sharpe_sum = 0.0;
    let mut vanilla_sharpe_sum = 0.0;
    let mut naive_sharpe_sum = 0.0;
    let mut aegis_pnl_sum = 0.0;
    let mut naive_pnl_sum = 0.0;

    for i in 0..10u64 {
        let res = run_tournament(&TournamentConfig {
            seed: 10_000 + i * 1_009,
            steps: 1_500,
            profile: ScenarioProfile::DynamicAdversarialMix,
            ..TournamentConfig::default()
        })
        .expect("OOS run failed");
        assert!(res.invariants.all_passed());

        aegis_pnl_sum += res.agents[0].final_equity_ticks;
        naive_pnl_sum += res.agents[2].final_equity_ticks;
        aegis_sharpe_sum += res.agents[0].sharpe_annualized;
        vanilla_sharpe_sum += res.agents[1].sharpe_annualized;
        naive_sharpe_sum += res.agents[2].sharpe_annualized;
    }

    assert!(
        aegis_sharpe_sum > vanilla_sharpe_sum,
        "Aegis Sharpe sum ({aegis_sharpe_sum:.2}) must exceed VanillaAS ({vanilla_sharpe_sum:.2})"
    );
    assert!(
        aegis_sharpe_sum > naive_sharpe_sum,
        "Aegis Sharpe sum ({aegis_sharpe_sum:.2}) must exceed NaiveMM ({naive_sharpe_sum:.2})"
    );
    assert!(
        aegis_pnl_sum > naive_pnl_sum,
        "Aegis PnL sum ({aegis_pnl_sum:.2}) must exceed NaiveMM ({naive_pnl_sum:.2})"
    );
}
