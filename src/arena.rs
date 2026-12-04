//! Multi-Agent Market-Making Tournament Arena & Benchmark Harness.
//!
//! Runs head-to-head simulations in a shared `LimitOrderBook`, rotating agent
//! quote priority each tick to eliminate ordering bias, measuring nanosecond
//! decision latencies, ground-truth 5-tick adverse selection markouts, Sharpe
//! ratios, max drawdowns, and verifying exchange + agent invariants every step.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use crate::agent::aegis::{AegisConfig, AegisMm};
use crate::agent::{MarketMaker, NaiveSymmetricMm, VanillaAvellanedaStoikovMm};
use crate::lob::LimitOrderBook;
use crate::market::{AdversarialMarket, MarketRegime, ScenarioProfile};
use crate::types::{
    AgentId, FeeSchedule, Fill, OrderRequest, OrderType, PriceTicks, Qty, Side, Timestamp,
};

#[derive(Debug, Clone)]
pub struct TournamentConfig {
    pub seed: u64,
    pub steps: u64,
    pub initial_price: f64,
    pub q_max: Qty,
    pub quote_qty: Qty,
    pub profile: ScenarioProfile,
    pub fees: FeeSchedule,
}

impl Default for TournamentConfig {
    fn default() -> Self {
        Self {
            seed: 2026_12_06,
            steps: 3_000,
            initial_price: 10_000.0,
            q_max: 24,
            quote_qty: 4,
            profile: ScenarioProfile::DynamicAdversarialMix,
            fees: FeeSchedule::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AgentMetrics {
    pub agent_id: AgentId,
    pub name: String,
    pub final_equity_ticks: f64,
    pub sharpe_step: f64,
    pub sharpe_annualized: f64,
    pub max_drawdown_ticks: f64,
    pub total_volume: Qty,
    pub fill_count: u64,
    pub maker_ratio: f64,
    pub final_inventory: Qty,
    pub max_abs_inventory: Qty,
    pub avg_abs_inventory: f64,
    pub avg_markout_5t_bps: f64,
    pub circuit_breaker_trips: u64,
    pub p50_latency_ns: u64,
    pub p95_latency_ns: u64,
    pub p99_latency_ns: u64,
    pub max_latency_ns: u64,
}

#[derive(Debug, Clone)]
pub struct StepTelemetry {
    pub step: Timestamp,
    pub regime: MarketRegime,
    pub fundamental: f64,
    pub aegis_equity: f64,
    pub vanilla_equity: f64,
    pub naive_equity: f64,
    pub aegis_inv: Qty,
    pub aegis_toxicity: f64,
    pub aegis_spread: Option<PriceTicks>,
}

#[derive(Debug, Clone)]
pub struct InvariantReport {
    pub ticks_verified: u64,
    pub conservation_violations: u64,
    pub crossed_book_violations: u64,
    pub inventory_bound_violations: u64,
    pub crossed_quote_violations: u64,
    pub self_trade_preventions: u64,
}

impl InvariantReport {
    pub fn all_passed(&self) -> bool {
        self.conservation_violations == 0
            && self.crossed_book_violations == 0
            && self.inventory_bound_violations == 0
            && self.crossed_quote_violations == 0
    }
}

#[derive(Debug, Clone)]
pub struct TournamentResult {
    pub config: TournamentConfig,
    pub agents: Vec<AgentMetrics>,
    pub invariants: InvariantReport,
    pub series: Vec<StepTelemetry>,
    pub total_exchange_fills: u64,
    pub wall_time_ms: f64,
}

struct PendingTruthMarkout {
    ts: Timestamp,
    agent_id: AgentId,
    maker_sign: f64,
    fill_price: PriceTicks,
    qty: Qty,
}

struct AgentTracker {
    equity_history: Vec<f64>,
    step_returns: Vec<f64>,
    latencies_ns: Vec<u64>,
    abs_inv_sum: i128,
    max_abs_inv: Qty,
    markout_weighted_sum: f64,
    markout_qty_sum: i64,
    recent_fills: Vec<Fill>,
}

impl AgentTracker {
    fn new(steps: usize) -> Self {
        Self {
            equity_history: Vec::with_capacity(steps),
            step_returns: Vec::with_capacity(steps),
            latencies_ns: Vec::with_capacity(steps),
            abs_inv_sum: 0,
            max_abs_inv: 0,
            markout_weighted_sum: 0.0,
            markout_qty_sum: 0,
            recent_fills: Vec::new(),
        }
    }
}

/// Runs a complete head-to-head tournament between Aegis-MM, VanillaAS-MM, and NaiveSymmetric-MM.
pub fn run_tournament(cfg: &TournamentConfig) -> Result<TournamentResult, String> {
    let wall_start = Instant::now();
    let mut lob = LimitOrderBook::new(cfg.fees);
    let mut market = AdversarialMarket::new(cfg.seed, cfg.initial_price, cfg.profile);
    market.register_participants(&mut lob);

    let mut agents: Vec<Box<dyn MarketMaker>> = vec![
        Box::new(AegisMm::new(
            1,
            AegisConfig {
                q_max: cfg.q_max,
                quote_qty: cfg.quote_qty,
                ..AegisConfig::default()
            },
        )),
        Box::new(VanillaAvellanedaStoikovMm::new(
            2,
            0.035,
            1.6,
            1.0,
            cfg.quote_qty,
            cfg.q_max,
        )),
        Box::new(NaiveSymmetricMm::new(3, 2, cfg.quote_qty, cfg.q_max)),
    ];

    let mut trackers: HashMap<AgentId, AgentTracker> = HashMap::new();
    for a in &agents {
        lob.register_agent(a.id());
        trackers.insert(a.id(), AgentTracker::new(cfg.steps as usize));
    }

    let mut fundamental_history: Vec<f64> = Vec::with_capacity(cfg.steps as usize);
    let mut truth_markouts: VecDeque<PendingTruthMarkout> = VecDeque::new();
    let mut series: Vec<StepTelemetry> = Vec::with_capacity(cfg.steps as usize);

    let mut invariants = InvariantReport {
        ticks_verified: 0,
        conservation_violations: 0,
        crossed_book_violations: 0,
        inventory_bound_violations: 0,
        crossed_quote_violations: 0,
        self_trade_preventions: 0,
    };

    // Seed initial passive liquidity before tick 0 so book starts two-sided.
    market.refresh_background_and_strip_spoofs(&mut lob);

    for step in 0..cfg.steps {
        lob.advance_time(step);
        lob.reset_step_tape();

        let mut step_info = market.advance_fundamental();
        fundamental_history.push(step_info.fundamental_price);

        // 1. Latency-arbitrage snipers probe stale resting quotes before MMs refresh.
        // We capture fills via LOB diff by running snipers and tracking fills via a helper.
        // Note: `run_snipers` submits IOC orders directly to `lob`; we collect fills by
        // inspecting account fill counts or let's wrap fill collection cleanly!
        let fills_before = lob.total_fills();
        let prev_accts: HashMap<AgentId, (i64, i128)> = agents
            .iter()
            .map(|a| {
                let st = lob.account(a.id());
                (a.id(), (st.inventory, st.cash_micros))
            })
            .collect();

        market.run_snipers(&mut lob, &mut step_info);
        if lob.total_fills() > fills_before {
            record_inferred_sniper_fills(
                step,
                &agents,
                &prev_accts,
                &lob,
                step_info.fundamental_price,
                &mut trackers,
                &mut truth_markouts,
            );
        }

        // 2. Refresh background passive anchor and strip previous-tick spoof orders.
        market.refresh_background_and_strip_spoofs(&mut lob);

        // 3. Rotate agent quote-submission order each step for zero priority bias.
        let n_agents = agents.len();
        let start_idx = (step as usize) % n_agents;
        let mut aegis_spread: Option<PriceTicks> = None;

        for offset in 0..n_agents {
            let idx = (start_idx + offset) % n_agents;
            let agent_id = agents[idx].id();
            let q_max = agents[idx].max_inventory();

            lob.cancel_all_for_agent(agent_id);
            let snapshot = lob.snapshot(5);
            let acct = lob.account(agent_id);
            let recent = {
                let tr = trackers.get_mut(&agent_id).unwrap();
                std::mem::take(&mut tr.recent_fills)
            };

            let t0 = Instant::now();
            let intent = agents[idx].on_tick(&snapshot, &acct, &recent);
            let elapsed_ns = t0.elapsed().as_nanos() as u64;
            trackers.get_mut(&agent_id).unwrap().latencies_ns.push(elapsed_ns);

            if agent_id == 1 {
                if let (Some(bp), Some(ap)) = (intent.bid_price, intent.ask_price) {
                    aegis_spread = Some(ap - bp);
                }
            }

            // Pre-trade invariant check: never emit crossed quotes.
            if let (Some(bp), Some(ap)) = (intent.bid_price, intent.ask_price) {
                if bp >= ap {
                    invariants.crossed_quote_violations += 1;
                }
            }

            if let (Some(bp), true) = (intent.bid_price, intent.bid_qty > 0) {
                if acct.inventory + intent.bid_qty > q_max {
                    invariants.inventory_bound_violations += 1;
                }
                let ack = lob.submit_order(OrderRequest {
                    agent_id,
                    side: Side::Bid,
                    order_type: OrderType::PostOnly,
                    price: bp,
                    qty: intent.bid_qty,
                });
                if ack.filled_qty > 0 {
                    for f in &ack.fills {
                        push_fill_to_trackers(f, &mut trackers, &mut truth_markouts);
                    }
                }
            }

            if let (Some(ap), true) = (intent.ask_price, intent.ask_qty > 0) {
                if acct.inventory - intent.ask_qty < -q_max {
                    invariants.inventory_bound_violations += 1;
                }
                let ack = lob.submit_order(OrderRequest {
                    agent_id,
                    side: Side::Ask,
                    order_type: OrderType::PostOnly,
                    price: ap,
                    qty: intent.ask_qty,
                });
                if ack.filled_qty > 0 {
                    for f in &ack.fills {
                        push_fill_to_trackers(f, &mut trackers, &mut truth_markouts);
                    }
                }
            }
        }

        // 4. Execute post-quote retail, toxic Hawkes sweeps, spoof layering, and whale slices.
        let prev_accts_post: HashMap<AgentId, (i64, i128)> = agents
            .iter()
            .map(|a| {
                let st = lob.account(a.id());
                (a.id(), (st.inventory, st.cash_micros))
            })
            .collect();
        let fills_before_post = lob.total_fills();
        market.run_post_quote_flow(&mut lob, &mut step_info);
        if lob.total_fills() > fills_before_post {
            record_inferred_sniper_fills(
                step,
                &agents,
                &prev_accts_post,
                &lob,
                step_info.fundamental_price,
                &mut trackers,
                &mut truth_markouts,
            );
        }

        // 5. Evaluate 5-tick ground-truth adverse selection markouts.
        while let Some(front) = truth_markouts.front() {
            if step.saturating_sub(front.ts) < 5 {
                break;
            }
            let item = truth_markouts.pop_front().unwrap();
            let markout = item.maker_sign * (step_info.fundamental_price - item.fill_price as f64);
            let markout_bps = (markout / item.fill_price as f64) * 10_000.0;
            if let Some(tr) = trackers.get_mut(&item.agent_id) {
                tr.markout_weighted_sum += markout_bps * (item.qty as f64);
                tr.markout_qty_sum += item.qty;
            }
        }

        // 6. Verify exchange invariants every single tick.
        invariants.ticks_verified += 1;
        if let Err(msg) = lob.verify_invariants() {
            if msg.contains("Crossed book") {
                invariants.crossed_book_violations += 1;
            } else {
                invariants.conservation_violations += 1;
            }
        }

        // 7. Record equity curves & inventory bounds.
        let mut eqs = [0.0f64; 3];
        for (i, a) in agents.iter().enumerate() {
            let st = lob.account(a.id());
            if st.inventory.abs() > a.max_inventory() {
                invariants.inventory_bound_violations += 1;
            }
            let eq = st.equity_ticks(step_info.fundamental_price);
            eqs[i] = eq;
            let tr = trackers.get_mut(&a.id()).unwrap();
            if let Some(&prev_eq) = tr.equity_history.last() {
                tr.step_returns.push(eq - prev_eq);
            }
            tr.equity_history.push(eq);
            tr.abs_inv_sum += st.inventory.abs() as i128;
            tr.max_abs_inv = tr.max_abs_inv.max(st.inventory.abs());
        }

        series.push(StepTelemetry {
            step,
            regime: step_info.regime,
            fundamental: step_info.fundamental_price,
            aegis_equity: eqs[0],
            vanilla_equity: eqs[1],
            naive_equity: eqs[2],
            aegis_inv: lob.account(1).inventory,
            aegis_toxicity: agents[0].last_toxicity(),
            aegis_spread,
        });
    }

    invariants.self_trade_preventions = lob.self_trade_preventions();

    let mut metrics = Vec::with_capacity(agents.len());
    for a in &agents {
        let acct = lob.account(a.id());
        let tr = trackers.get(&a.id()).unwrap();
        let final_eq = *tr.equity_history.last().unwrap_or(&0.0);
        let sharpe_step = compute_sharpe(&tr.step_returns);
        let sharpe_annualized = sharpe_step * (252.0f64 * 390.0).sqrt();
        let max_dd = compute_max_drawdown(&tr.equity_history);
        let maker_ratio = if acct.total_volume > 0 {
            acct.maker_volume as f64 / acct.total_volume as f64
        } else {
            1.0
        };
        let avg_abs_inv = tr.abs_inv_sum as f64 / (cfg.steps.max(1) as f64);
        let avg_markout_5t_bps = if tr.markout_qty_sum > 0 {
            tr.markout_weighted_sum / (tr.markout_qty_sum as f64)
        } else {
            0.0
        };

        let mut sorted_lat = tr.latencies_ns.clone();
        sorted_lat.sort_unstable();
        let p50 = percentile(&sorted_lat, 0.50);
        let p95 = percentile(&sorted_lat, 0.95);
        let p99 = percentile(&sorted_lat, 0.99);
        let max_l = *sorted_lat.last().unwrap_or(&0);

        metrics.push(AgentMetrics {
            agent_id: a.id(),
            name: a.name().to_string(),
            final_equity_ticks: final_eq,
            sharpe_step,
            sharpe_annualized,
            max_drawdown_ticks: max_dd,
            total_volume: acct.total_volume,
            fill_count: acct.fill_count,
            maker_ratio,
            final_inventory: acct.inventory,
            max_abs_inventory: tr.max_abs_inv,
            avg_abs_inventory: avg_abs_inv,
            avg_markout_5t_bps,
            circuit_breaker_trips: a.circuit_breaker_trips(),
            p50_latency_ns: p50,
            p95_latency_ns: p95,
            p99_latency_ns: p99,
            max_latency_ns: max_l,
        });
    }

    Ok(TournamentResult {
        config: cfg.clone(),
        agents: metrics,
        invariants,
        series,
        total_exchange_fills: lob.total_fills(),
        wall_time_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
    })
}

fn push_fill_to_trackers(
    fill: &Fill,
    trackers: &mut HashMap<AgentId, AgentTracker>,
    truth_markouts: &mut VecDeque<PendingTruthMarkout>,
) {
    if let Some(tr) = trackers.get_mut(&fill.maker_id) {
        tr.recent_fills.push(*fill);
        truth_markouts.push_back(PendingTruthMarkout {
            ts: fill.timestamp,
            agent_id: fill.maker_id,
            maker_sign: -fill.taker_side.sign() as f64,
            fill_price: fill.price,
            qty: fill.qty,
        });
    }
}

fn record_inferred_sniper_fills(
    step: Timestamp,
    agents: &[Box<dyn MarketMaker>],
    prev_accts: &HashMap<AgentId, (i64, i128)>,
    lob: &LimitOrderBook,
    fallback_price: f64,
    trackers: &mut HashMap<AgentId, AgentTracker>,
    truth_markouts: &mut VecDeque<PendingTruthMarkout>,
) {
    for a in agents {
        let aid = a.id();
        let (prev_inv, prev_cash) = prev_accts[&aid];
        let cur = lob.account(aid);
        let d_inv = cur.inventory - prev_inv;
        if d_inv != 0 {
            let d_cash = cur.cash_micros - prev_cash;
            // Effective average fill price from exact integer cash change (ignoring ~1bps rebate noise).
            let approx_p = ((-d_cash as f64 / crate::types::CASH_SCALE as f64) / (d_inv as f64))
                .round()
                .max(1.0) as PriceTicks;
            let fill_p = if approx_p > 0 && (approx_p as f64 - fallback_price).abs() < 500.0 {
                approx_p
            } else {
                fallback_price.round().max(1.0) as PriceTicks
            };
            let taker_side = if d_inv > 0 { Side::Ask } else { Side::Bid };
            let qty = d_inv.abs();
            let synthetic_fill = Fill {
                timestamp: step,
                maker_order_id: 0,
                taker_order_id: 0,
                maker_id: aid,
                taker_id: 999,
                taker_side,
                price: fill_p,
                qty,
                maker_fee_micros: 0,
                taker_fee_micros: 0,
            };
            push_fill_to_trackers(&synthetic_fill, trackers, truth_markouts);
        }
    }
}

fn compute_sharpe(returns: &[f64]) -> f64 {
    if returns.len() < 2 {
        return 0.0;
    }
    let n = returns.len() as f64;
    let mean = returns.iter().sum::<f64>() / n;
    let var = returns
        .iter()
        .map(|&r| (r - mean) * (r - mean))
        .sum::<f64>()
        / (n - 1.0);
    let std = var.sqrt();
    if std < 1e-12 {
        0.0
    } else {
        mean / std
    }
}

fn compute_max_drawdown(equity: &[f64]) -> f64 {
    let mut peak = f64::NEG_INFINITY;
    let mut max_dd = 0.0f64;
    for &eq in equity {
        if eq > peak {
            peak = eq;
        }
        let dd = peak - eq;
        if dd > max_dd {
            max_dd = dd;
        }
    }
    max_dd
}

fn percentile(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
