//! Dynamic Adversarial Market Simulator & Opposing Order-Flow Generators.
//!
//! Models a latent fundamental price process with stochastic volatility, Poisson
//! jump shocks, and a Markov-switching regime state machine featuring:
//! - Uninformed Poisson noise traders
//! - Informed latency-arbitrage snipers
//! - Hawkes-excited directional sweep predators & spoofers
//! - Flash-crash liquidity shocks
//! - Institutional TWAP/VWAP whale slicing

use crate::lob::LimitOrderBook;
use crate::rng::DeterministicRng;
use crate::types::{AgentId, OrderId, OrderRequest, OrderType, PriceTicks, Side};

/// Distinct market microstructure regimes evaluated in the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarketRegime {
    CalmPoisson,
    InformedSniper,
    ToxicHawkesSweep,
    FlashShock,
    MeanRevertingWhale,
}

impl MarketRegime {
    pub fn name(self) -> &'static str {
        match self {
            MarketRegime::CalmPoisson => "CalmPoisson",
            MarketRegime::InformedSniper => "InformedSniper",
            MarketRegime::ToxicHawkesSweep => "ToxicHawkesSweep",
            MarketRegime::FlashShock => "FlashShock",
            MarketRegime::MeanRevertingWhale => "MeanRevertingWhale",
        }
    }
}

/// Scenario profile controlling how regimes are sequenced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenarioProfile {
    /// Dynamic Markov-switching stress mix across all 5 regimes.
    DynamicAdversarialMix,
    /// Pure calm market baseline.
    CalmBaseline,
    /// Sustained informed sniper + Hawkes sweep attack.
    PredatorGauntlet,
    /// Rapid volatility shocks & dislocations.
    FlashCrashStress,
}

impl ScenarioProfile {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "mix" | "dynamic" | "adversarial" => Some(Self::DynamicAdversarialMix),
            "calm" | "baseline" => Some(Self::CalmBaseline),
            "gauntlet" | "predator" | "toxic" => Some(Self::PredatorGauntlet),
            "flash" | "shock" | "crash" => Some(Self::FlashCrashStress),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::DynamicAdversarialMix => "DynamicAdversarialMix",
            Self::CalmBaseline => "CalmBaseline",
            Self::PredatorGauntlet => "PredatorGauntlet",
            Self::FlashCrashStress => "FlashCrashStress",
        }
    }
}

/// Reserved agent IDs for non-MM market participants.
pub const AGENT_BG_LIQUIDITY: AgentId = 100;
pub const AGENT_NOISE_TRADER: AgentId = 101;
pub const AGENT_INFORMED_SNIPER: AgentId = 102;
pub const AGENT_TOXIC_SWEEPER: AgentId = 103;
pub const AGENT_WHALE_ALGO: AgentId = 104;

/// Telemetry returned for each simulated market step.
#[derive(Debug, Clone)]
pub struct MarketStepInfo {
    pub regime: MarketRegime,
    pub fundamental_price: f64,
    pub true_sigma: f64,
    pub toxic_orders_sent: u32,
    pub noise_orders_sent: u32,
    pub sniper_orders_sent: u32,
}

/// Dynamic market environment driving latent price and opposing participants.
#[derive(Debug, Clone)]
pub struct AdversarialMarket {
    pub profile: ScenarioProfile,
    pub regime: MarketRegime,
    pub fundamental: f64,
    pub sigma: f64,
    base_sigma: f64,
    hawkes_intensity: f64,
    hawkes_dir: Side,
    whale_remaining: i64,
    whale_dir: Side,
    regime_ttl: u64,
    spoof_order_ids: Vec<OrderId>,
    bg_order_ids: Vec<OrderId>,
    rng: DeterministicRng,
}

impl AdversarialMarket {
    pub fn new(seed: u64, initial_price: f64, profile: ScenarioProfile) -> Self {
        let mut rng = DeterministicRng::from_seed(seed);
        let initial_regime = match profile {
            ScenarioProfile::CalmBaseline => MarketRegime::CalmPoisson,
            ScenarioProfile::PredatorGauntlet => MarketRegime::InformedSniper,
            ScenarioProfile::FlashCrashStress => MarketRegime::FlashShock,
            ScenarioProfile::DynamicAdversarialMix => MarketRegime::CalmPoisson,
        };
        let regime_ttl = rng.gen_range_i64(80, 180) as u64;
        Self {
            profile,
            regime: initial_regime,
            fundamental: initial_price,
            sigma: 0.65,
            base_sigma: 0.65,
            hawkes_intensity: 0.0,
            hawkes_dir: Side::Bid,
            whale_remaining: 0,
            whale_dir: Side::Bid,
            regime_ttl,
            spoof_order_ids: Vec::new(),
            bg_order_ids: Vec::new(),
            rng,
        }
    }

    /// Registers all background/adversarial agents on the LOB.
    pub fn register_participants(&self, lob: &mut LimitOrderBook) {
        for id in [
            AGENT_BG_LIQUIDITY,
            AGENT_NOISE_TRADER,
            AGENT_INFORMED_SNIPER,
            AGENT_TOXIC_SWEEPER,
            AGENT_WHALE_ALGO,
        ] {
            lob.register_agent(id);
        }
    }

    /// Advances the latent fundamental price & regime by one discrete step,
    /// BEFORE market-making agents refresh their quotes (creating realistic
    /// latency-arbitrage exposure for stale resting quotes!).
    pub fn advance_fundamental(&mut self) -> MarketStepInfo {
        self.maybe_transition_regime();

        // Update Hawkes self-exciting intensity decay.
        self.hawkes_intensity *= 0.82;
        if matches!(self.regime, MarketRegime::ToxicHawkesSweep) && self.rng.bernoulli(0.08) {
            self.hawkes_intensity = (self.hawkes_intensity + 2.5).min(6.0);
            self.hawkes_dir = if self.rng.bernoulli(0.5) {
                Side::Bid
            } else {
                Side::Ask
            };
        }

        // Regime-dependent volatility & jump intensity.
        let (target_sigma, jump_prob, jump_scale, drift) = match self.regime {
            MarketRegime::CalmPoisson => (self.base_sigma, 0.005, 1.5, 0.0),
            MarketRegime::InformedSniper => (self.base_sigma * 1.6, 0.06, 3.2, 0.0),
            MarketRegime::ToxicHawkesSweep => {
                let d = self.hawkes_dir.sign() as f64 * 0.14 * self.hawkes_intensity.min(3.0);
                (self.base_sigma * 2.1, 0.05, 3.8, d)
            }
            MarketRegime::FlashShock => {
                let shock_dir = if self.rng.bernoulli(0.55) { -1.0 } else { 1.0 };
                (self.base_sigma * 3.8, 0.14, 6.5, shock_dir * 0.25)
            }
            MarketRegime::MeanRevertingWhale => {
                let d = self.whale_dir.sign() as f64 * 0.06;
                (self.base_sigma * 1.3, 0.02, 2.0, d)
            }
        };

        self.sigma = 0.88 * self.sigma + 0.12 * target_sigma;
        let z = self.rng.next_normal();
        let jump = if self.rng.bernoulli(jump_prob) {
            self.rng.next_normal() * jump_scale
        } else {
            0.0
        };

        self.fundamental = (self.fundamental + drift + self.sigma * z + jump).clamp(500.0, 50_000.0);

        MarketStepInfo {
            regime: self.regime,
            fundamental_price: self.fundamental,
            true_sigma: self.sigma,
            toxic_orders_sent: 0,
            noise_orders_sent: 0,
            sniper_orders_sent: 0,
        }
    }

    /// Refreshes deep background passive anchor liquidity around the fundamental price
    /// and strips any previous-tick spoof orders.
    pub fn refresh_background_and_strip_spoofs(&mut self, lob: &mut LimitOrderBook) {
        for oid in self.spoof_order_ids.drain(..) {
            lob.cancel_order(oid);
        }
        for oid in self.bg_order_ids.drain(..) {
            lob.cancel_order(oid);
        }

        let mid = self.fundamental.round() as PriceTicks;
        let spread_pad = match self.regime {
            MarketRegime::FlashShock => 12,
            MarketRegime::ToxicHawkesSweep => 8,
            _ => 5,
        };

        for level in 0..3 {
            let offset = spread_pad + level * 4;
            let qty = 15 + level * 10;
            let bid_p = (mid - offset).max(1);
            let ask_p = mid + offset;

            let b_ack = lob.submit_order(OrderRequest {
                agent_id: AGENT_BG_LIQUIDITY,
                side: Side::Bid,
                order_type: OrderType::PostOnly,
                price: bid_p,
                qty,
            });
            if b_ack.accepted && b_ack.resting_qty > 0 {
                self.bg_order_ids.push(b_ack.order_id);
            }

            let a_ack = lob.submit_order(OrderRequest {
                agent_id: AGENT_BG_LIQUIDITY,
                side: Side::Ask,
                order_type: OrderType::PostOnly,
                price: ask_p,
                qty,
            });
            if a_ack.accepted && a_ack.resting_qty > 0 {
                self.bg_order_ids.push(a_ack.order_id);
            }
        }
    }

    /// Executes informed sniper flow against STALE resting quotes right after
    /// `advance_fundamental` (modeling the latency arbitrage window before MMs requote),
    /// OR right after MMs quote (both can occur in real LOBs).
    pub fn run_snipers(&mut self, lob: &mut LimitOrderBook, info: &mut MarketStepInfo) {
        let sniper_prob = match self.regime {
            MarketRegime::CalmPoisson => 0.12,
            MarketRegime::InformedSniper => 0.85,
            MarketRegime::ToxicHawkesSweep => 0.65,
            MarketRegime::FlashShock => 0.80,
            MarketRegime::MeanRevertingWhale => 0.35,
        };
        if !self.rng.bernoulli(sniper_prob) {
            return;
        }

        let fair = self.fundamental;
        let edge_threshold = 1.1; // snipes whenever resting quote is >=1.1 ticks mispriced

        if let Some(best_ask) = lob.best_ask() {
            if (fair - best_ask as f64) >= edge_threshold {
                let qty = self.rng.gen_range_i64(2, 8);
                let max_price = fair.floor() as PriceTicks;
                if max_price >= best_ask {
                    lob.submit_order(OrderRequest {
                        agent_id: AGENT_INFORMED_SNIPER,
                        side: Side::Bid,
                        order_type: OrderType::Ioc,
                        price: max_price,
                        qty,
                    });
                    info.sniper_orders_sent += 1;
                }
            }
        }

        if let Some(best_bid) = lob.best_bid() {
            if (best_bid as f64 - fair) >= edge_threshold {
                let qty = self.rng.gen_range_i64(2, 8);
                let min_price = fair.ceil().max(1.0) as PriceTicks;
                if min_price <= best_bid {
                    lob.submit_order(OrderRequest {
                        agent_id: AGENT_INFORMED_SNIPER,
                        side: Side::Ask,
                        order_type: OrderType::Ioc,
                        price: min_price,
                        qty,
                    });
                    info.sniper_orders_sent += 1;
                }
            }
        }
    }

    /// Executes uninformed noise flow, Hawkes toxic sweeps + spoofs, and whale slicing
    /// after market makers have posted their quotes for the current step.
    pub fn run_post_quote_flow(&mut self, lob: &mut LimitOrderBook, info: &mut MarketStepInfo) {
        // 1. Uninformed Poisson noise flow (two-sided, zero adverse selection).
        let noise_lambda = match self.regime {
            MarketRegime::CalmPoisson => 2.4,
            MarketRegime::InformedSniper => 1.5,
            MarketRegime::ToxicHawkesSweep => 1.4,
            MarketRegime::FlashShock => 1.8,
            MarketRegime::MeanRevertingWhale => 2.0,
        };
        let n_noise = self.rng.next_poisson(noise_lambda);
        for _ in 0..n_noise {
            let side = if self.rng.bernoulli(0.5) {
                Side::Bid
            } else {
                Side::Ask
            };
            let qty = self.rng.gen_range_i64(1, 4);
            let aggressive = self.rng.bernoulli(0.65);
            if aggressive {
                let limit_p = match side {
                    Side::Bid => (self.fundamental.round() as PriceTicks) + 6,
                    Side::Ask => (self.fundamental.round() as PriceTicks - 6).max(1),
                };
                lob.submit_order(OrderRequest {
                    agent_id: AGENT_NOISE_TRADER,
                    side,
                    order_type: OrderType::Ioc,
                    price: limit_p,
                    qty,
                });
            } else {
                // Occasional passive retail order inside outer spread.
                let offset = self.rng.gen_range_i64(2, 5);
                let p = match side {
                    Side::Bid => (self.fundamental.round() as PriceTicks - offset).max(1),
                    Side::Ask => self.fundamental.round() as PriceTicks + offset,
                };
                lob.submit_order(OrderRequest {
                    agent_id: AGENT_NOISE_TRADER,
                    side,
                    order_type: OrderType::Limit,
                    price: p,
                    qty,
                });
            }
            info.noise_orders_sent += 1;
        }

        // 2. Hawkes-excited Toxic Sweeper & Spoofer.
        let sweep_lambda = match self.regime {
            MarketRegime::ToxicHawkesSweep => 1.2 + 0.65 * self.hawkes_intensity,
            MarketRegime::FlashShock => 1.4,
            MarketRegime::InformedSniper => 0.45,
            _ => 0.08,
        };
        let n_sweeps = self.rng.next_poisson(sweep_lambda);
        for _ in 0..n_sweeps {
            let side = if self.rng.bernoulli(0.82) {
                self.hawkes_dir
            } else {
                self.hawkes_dir.opposite()
            };
            let qty = self.rng.gen_range_i64(3, 10);
            let limit_p = match side {
                Side::Bid => (self.fundamental.round() as PriceTicks) + 12,
                Side::Ask => (self.fundamental.round() as PriceTicks - 12).max(1),
            };
            let ack = lob.submit_order(OrderRequest {
                agent_id: AGENT_TOXIC_SWEEPER,
                side,
                order_type: OrderType::Ioc,
                price: limit_p,
                qty,
            });
            if ack.filled_qty > 0 {
                self.hawkes_intensity = (self.hawkes_intensity + 0.45).min(6.0);
            }
            info.toxic_orders_sent += 1;
        }

        // Spoof trap: layer passive size on the opposite side to lure naive OBI quoters,
        // then cancel it at the start of the next tick.
        if matches!(
            self.regime,
            MarketRegime::ToxicHawkesSweep | MarketRegime::InformedSniper
        ) && self.rng.bernoulli(0.45)
        {
            let spoof_side = self.hawkes_dir.opposite();
            let spoof_p = match spoof_side {
                Side::Bid => lob
                    .best_bid()
                    .map(|b| (b - 1).max(1))
                    .unwrap_or_else(|| (self.fundamental.round() as PriceTicks - 2).max(1)),
                Side::Ask => lob
                    .best_ask()
                    .map(|a| a + 1)
                    .unwrap_or_else(|| self.fundamental.round() as PriceTicks + 2),
            };
            let ack = lob.submit_order(OrderRequest {
                agent_id: AGENT_TOXIC_SWEEPER,
                side: spoof_side,
                order_type: OrderType::PostOnly,
                price: spoof_p,
                qty: self.rng.gen_range_i64(18, 40),
            });
            if ack.accepted && ack.resting_qty > 0 {
                self.spoof_order_ids.push(ack.order_id);
            }
        }

        // 3. Institutional Whale TWAP Slicing.
        if matches!(self.regime, MarketRegime::MeanRevertingWhale) {
            if self.whale_remaining <= 0 {
                self.whale_remaining = self.rng.gen_range_i64(40, 90);
                self.whale_dir = if self.rng.bernoulli(0.5) {
                    Side::Bid
                } else {
                    Side::Ask
                };
            }
            let slice = self.rng.gen_range_i64(2, 6).min(self.whale_remaining);
            if slice > 0 {
                let limit_p = match self.whale_dir {
                    Side::Bid => (self.fundamental.round() as PriceTicks) + 5,
                    Side::Ask => (self.fundamental.round() as PriceTicks - 5).max(1),
                };
                lob.submit_order(OrderRequest {
                    agent_id: AGENT_WHALE_ALGO,
                    side: self.whale_dir,
                    order_type: OrderType::Ioc,
                    price: limit_p,
                    qty: slice,
                });
                self.whale_remaining -= slice;
                info.noise_orders_sent += 1;
            }
        }
    }

    fn maybe_transition_regime(&mut self) {
        if self.regime_ttl > 0 {
            self.regime_ttl -= 1;
            return;
        }
        self.regime_ttl = self.rng.gen_range_i64(70, 170) as u64;
        self.regime = match self.profile {
            ScenarioProfile::CalmBaseline => MarketRegime::CalmPoisson,
            ScenarioProfile::PredatorGauntlet => {
                if self.rng.bernoulli(0.5) {
                    MarketRegime::InformedSniper
                } else {
                    MarketRegime::ToxicHawkesSweep
                }
            }
            ScenarioProfile::FlashCrashStress => {
                if self.rng.bernoulli(0.6) {
                    MarketRegime::FlashShock
                } else {
                    MarketRegime::ToxicHawkesSweep
                }
            }
            ScenarioProfile::DynamicAdversarialMix => {
                let r = self.rng.next_f64();
                if r < 0.28 {
                    MarketRegime::CalmPoisson
                } else if r < 0.52 {
                    MarketRegime::InformedSniper
                } else if r < 0.74 {
                    self.hawkes_dir = if self.rng.bernoulli(0.5) {
                        Side::Bid
                    } else {
                        Side::Ask
                    };
                    MarketRegime::ToxicHawkesSweep
                } else if r < 0.88 {
                    MarketRegime::FlashShock
                } else {
                    MarketRegime::MeanRevertingWhale
                }
            }
        };
    }
}
