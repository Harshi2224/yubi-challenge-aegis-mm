//! Market-making agent trait and benchmark baseline competitors.

pub mod aegis;

use crate::types::{AccountState, AgentId, BookSnapshot, Fill, PriceTicks, Qty, QuoteIntent};

/// Common interface implemented by all market-making agents in the tournament arena.
pub trait MarketMaker {
    fn id(&self) -> AgentId;
    fn name(&self) -> &str;
    fn max_inventory(&self) -> Qty;
    fn on_tick(
        &mut self,
        snapshot: &BookSnapshot,
        account: &AccountState,
        recent_fills: &[Fill],
    ) -> QuoteIntent;

    /// Optional diagnostic telemetry for reporting (defaults to neutral).
    fn last_toxicity(&self) -> f64 {
        0.0
    }
    fn last_fair_value(&self) -> Option<f64> {
        None
    }
    fn circuit_breaker_trips(&self) -> u64 {
        0
    }
}

/// Baseline 1: Naive Symmetric Fixed-Spread Market Maker.
/// Quotes fixed half-spread around mid-price with hard inventory stop only at `Q_max`.
#[derive(Debug, Clone)]
pub struct NaiveSymmetricMm {
    id: AgentId,
    name: String,
    half_spread: PriceTicks,
    quote_qty: Qty,
    q_max: Qty,
    last_mid: f64,
}

impl NaiveSymmetricMm {
    pub fn new(id: AgentId, half_spread: PriceTicks, quote_qty: Qty, q_max: Qty) -> Self {
        Self {
            id,
            name: "NaiveSymmetric-MM".to_string(),
            half_spread: half_spread.max(1),
            quote_qty: quote_qty.max(1),
            q_max: q_max.max(1),
            last_mid: 10_000.0,
        }
    }
}

impl MarketMaker for NaiveSymmetricMm {
    fn id(&self) -> AgentId {
        self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn max_inventory(&self) -> Qty {
        self.q_max
    }

    fn on_tick(
        &mut self,
        snapshot: &BookSnapshot,
        account: &AccountState,
        _recent_fills: &[Fill],
    ) -> QuoteIntent {
        if let Some(mid) = snapshot.mid_price() {
            self.last_mid = mid;
        } else if let Some(lt) = snapshot.last_trade_price {
            self.last_mid = lt as f64;
        }

        let center = self.last_mid.round() as PriceTicks;
        let mut bid_p = (center - self.half_spread).max(1);
        let mut ask_p = (center + self.half_spread).max(bid_p + 1);

        if let Some(ba) = snapshot.best_ask() {
            if bid_p >= ba.price {
                bid_p = (ba.price - 1).max(1);
            }
        }
        if let Some(bb) = snapshot.best_bid() {
            if ask_p <= bb.price {
                ask_p = bb.price + 1;
            }
        }
        if bid_p >= ask_p {
            ask_p = bid_p + 1;
        }

        let bid_avail = (self.q_max - account.inventory).clamp(0, self.quote_qty);
        let ask_avail = (self.q_max + account.inventory).clamp(0, self.quote_qty);

        QuoteIntent {
            bid_price: if bid_avail > 0 { Some(bid_p) } else { None },
            bid_qty: bid_avail,
            ask_price: if ask_avail > 0 { Some(ask_p) } else { None },
            ask_qty: ask_avail,
        }
    }

    fn last_fair_value(&self) -> Option<f64> {
        Some(self.last_mid)
    }
}

/// Baseline 2: Vanilla Avellaneda-Stoikov Market Maker (without toxicity shield).
/// Uses EWMA mid volatility and linear inventory reservation skew.
#[derive(Debug, Clone)]
pub struct VanillaAvellanedaStoikovMm {
    id: AgentId,
    name: String,
    gamma: f64,
    kappa: f64,
    horizon: f64,
    quote_qty: Qty,
    q_max: Qty,
    ewma_mid: Option<f64>,
    ewma_var: f64,
}

impl VanillaAvellanedaStoikovMm {
    pub fn new(id: AgentId, gamma: f64, kappa: f64, horizon: f64, quote_qty: Qty, q_max: Qty) -> Self {
        Self {
            id,
            name: "VanillaAS-MM".to_string(),
            gamma,
            kappa,
            horizon,
            quote_qty: quote_qty.max(1),
            q_max: q_max.max(1),
            ewma_mid: None,
            ewma_var: 0.8,
        }
    }
}

impl MarketMaker for VanillaAvellanedaStoikovMm {
    fn id(&self) -> AgentId {
        self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn max_inventory(&self) -> Qty {
        self.q_max
    }

    fn on_tick(
        &mut self,
        snapshot: &BookSnapshot,
        account: &AccountState,
        _recent_fills: &[Fill],
    ) -> QuoteIntent {
        let obs_mid = snapshot
            .mid_price()
            .or_else(|| snapshot.last_trade_price.map(|p| p as f64))
            .unwrap_or(10_000.0);

        let prev_mid = self.ewma_mid.unwrap_or(obs_mid);
        let ret = obs_mid - prev_mid;
        self.ewma_var = (0.94 * self.ewma_var + 0.06 * ret * ret).clamp(0.25, 25.0);
        let smooth_mid = 0.55 * obs_mid + 0.45 * prev_mid;
        self.ewma_mid = Some(smooth_mid);

        let q = account.inventory as f64;
        let reservation = smooth_mid - q * self.gamma * self.ewma_var * self.horizon;
        let half_spread = (0.5 * self.gamma * self.ewma_var * self.horizon
            + (1.0 / self.gamma) * (1.0 + self.gamma / self.kappa).ln())
        .max(1.0);

        let mut bid_p = (reservation - half_spread).floor().max(1.0) as PriceTicks;
        let mut ask_p = (reservation + half_spread).ceil().max((bid_p + 1) as f64) as PriceTicks;

        if let Some(ba) = snapshot.best_ask() {
            if bid_p >= ba.price {
                bid_p = (ba.price - 1).max(1);
            }
        }
        if let Some(bb) = snapshot.best_bid() {
            if ask_p <= bb.price {
                ask_p = bb.price + 1;
            }
        }
        if bid_p >= ask_p {
            ask_p = bid_p + 1;
        }

        let bid_avail = (self.q_max - account.inventory).clamp(0, self.quote_qty);
        let ask_avail = (self.q_max + account.inventory).clamp(0, self.quote_qty);

        QuoteIntent {
            bid_price: if bid_avail > 0 { Some(bid_p) } else { None },
            bid_qty: bid_avail,
            ask_price: if ask_avail > 0 { Some(ask_p) } else { None },
            ask_qty: ask_avail,
        }
    }

    fn last_fair_value(&self) -> Option<f64> {
        self.ewma_mid
    }
}
