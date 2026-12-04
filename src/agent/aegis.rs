//! Aegis-MM: Toxicity-Aware Fixed-Point Adversarial Market-Making Agent.
//!
//! Combines four orthogonal defenses in an O(1)-per-tick pipeline:
//! 1. Anti-spoofed Microprice & Multi-level Order Book Imbalance (OBI) estimator.
//! 2. Signed VPIN (Volume-Synchronized Probability of Informed Trading) + Hawkes
//!    trade-burst detector.
//! 3. Online Realized Adverse-Selection Markout tracker on own maker fills.
//! 4. Asymmetric Toxicity-Adjusted Avellaneda-Stoikov quoting + hard pre-trade
//!    invariant firewall (`Q_max` clamp, non-crossing guard, `DeRiskOnly` circuit breaker).

use std::collections::VecDeque;

use crate::agent::MarketMaker;
use crate::types::{
    AccountState, AgentId, BookSnapshot, Fill, PriceTicks, Qty, QuoteIntent, Timestamp,
};

#[derive(Debug, Clone, Copy)]
struct PendingMarkout {
    fill_ts: Timestamp,
    fill_price: PriceTicks,
    maker_sign: f64, // +1.0 if we bought as maker, -1.0 if we sold as maker
    qty: Qty,
}

#[derive(Debug, Clone, Copy)]
struct VpinBucket {
    abs_imbalance: f64,
    signed_imbalance: f64,
}

/// Configuration parameters for Aegis-MM.
#[derive(Debug, Clone)]
pub struct AegisConfig {
    pub gamma_base: f64,
    pub kappa: f64,
    pub horizon: f64,
    pub quote_qty: Qty,
    pub q_max: Qty,
    pub vpin_bucket_volume: f64,
    pub vpin_window: usize,
    pub markout_horizon: Timestamp,
    pub toxicity_derisk_threshold: f64,
    pub alpha_toxicity: f64,
    pub alpha_inventory: f64,
    pub asym_spread_scale: f64,
}

impl Default for AegisConfig {
    fn default() -> Self {
        Self {
            gamma_base: 0.026,
            kappa: 1.8,
            horizon: 1.0,
            quote_qty: 4,
            q_max: 24,
            vpin_bucket_volume: 18.0,
            vpin_window: 12,
            markout_horizon: 3,
            toxicity_derisk_threshold: 0.91,
            alpha_toxicity: 2.6,
            alpha_inventory: 2.0,
            asym_spread_scale: 2.20,
        }
    }
}

/// Toxicity-aware market maker resilient to snipers, sweeps, and spoofing.
#[derive(Debug, Clone)]
pub struct AegisMm {
    id: AgentId,
    name: String,
    cfg: AegisConfig,

    // Fair value & volatility estimators
    ewma_fair: Option<f64>,
    ewma_var: f64,
    baseline_var: f64,

    // Volume-synchronized toxicity (VPIN)
    cur_buy_vol: f64,
    cur_sell_vol: f64,
    vpin_buckets: VecDeque<VpinBucket>,
    vpin: f64,
    signed_vpin: f64,

    // Trade burst & fill imbalance trackers
    ewma_trade_rate: f64,
    baseline_trade_rate: f64,
    ewma_fill_imbalance: f64,
    ewma_adverse_markout: f64,
    pending_markouts: VecDeque<PendingMarkout>,

    // Diagnostics
    last_toxicity: f64,
    last_phi: f64,
    circuit_breaker_trips: u64,
    cooldown_ticks: u32,
}

impl AegisMm {
    pub fn new(id: AgentId, cfg: AegisConfig) -> Self {
        let vpin_cap = cfg.vpin_window.max(1);
        Self {
            id,
            name: "Aegis-MM (Ours)".to_string(),
            cfg,
            ewma_fair: None,
            ewma_var: 0.65,
            baseline_var: 0.65,
            cur_buy_vol: 0.0,
            cur_sell_vol: 0.0,
            vpin_buckets: VecDeque::with_capacity(vpin_cap),
            vpin: 0.25,
            signed_vpin: 0.0,
            ewma_trade_rate: 2.0,
            baseline_trade_rate: 2.0,
            ewma_fill_imbalance: 0.0,
            ewma_adverse_markout: 0.0,
            pending_markouts: VecDeque::with_capacity(64),
            last_toxicity: 0.2,
            last_phi: 0.0,
            circuit_breaker_trips: 0,
            cooldown_ticks: 0,
        }
    }

    /// Computes robust fair value using microprice, EWMA anchor, and bounded OBI.
    fn estimate_fair_and_vol(&mut self, snapshot: &BookSnapshot) -> (f64, f64) {
        let micro = snapshot
            .microprice()
            .or_else(|| snapshot.mid_price())
            .or_else(|| snapshot.last_trade_price.map(|p| p as f64))
            .unwrap_or_else(|| self.ewma_fair.unwrap_or(10_000.0));

        // Multi-level depth OBI (levels 1..3), damped when toxicity is elevated to resist spoofing.
        let bid_depth: i64 = snapshot.bids.iter().take(3).map(|l| l.total_qty).sum();
        let ask_depth: i64 = snapshot.asks.iter().take(3).map(|l| l.total_qty).sum();
        let raw_obi = if bid_depth + ask_depth > 0 {
            (bid_depth - ask_depth) as f64 / (bid_depth + ask_depth) as f64
        } else {
            0.0
        };
        let obi_weight = 0.35 * (1.0 - self.last_toxicity).clamp(0.1, 1.0);

        let prev = self.ewma_fair.unwrap_or(micro);
        // Clamp one-step observation jump influence if book is temporarily thin.
        let mut obs = micro + obi_weight * raw_obi;
        if let Some(lt) = snapshot.last_trade_price {
            obs = 0.78 * obs + 0.22 * (lt as f64);
        }

        let delta = obs - prev;
        let sq_ret = delta * delta;
        self.ewma_var = (0.90 * self.ewma_var + 0.10 * sq_ret).clamp(0.20, 40.0);
        self.baseline_var = (0.992 * self.baseline_var + 0.008 * self.ewma_var).clamp(0.20, 10.0);

        // Faster fair-value adaptation when toxicity or volatility spikes so quotes don't go stale!
        let adapt_alpha = (0.58 + 0.34 * self.last_toxicity).clamp(0.50, 0.92);
        let fair = adapt_alpha * obs + (1.0 - adapt_alpha) * prev;
        self.ewma_fair = Some(fair);

        (fair, self.ewma_var.sqrt())
    }

    /// Updates rolling volume-synchronized probability of informed trading (VPIN)
    /// and trade-arrival burstiness from public tape prints.
    fn update_public_tape(&mut self, snapshot: &BookSnapshot) {
        let mut b = snapshot.step_buy_volume as f64;
        let mut s = snapshot.step_sell_volume as f64;
        let count = snapshot.step_trade_count as f64;

        self.ewma_trade_rate = 0.85 * self.ewma_trade_rate + 0.15 * count;
        self.baseline_trade_rate = (0.99 * self.baseline_trade_rate + 0.01 * self.ewma_trade_rate).max(0.5);

        // Consume incoming buy/sell volume into fixed-size VPIN buckets.
        while b + s > 0.0 {
            let cur_total = self.cur_buy_vol + self.cur_sell_vol;
            let room = (self.cfg.vpin_bucket_volume - cur_total).max(0.0);
            let step_total = b + s;
            if step_total < room {
                self.cur_buy_vol += b;
                self.cur_sell_vol += s;
                break;
            } else {
                let frac = if step_total > 0.0 { room / step_total } else { 0.0 };
                let take_b = b * frac;
                let take_s = s * frac;
                self.cur_buy_vol += take_b;
                self.cur_sell_vol += take_s;
                b -= take_b;
                s -= take_s;

                let denom = (self.cur_buy_vol + self.cur_sell_vol).max(1e-9);
                let signed = (self.cur_buy_vol - self.cur_sell_vol) / denom;
                let abs_imb = signed.abs();
                if self.vpin_buckets.len() >= self.cfg.vpin_window {
                    self.vpin_buckets.pop_front();
                }
                self.vpin_buckets.push_back(VpinBucket {
                    abs_imbalance: abs_imb,
                    signed_imbalance: signed,
                });
                self.cur_buy_vol = 0.0;
                self.cur_sell_vol = 0.0;
            }
        }

        if !self.vpin_buckets.is_empty() {
            let n = self.vpin_buckets.len() as f64;
            let sum_abs: f64 = self.vpin_buckets.iter().map(|bk| bk.abs_imbalance).sum();
            let sum_signed: f64 = self.vpin_buckets.iter().map(|bk| bk.signed_imbalance).sum();
            self.vpin = (sum_abs / n).clamp(0.0, 1.0);
            self.signed_vpin = (sum_signed / n).clamp(-1.0, 1.0);
        }
    }

    /// Tracks realized adverse-selection markouts on own maker fills and unilateral fill streaks.
    fn update_own_fills(&mut self, ts: Timestamp, fair: f64, recent_fills: &[Fill]) {
        for f in recent_fills {
            if f.maker_id == self.id {
                // If taker bought (Side::Bid), we sold as maker (-1.0); if taker sold, we bought (+1.0).
                let maker_sign = -f.taker_side.sign() as f64;
                self.pending_markouts.push_back(PendingMarkout {
                    fill_ts: f.timestamp,
                    fill_price: f.price,
                    maker_sign,
                    qty: f.qty,
                });
                // Track unilateral fill pressure: +1 means buyers hitting our ask, -1 means sellers hitting our bid.
                let taker_dir = f.taker_side.sign() as f64;
                let weight = (f.qty as f64 / self.cfg.quote_qty.max(1) as f64).clamp(0.25, 2.0);
                self.ewma_fill_imbalance =
                    (0.75 * self.ewma_fill_imbalance + 0.25 * taker_dir * weight).clamp(-1.5, 1.5);
            }
        }
        // Decay fill imbalance gently when not receiving unilateral fills.
        if recent_fills.is_empty() {
            self.ewma_fill_imbalance *= 0.90;
        }

        while let Some(front) = self.pending_markouts.front().copied() {
            if ts.saturating_sub(front.fill_ts) < self.cfg.markout_horizon {
                break;
            }
            self.pending_markouts.pop_front();
            let realized_markout = front.maker_sign * (fair - front.fill_price as f64);
            let w = (front.qty as f64 / 8.0).clamp(0.15, 0.50);
            self.ewma_adverse_markout =
                (1.0 - w) * self.ewma_adverse_markout + w * realized_markout;
        }
        // Mild mean reversion of stale markout estimate over idle ticks.
        self.ewma_adverse_markout *= 0.985;
    }

    /// Computes Bayesian posterior toxicity `theta in [0, 1]` and directional pressure `phi in [-1, 1]`.
    fn compute_toxicity(&mut self, sigma: f64) -> (f64, f64) {
        let vol_ratio = (self.ewma_var / self.baseline_var.max(0.2)).sqrt();
        let vol_surge = (vol_ratio - 1.05).clamp(0.0, 2.5);
        let rate_surge = ((self.ewma_trade_rate / self.baseline_trade_rate.max(0.5)) - 1.15).clamp(0.0, 2.5);
        let adverse_penalty = ((-self.ewma_adverse_markout) / sigma.max(0.35)).clamp(0.0, 3.0);
        let fill_streak = self.ewma_fill_imbalance.abs().clamp(0.0, 1.2);
        let vpin_excess = (self.vpin - 0.30).max(0.0);

        // Log-odds fusion of orthogonal microstructure toxicity signals.
        let logit = -2.25
            + 3.2 * vpin_excess
            + 1.35 * adverse_penalty
            + 1.15 * vol_surge
            + 0.75 * rate_surge
            + 1.00 * fill_streak;

        let raw_theta = 1.0 / (1.0 + (-logit).exp());
        // Smooth attack/decay: fast attack on spikes, controlled decay on recovery.
        let alpha = if raw_theta > self.last_toxicity { 0.55 } else { 0.18 };
        let theta = (alpha * raw_theta + (1.0 - alpha) * self.last_toxicity).clamp(0.0, 1.0);

        // Signed directional pressure (+1 = toxic buyers hitting asks, -1 = toxic sellers hitting bids).
        let raw_phi = (0.55 * self.signed_vpin + 0.45 * self.ewma_fill_imbalance).clamp(-1.0, 1.0);
        let phi = 0.5 * raw_phi + 0.5 * self.last_phi;

        self.last_toxicity = theta;
        self.last_phi = phi;
        (theta, phi)
    }

    /// Enforces hard risk invariants, BBO non-crossing, and `DeRiskOnly` circuit breaker.
    fn enforce_firewall(
        &mut self,
        snapshot: &BookSnapshot,
        account: &AccountState,
        theta: f64,
        mut bid_p: PriceTicks,
        mut bid_q: Qty,
        mut ask_p: PriceTicks,
        mut ask_q: Qty,
    ) -> QuoteIntent {
        let q = account.inventory;
        let q_max = self.cfg.q_max;

        // 1. DeRiskOnly circuit breaker on extreme toxic regime or severe adverse markout.
        if theta >= self.cfg.toxicity_derisk_threshold {
            if self.cooldown_ticks == 0 {
                self.circuit_breaker_trips += 1;
            }
            self.cooldown_ticks = 3;
        } else if self.cooldown_ticks > 0 {
            self.cooldown_ticks -= 1;
        }

        if self.cooldown_ticks > 0 {
            if q > 0 {
                // Long inventory: shut off bids, quote defensive ask to flatten safely.
                bid_q = 0;
                ask_q = ask_q.min(q);
            } else if q < 0 {
                // Short inventory: shut off asks, quote defensive bid to flatten safely.
                ask_q = 0;
                bid_q = bid_q.min(-q);
            } else {
                // Flat during extreme toxicity: step aside completely.
                bid_q = 0;
                ask_q = 0;
            }
        }

        // 2. Inventory taper + strict hard ceiling `|q + quote_qty| <= q_max`.
        let inv_frac = (q.abs() as f64) / (q_max.max(1) as f64);
        if inv_frac > 0.65 && q > 0 {
            bid_q = ((bid_q as f64) * (1.0 - (inv_frac - 0.65) / 0.35).max(0.25)).floor() as Qty;
        } else if inv_frac > 0.65 && q < 0 {
            ask_q = ((ask_q as f64) * (1.0 - (inv_frac - 0.65) / 0.35).max(0.25)).floor() as Qty;
        }

        let max_bid_room = (q_max - q).max(0);
        let max_ask_room = (q_max + q).max(0);
        bid_q = bid_q.clamp(0, max_bid_room);
        ask_q = ask_q.clamp(0, max_ask_room);

        // 3. Non-crossing PostOnly safety against live opposite BBO and own opposite quote.
        bid_p = bid_p.max(1);
        ask_p = ask_p.max(2);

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

        // Safety check: if clamping pushed bid >= best_ask on a 1-tick spread, suppress PostOnly bid.
        if let Some(ba) = snapshot.best_ask() {
            if bid_p >= ba.price {
                bid_q = 0;
            }
        }
        if let Some(bb) = snapshot.best_bid() {
            if ask_p <= bb.price {
                ask_q = 0;
            }
        }

        QuoteIntent {
            bid_price: if bid_q > 0 { Some(bid_p) } else { None },
            bid_qty: bid_q,
            ask_price: if ask_q > 0 { Some(ask_p) } else { None },
            ask_qty: ask_q,
        }
    }
}

impl MarketMaker for AegisMm {
    fn id(&self) -> AgentId {
        self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn max_inventory(&self) -> Qty {
        self.cfg.q_max
    }

    fn on_tick(
        &mut self,
        snapshot: &BookSnapshot,
        account: &AccountState,
        recent_fills: &[Fill],
    ) -> QuoteIntent {
        let (fair, sigma) = self.estimate_fair_and_vol(snapshot);
        self.update_public_tape(snapshot);
        self.update_own_fills(snapshot.timestamp, fair, recent_fills);
        let (theta, phi) = self.compute_toxicity(sigma);

        let q = account.inventory as f64;
        let q_ratio = q / (self.cfg.q_max.max(1) as f64);

        // Nonlinear risk aversion scaling with toxicity & quadratic inventory pressure.
        let gamma_eff = self.cfg.gamma_base
            * (1.0 + self.cfg.alpha_toxicity * theta + self.cfg.alpha_inventory * q_ratio * q_ratio);

        let var = sigma * sigma;
        // Toxicity-aware reservation price: shifts away from inventory and follows toxic drift.
        let reservation = fair
            - q * gamma_eff * var * self.cfg.horizon
            + 0.45 * phi * theta * sigma;

        let base_half_spread = (0.5 * gamma_eff * var * self.cfg.horizon
            + (1.0 / gamma_eff) * (1.0 + gamma_eff / self.cfg.kappa).ln())
        .max(1.0);

        // Asymmetric toxic-side widening: stay tight in calm flow, widen only the exposed side under toxic stress.
        let active_tox = ((theta - 0.35) / 0.65).clamp(0.0, 1.0);
        let sym_pad = 0.25 * active_tox * sigma;
        let buy_tox = phi.max(0.0);
        let sell_tox = (-phi).max(0.0);
        let ask_extra = sym_pad + self.cfg.asym_spread_scale * active_tox * buy_tox * sigma;
        let bid_extra = sym_pad + self.cfg.asym_spread_scale * active_tox * sell_tox * sigma;

        let bid_p = (reservation - base_half_spread - bid_extra).round() as PriceTicks;
        let ask_p = (reservation + base_half_spread + ask_extra).round() as PriceTicks;

        // Maintain full competitive queue size in normal conditions; taper smoothly under high toxicity.
        let tox_qty_scale = (1.0 - 0.55 * active_tox).clamp(0.45, 1.0);
        let base_qty = ((self.cfg.quote_qty as f64) * tox_qty_scale).round().max(1.0) as Qty;

        self.enforce_firewall(snapshot, account, theta, bid_p, base_qty, ask_p, base_qty)
    }

    fn last_toxicity(&self) -> f64 {
        self.last_toxicity
    }

    fn last_fair_value(&self) -> Option<f64> {
        self.ewma_fair
    }

    fn circuit_breaker_trips(&self) -> u64 {
        self.circuit_breaker_trips
    }
}
