//! Core fixed-point domain types for the Aegis-MM exchange and agent stack.
//!
//! All prices are integer ticks (`PriceTicks = i64`), quantities are integer lots
//! (`Qty = i64`), and cash is tracked in exact scaled micro-units (`CashMicros = i128`)
//! where `1 tick * 1 lot = CASH_SCALE` micro-units. This eliminates floating-point
//! drift and guarantees exact zero-sum ledger conservation across all participants.

/// Scale factor converting `price_ticks * qty` into `CashMicros`.
/// A scale of `10_000` makes `1 bps` of notional exact in integer arithmetic.
pub const CASH_SCALE: i128 = 10_000;

/// Integer price expressed in exchange ticks (must be strictly positive on book).
pub type PriceTicks = i64;

/// Integer order/trade quantity in lots (must be strictly positive for orders).
pub type Qty = i64;

/// Exact integer cash balance in `1 / CASH_SCALE` tick-lot units.
pub type CashMicros = i128;

/// Unique participant identifier within the tournament arena.
pub type AgentId = u32;

/// Monotonic exchange order identifier.
pub type OrderId = u64;

/// Simulation discrete step / logical timestamp.
pub type Timestamp = u64;

/// Order side in the limit order book.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    Bid,
    Ask,
}

impl Side {
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Side::Bid => Side::Ask,
            Side::Ask => Side::Bid,
        }
    }

    #[inline]
    pub const fn sign(self) -> i64 {
        match self {
            Side::Bid => 1,
            Side::Ask => -1,
        }
    }
}

/// Supported order execution semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderType {
    /// Standard limit order: matches crossing liquidity, rests remainder on book.
    Limit,
    /// Maker-only limit order: rejected if it would immediately cross any resting order.
    PostOnly,
    /// Immediate-or-Cancel: fills available crossing liquidity, cancels remainder.
    Ioc,
    /// Fill-or-Kill: fills entire quantity immediately or cancels without partial fills.
    Fok,
    /// Market order: sweeps crossing liquidity up to book exhaustion.
    Market,
}

/// Incoming order request submitted to the Limit Order Book.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrderRequest {
    pub agent_id: AgentId,
    pub side: Side,
    pub order_type: OrderType,
    /// Limit price in ticks. Ignored for `OrderType::Market`.
    pub price: PriceTicks,
    pub qty: Qty,
}

/// Executed trade fill emitted by the matching engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fill {
    pub timestamp: Timestamp,
    pub maker_order_id: OrderId,
    pub taker_order_id: OrderId,
    pub maker_id: AgentId,
    pub taker_id: AgentId,
    pub taker_side: Side,
    pub price: PriceTicks,
    pub qty: Qty,
    pub maker_fee_micros: CashMicros,
    pub taker_fee_micros: CashMicros,
}

/// Reason an order was rejected or cancelled without resting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    NonPositiveQty,
    NonPositivePrice,
    PostOnlyWouldCross,
    FokInsufficientLiquidity,
    OrderNotFound,
}

/// Outcome of submitting an order to the LOB.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderAck {
    pub order_id: OrderId,
    pub accepted: bool,
    pub resting_qty: Qty,
    pub filled_qty: Qty,
    pub stp_cancelled_qty: Qty,
    pub reject_reason: Option<RejectReason>,
    pub fills: Vec<Fill>,
}

/// Aggregated L2 price level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Level2 {
    pub price: PriceTicks,
    pub total_qty: Qty,
    pub order_count: usize,
}

/// Top-N L2 book snapshot provided to market participants on each tick.
#[derive(Debug, Clone)]
pub struct BookSnapshot {
    pub timestamp: Timestamp,
    pub bids: Vec<Level2>,
    pub asks: Vec<Level2>,
    pub last_trade_price: Option<PriceTicks>,
    pub last_trade_qty: Qty,
    pub last_trade_side: Option<Side>,
    /// Publicly observable buyer-initiated volume during the current step.
    pub step_buy_volume: Qty,
    /// Publicly observable seller-initiated volume during the current step.
    pub step_sell_volume: Qty,
    /// Number of public trade prints during the current step.
    pub step_trade_count: u32,
}

impl BookSnapshot {
    #[inline]
    pub fn best_bid(&self) -> Option<Level2> {
        self.bids.first().copied()
    }

    #[inline]
    pub fn best_ask(&self) -> Option<Level2> {
        self.asks.first().copied()
    }

    /// Mid-price in floating-point ticks, if two-sided.
    #[inline]
    pub fn mid_price(&self) -> Option<f64> {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => Some((b.price as f64 + a.price as f64) * 0.5),
            _ => None,
        }
    }

    /// Volume-weighted microprice using top-of-book depth.
    #[inline]
    pub fn microprice(&self) -> Option<f64> {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => {
                let denom = (b.total_qty + a.total_qty) as f64;
                if denom <= 0.0 {
                    Some((b.price as f64 + a.price as f64) * 0.5)
                } else {
                    Some((a.price as f64 * b.total_qty as f64 + b.price as f64 * a.total_qty as f64) / denom)
                }
            }
            _ => None,
        }
    }
}

/// Participant cash, inventory, and risk/activity telemetry maintained by the exchange.
#[derive(Debug, Clone, Default)]
pub struct AccountState {
    pub cash_micros: CashMicros,
    pub inventory: Qty,
    pub total_volume: Qty,
    pub maker_volume: Qty,
    pub taker_volume: Qty,
    pub fill_count: u64,
    pub open_bid_qty: Qty,
    pub open_ask_qty: Qty,
}

impl AccountState {
    /// Exact mark-to-market equity in `CashMicros` at integer `mark_price_ticks`.
    #[inline]
    pub fn equity_micros(&self, mark_price_ticks: PriceTicks) -> CashMicros {
        self.cash_micros + (self.inventory as i128) * (mark_price_ticks as i128) * CASH_SCALE
    }

    /// Mark-to-market equity in price-lot units (`f64`) at fractional mark price.
    #[inline]
    pub fn equity_ticks(&self, mark_price: f64) -> f64 {
        (self.cash_micros as f64 / CASH_SCALE as f64) + (self.inventory as f64) * mark_price
    }
}

/// Desired two-sided quote emitted by a market-making agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuoteIntent {
    pub bid_price: Option<PriceTicks>,
    pub bid_qty: Qty,
    pub ask_price: Option<PriceTicks>,
    pub ask_qty: Qty,
}

/// Fee schedule in integer basis points (`1 bps = 1 / 10_000` of notional).
/// Negative `maker_fee_bps` represents a maker rebate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeeSchedule {
    pub maker_fee_bps: i64,
    pub taker_fee_bps: i64,
}

impl Default for FeeSchedule {
    fn default() -> Self {
        Self {
            maker_fee_bps: -1, // -1 bps maker rebate
            taker_fee_bps: 3,  // +3 bps taker fee
        }
    }
}
