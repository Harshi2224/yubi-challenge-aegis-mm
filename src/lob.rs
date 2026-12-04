//! Deterministic Fixed-Point Limit Order Book (Price-Time Priority).
//!
//! Features:
//! - Exact integer tick prices (`PriceTicks`) and integer micro-cash (`CashMicros`).
//! - FIFO matching within each price level (`VecDeque`) and `BTreeMap` price indexing.
//! - Order types: `Limit`, `PostOnly`, `Ioc`, `Fok`, `Market`.
//! - Self-Trade Prevention (`CancelResting`): cancels own stale resting order before matching.
//! - Exact zero-sum conservation checks across cash, fees, and inventory.

use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::types::{
    AccountState, AgentId, BookSnapshot, CASH_SCALE, CashMicros, FeeSchedule, Fill, Level2,
    OrderAck, OrderId, OrderRequest, OrderType, PriceTicks, Qty, RejectReason, Side, Timestamp,
};

#[derive(Debug, Clone)]
struct RestingOrder {
    order_id: OrderId,
    agent_id: AgentId,
    price: PriceTicks,
    remaining_qty: Qty,
}

#[derive(Debug, Clone, Copy)]
struct OrderLocator {
    side: Side,
    price: PriceTicks,
    agent_id: AgentId,
}

/// Exchange Limit Order Book and participant ledger.
#[derive(Debug, Clone)]
pub struct LimitOrderBook {
    timestamp: Timestamp,
    next_order_id: OrderId,
    bids: BTreeMap<PriceTicks, VecDeque<RestingOrder>>,
    asks: BTreeMap<PriceTicks, VecDeque<RestingOrder>>,
    order_index: HashMap<OrderId, OrderLocator>,
    accounts: HashMap<AgentId, AccountState>,
    fees: FeeSchedule,
    exchange_fee_pool_micros: CashMicros,
    last_trade_price: Option<PriceTicks>,
    last_trade_qty: Qty,
    last_trade_side: Option<Side>,
    step_buy_volume: Qty,
    step_sell_volume: Qty,
    step_trade_count: u32,
    total_fills: u64,
    self_trade_preventions: u64,
}

impl LimitOrderBook {
    /// Creates a new empty order book with the given fee schedule.
    pub fn new(fees: FeeSchedule) -> Self {
        Self {
            timestamp: 0,
            next_order_id: 1,
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            order_index: HashMap::new(),
            accounts: HashMap::new(),
            fees,
            exchange_fee_pool_micros: 0,
            last_trade_price: None,
            last_trade_qty: 0,
            last_trade_side: None,
            step_buy_volume: 0,
            step_sell_volume: 0,
            step_trade_count: 0,
            total_fills: 0,
            self_trade_preventions: 0,
        }
    }

    /// Resets per-step public trade tape counters at the beginning of a market step.
    #[inline]
    pub fn reset_step_tape(&mut self) {
        self.step_buy_volume = 0;
        self.step_sell_volume = 0;
        self.step_trade_count = 0;
    }

    #[inline]
    pub fn timestamp(&self) -> Timestamp {
        self.timestamp
    }

    #[inline]
    pub fn advance_time(&mut self, ts: Timestamp) {
        self.timestamp = ts;
    }

    #[inline]
    pub fn best_bid(&self) -> Option<PriceTicks> {
        self.bids.keys().next_back().copied()
    }

    #[inline]
    pub fn best_ask(&self) -> Option<PriceTicks> {
        self.asks.keys().next().copied()
    }

    #[inline]
    pub fn total_fills(&self) -> u64 {
        self.total_fills
    }

    #[inline]
    pub fn self_trade_preventions(&self) -> u64 {
        self.self_trade_preventions
    }

    #[inline]
    pub fn exchange_fee_pool_micros(&self) -> CashMicros {
        self.exchange_fee_pool_micros
    }

    #[inline]
    pub fn account(&self, agent_id: AgentId) -> AccountState {
        self.accounts.get(&agent_id).cloned().unwrap_or_default()
    }

    pub fn register_agent(&mut self, agent_id: AgentId) {
        self.accounts.entry(agent_id).or_default();
    }

    /// Submits an order to the matching engine and updates book & participant ledgers.
    pub fn submit_order(&mut self, req: OrderRequest) -> OrderAck {
        self.accounts.entry(req.agent_id).or_default();

        if req.qty <= 0 {
            return OrderAck {
                order_id: 0,
                accepted: false,
                resting_qty: 0,
                filled_qty: 0,
                stp_cancelled_qty: 0,
                reject_reason: Some(RejectReason::NonPositiveQty),
                fills: Vec::new(),
            };
        }
        if req.order_type != OrderType::Market && req.price <= 0 {
            return OrderAck {
                order_id: 0,
                accepted: false,
                resting_qty: 0,
                filled_qty: 0,
                stp_cancelled_qty: 0,
                reject_reason: Some(RejectReason::NonPositivePrice),
                fills: Vec::new(),
            };
        }

        // Enforce PostOnly non-crossing before allocating an order ID.
        if req.order_type == OrderType::PostOnly && self.would_cross(req.side, req.price) {
            return OrderAck {
                order_id: 0,
                accepted: false,
                resting_qty: 0,
                filled_qty: 0,
                stp_cancelled_qty: 0,
                reject_reason: Some(RejectReason::PostOnlyWouldCross),
                fills: Vec::new(),
            };
        }

        // Enforce FOK liquidity check (excluding own orders that STP would cancel).
        if req.order_type == OrderType::Fok && !self.has_fok_liquidity(req.agent_id, req.side, req.price, req.qty) {
            return OrderAck {
                order_id: 0,
                accepted: false,
                resting_qty: 0,
                filled_qty: 0,
                stp_cancelled_qty: 0,
                reject_reason: Some(RejectReason::FokInsufficientLiquidity),
                fills: Vec::new(),
            };
        }

        let order_id = self.next_order_id;
        self.next_order_id += 1;

        let mut remaining = req.qty;
        let mut filled_qty = 0;
        let mut stp_cancelled_qty = 0;
        let mut fills = Vec::new();

        if req.order_type != OrderType::PostOnly {
            let limit_price = match (req.order_type, req.side) {
                (OrderType::Market, Side::Bid) => PriceTicks::MAX,
                (OrderType::Market, Side::Ask) => 1,
                _ => req.price,
            };
            self.match_incoming(
                order_id,
                req.agent_id,
                req.side,
                limit_price,
                &mut remaining,
                &mut filled_qty,
                &mut stp_cancelled_qty,
                &mut fills,
            );
        }

        let should_rest = matches!(req.order_type, OrderType::Limit | OrderType::PostOnly);
        let resting_qty = if should_rest && remaining > 0 {
            self.insert_resting(RestingOrder {
                order_id,
                agent_id: req.agent_id,
                price: req.price,
                remaining_qty: remaining,
            }, req.side);
            remaining
        } else {
            0
        };

        OrderAck {
            order_id,
            accepted: true,
            resting_qty,
            filled_qty,
            stp_cancelled_qty,
            reject_reason: None,
            fills,
        }
    }

    /// Cancels a single resting order by ID, returning the cancelled quantity if found.
    pub fn cancel_order(&mut self, order_id: OrderId) -> Option<Qty> {
        let loc = self.order_index.remove(&order_id)?;
        let book = match loc.side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        };
        let queue = book.get_mut(&loc.price)?;
        let pos = queue.iter().position(|o| o.order_id == order_id)?;
        let removed = queue.remove(pos)?;
        if queue.is_empty() {
            book.remove(&loc.price);
        }
        if let Some(acct) = self.accounts.get_mut(&loc.agent_id) {
            match loc.side {
                Side::Bid => acct.open_bid_qty -= removed.remaining_qty,
                Side::Ask => acct.open_ask_qty -= removed.remaining_qty,
            }
        }
        Some(removed.remaining_qty)
    }

    /// Cancels all resting orders belonging to `agent_id`, returning total cancelled qty.
    pub fn cancel_all_for_agent(&mut self, agent_id: AgentId) -> Qty {
        let ids: Vec<OrderId> = self
            .order_index
            .iter()
            .filter_map(|(&oid, loc)| if loc.agent_id == agent_id { Some(oid) } else { None })
            .collect();
        let mut total = 0;
        for oid in ids {
            if let Some(q) = self.cancel_order(oid) {
                total += q;
            }
        }
        total
    }

    /// Produces a top-`depth` L2 snapshot of the book.
    pub fn snapshot(&self, depth: usize) -> BookSnapshot {
        let bids = self
            .bids
            .iter()
            .rev()
            .take(depth)
            .map(|(&price, q)| Level2 {
                price,
                total_qty: q.iter().map(|o| o.remaining_qty).sum(),
                order_count: q.len(),
            })
            .collect();

        let asks = self
            .asks
            .iter()
            .take(depth)
            .map(|(&price, q)| Level2 {
                price,
                total_qty: q.iter().map(|o| o.remaining_qty).sum(),
                order_count: q.len(),
            })
            .collect();

        BookSnapshot {
            timestamp: self.timestamp,
            bids,
            asks,
            last_trade_price: self.last_trade_price,
            last_trade_qty: self.last_trade_qty,
            last_trade_side: self.last_trade_side,
            step_buy_volume: self.step_buy_volume,
            step_sell_volume: self.step_sell_volume,
            step_trade_count: self.step_trade_count,
        }
    }

    /// Verifies fundamental exchange invariants:
    /// 1. Book is never crossed (`best_bid < best_ask`).
    /// 2. Zero-sum cash conservation (`sum(cash) + fee_pool == 0`).
    /// 3. Zero-sum inventory conservation (`sum(inventory) == 0`).
    /// 4. Open order quantity accounting matches actual resting orders.
    pub fn verify_invariants(&self) -> Result<(), String> {
        if let (Some(b), Some(a)) = (self.best_bid(), self.best_ask()) {
            if b >= a {
                return Err(format!("Crossed book invariant violated: best_bid={b} >= best_ask={a}"));
            }
        }

        let total_cash: CashMicros = self.accounts.values().map(|a| a.cash_micros).sum();
        if total_cash + self.exchange_fee_pool_micros != 0 {
            return Err(format!(
                "Cash conservation violated: agent_cash={total_cash}, fee_pool={}",
                self.exchange_fee_pool_micros
            ));
        }

        let total_inv: Qty = self.accounts.values().map(|a| a.inventory).sum();
        if total_inv != 0 {
            return Err(format!("Inventory conservation violated: sum(inv)={total_inv}"));
        }

        // Verify open_bid_qty and open_ask_qty match resting orders exactly.
        let mut expected_bid: HashMap<AgentId, Qty> = HashMap::new();
        for queue in self.bids.values() {
            for o in queue {
                if o.remaining_qty <= 0 {
                    return Err(format!("Non-positive resting bid qty on order {}", o.order_id));
                }
                *expected_bid.entry(o.agent_id).or_default() += o.remaining_qty;
            }
        }
        let mut expected_ask: HashMap<AgentId, Qty> = HashMap::new();
        for queue in self.asks.values() {
            for o in queue {
                if o.remaining_qty <= 0 {
                    return Err(format!("Non-positive resting ask qty on order {}", o.order_id));
                }
                *expected_ask.entry(o.agent_id).or_default() += o.remaining_qty;
            }
        }
        for (&aid, acct) in &self.accounts {
            let eb = expected_bid.get(&aid).copied().unwrap_or(0);
            let ea = expected_ask.get(&aid).copied().unwrap_or(0);
            if acct.open_bid_qty != eb || acct.open_ask_qty != ea {
                return Err(format!(
                    "Open qty mismatch for agent {aid}: acct=({},{}) actual=({eb},{ea})",
                    acct.open_bid_qty, acct.open_ask_qty
                ));
            }
        }

        Ok(())
    }

    fn would_cross(&self, side: Side, price: PriceTicks) -> bool {
        match side {
            Side::Bid => self.best_ask().is_some_and(|a| price >= a),
            Side::Ask => self.best_bid().is_some_and(|b| price <= b),
        }
    }

    fn has_fok_liquidity(&self, taker_id: AgentId, side: Side, limit_price: PriceTicks, needed: Qty) -> bool {
        let mut avail = 0i64;
        match side {
            Side::Bid => {
                for (&p, queue) in &self.asks {
                    if p > limit_price {
                        break;
                    }
                    for o in queue {
                        if o.agent_id != taker_id {
                            avail += o.remaining_qty;
                            if avail >= needed {
                                return true;
                            }
                        }
                    }
                }
            }
            Side::Ask => {
                for (&p, queue) in self.bids.iter().rev() {
                    if p < limit_price {
                        break;
                    }
                    for o in queue {
                        if o.agent_id != taker_id {
                            avail += o.remaining_qty;
                            if avail >= needed {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    fn insert_resting(&mut self, order: RestingOrder, side: Side) {
        let oid = order.order_id;
        let price = order.price;
        let aid = order.agent_id;
        let qty = order.remaining_qty;

        let book = match side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        };
        book.entry(price).or_default().push_back(order);
        self.order_index.insert(
            oid,
            OrderLocator {
                side,
                price,
                agent_id: aid,
            },
        );
        if let Some(acct) = self.accounts.get_mut(&aid) {
            match side {
                Side::Bid => acct.open_bid_qty += qty,
                Side::Ask => acct.open_ask_qty += qty,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn match_incoming(
        &mut self,
        taker_order_id: OrderId,
        taker_id: AgentId,
        taker_side: Side,
        limit_price: PriceTicks,
        remaining: &mut Qty,
        filled_qty: &mut Qty,
        stp_cancelled_qty: &mut Qty,
        fills: &mut Vec<Fill>,
    ) {
        let maker_side = taker_side.opposite();

        while *remaining > 0 {
            let best_opp_price = match taker_side {
                Side::Bid => self.asks.keys().next().copied(),
                Side::Ask => self.bids.keys().next_back().copied(),
            };

            let Some(opp_price) = best_opp_price else {
                break;
            };

            let crosses = match taker_side {
                Side::Bid => opp_price <= limit_price,
                Side::Ask => opp_price >= limit_price,
            };
            if !crosses {
                break;
            }

            // Inspect front resting order at `opp_price`.
            let front_info = {
                let opp_book = match taker_side {
                    Side::Bid => &self.asks,
                    Side::Ask => &self.bids,
                };
                opp_book
                    .get(&opp_price)
                    .and_then(|q| q.front())
                    .map(|o| (o.order_id, o.agent_id, o.remaining_qty))
            };

            let Some((maker_oid, maker_id, maker_rem)) = front_info else {
                break;
            };

            // Self-Trade Prevention (CancelResting): strip stale resting order of same agent.
            if maker_id == taker_id {
                self.pop_front_resting(maker_side, opp_price, maker_oid, maker_id, maker_rem);
                *stp_cancelled_qty += maker_rem;
                self.self_trade_preventions += 1;
                continue;
            }

            let exec_qty = (*remaining).min(maker_rem);
            *remaining -= exec_qty;
            *filled_qty += exec_qty;

            // Update or pop front resting order.
            {
                let opp_book = match taker_side {
                    Side::Bid => &mut self.asks,
                    Side::Ask => &mut self.bids,
                };
                if let Some(queue) = opp_book.get_mut(&opp_price) {
                    if let Some(front) = queue.front_mut() {
                        front.remaining_qty -= exec_qty;
                        if front.remaining_qty == 0 {
                            queue.pop_front();
                            self.order_index.remove(&maker_oid);
                        }
                    }
                    if queue.is_empty() {
                        opp_book.remove(&opp_price);
                    }
                }
            }

            // Decrement maker open quantity.
            if let Some(maker_acct) = self.accounts.get_mut(&maker_id) {
                match maker_side {
                    Side::Bid => maker_acct.open_bid_qty -= exec_qty,
                    Side::Ask => maker_acct.open_ask_qty -= exec_qty,
                }
            }

            let fill = self.settle_fill(
                maker_oid,
                taker_order_id,
                maker_id,
                taker_id,
                taker_side,
                opp_price,
                exec_qty,
            );
            fills.push(fill);
        }
    }

    fn pop_front_resting(
        &mut self,
        side: Side,
        price: PriceTicks,
        order_id: OrderId,
        agent_id: AgentId,
        qty: Qty,
    ) {
        let book = match side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        };
        if let Some(queue) = book.get_mut(&price) {
            queue.pop_front();
            if queue.is_empty() {
                book.remove(&price);
            }
        }
        self.order_index.remove(&order_id);
        if let Some(acct) = self.accounts.get_mut(&agent_id) {
            match side {
                Side::Bid => acct.open_bid_qty -= qty,
                Side::Ask => acct.open_ask_qty -= qty,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_fill(
        &mut self,
        maker_order_id: OrderId,
        taker_order_id: OrderId,
        maker_id: AgentId,
        taker_id: AgentId,
        taker_side: Side,
        price: PriceTicks,
        qty: Qty,
    ) -> Fill {
        debug_assert_ne!(maker_id, taker_id, "Self-trade must never settle");

        let notional_ticks = (price as i128) * (qty as i128);
        let gross_cash = notional_ticks * CASH_SCALE;
        let maker_fee_micros = notional_ticks * (self.fees.maker_fee_bps as i128);
        let taker_fee_micros = notional_ticks * (self.fees.taker_fee_bps as i128);

        self.exchange_fee_pool_micros += maker_fee_micros + taker_fee_micros;

        let dir = taker_side.sign() as i128; // +1 if taker buys, -1 if taker sells

        {
            let taker_acct = self.accounts.entry(taker_id).or_default();
            taker_acct.cash_micros -= dir * gross_cash + taker_fee_micros;
            taker_acct.inventory += (dir as i64) * qty;
            taker_acct.total_volume += qty;
            taker_acct.taker_volume += qty;
            taker_acct.fill_count += 1;
        }
        {
            let maker_acct = self.accounts.entry(maker_id).or_default();
            maker_acct.cash_micros += dir * gross_cash - maker_fee_micros;
            maker_acct.inventory -= (dir as i64) * qty;
            maker_acct.total_volume += qty;
            maker_acct.maker_volume += qty;
            maker_acct.fill_count += 1;
        }

        self.last_trade_price = Some(price);
        self.last_trade_qty = qty;
        self.last_trade_side = Some(taker_side);
        match taker_side {
            Side::Bid => self.step_buy_volume += qty,
            Side::Ask => self.step_sell_volume += qty,
        }
        self.step_trade_count += 1;
        self.total_fills += 1;

        Fill {
            timestamp: self.timestamp,
            maker_order_id,
            taker_order_id,
            maker_id,
            taker_id,
            taker_side,
            price,
            qty,
            maker_fee_micros,
            taker_fee_micros,
        }
    }
}
