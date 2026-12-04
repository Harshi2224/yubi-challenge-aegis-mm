//! Unit, edge-case, and conservation-invariant tests for `LimitOrderBook`.

use aegis_mm::lob::LimitOrderBook;
use aegis_mm::rng::DeterministicRng;
use aegis_mm::types::{FeeSchedule, OrderRequest, OrderType, RejectReason, Side};

#[test]
fn fifo_price_time_priority_and_partial_fill() {
    let mut lob = LimitOrderBook::new(FeeSchedule {
        maker_fee_bps: 0,
        taker_fee_bps: 0,
    });
    let a1 = lob.submit_order(OrderRequest {
        agent_id: 1,
        side: Side::Ask,
        order_type: OrderType::Limit,
        price: 100,
        qty: 5,
    });
    let a2 = lob.submit_order(OrderRequest {
        agent_id: 2,
        side: Side::Ask,
        order_type: OrderType::Limit,
        price: 100,
        qty: 5,
    });
    assert!(a1.accepted && a2.accepted);

    let taker = lob.submit_order(OrderRequest {
        agent_id: 3,
        side: Side::Bid,
        order_type: OrderType::Ioc,
        price: 100,
        qty: 7,
    });
    assert_eq!(taker.filled_qty, 7);
    assert_eq!(taker.fills.len(), 2);
    assert_eq!(taker.fills[0].maker_id, 1);
    assert_eq!(taker.fills[0].qty, 5);
    assert_eq!(taker.fills[1].maker_id, 2);
    assert_eq!(taker.fills[1].qty, 2);
    assert_eq!(lob.account(2).open_ask_qty, 3);
    assert!(lob.verify_invariants().is_ok());
}

#[test]
fn post_only_rejects_crossing_and_never_takes_liquidity() {
    let mut lob = LimitOrderBook::new(FeeSchedule::default());
    lob.submit_order(OrderRequest {
        agent_id: 1,
        side: Side::Ask,
        order_type: OrderType::Limit,
        price: 100,
        qty: 10,
    });

    let cross = lob.submit_order(OrderRequest {
        agent_id: 2,
        side: Side::Bid,
        order_type: OrderType::PostOnly,
        price: 100,
        qty: 5,
    });
    assert!(!cross.accepted);
    assert_eq!(cross.reject_reason, Some(RejectReason::PostOnlyWouldCross));
    assert_eq!(cross.filled_qty, 0);

    let ok = lob.submit_order(OrderRequest {
        agent_id: 2,
        side: Side::Bid,
        order_type: OrderType::PostOnly,
        price: 99,
        qty: 5,
    });
    assert!(ok.accepted);
    assert_eq!(ok.resting_qty, 5);
    assert!(lob.verify_invariants().is_ok());
}

#[test]
fn self_trade_prevention_and_fok_atomicity() {
    let mut lob = LimitOrderBook::new(FeeSchedule::default());
    // Agent 1 rests 5 lots, Agent 2 rests 4 lots at same ask price 100.
    lob.submit_order(OrderRequest {
        agent_id: 1,
        side: Side::Ask,
        order_type: OrderType::Limit,
        price: 100,
        qty: 5,
    });
    lob.submit_order(OrderRequest {
        agent_id: 2,
        side: Side::Ask,
        order_type: OrderType::Limit,
        price: 100,
        qty: 4,
    });

    // Agent 1 sends FOK bid for 6 lots: own 5 lots excluded by STP, only 4 available -> must reject atomically.
    let fok_fail = lob.submit_order(OrderRequest {
        agent_id: 1,
        side: Side::Bid,
        order_type: OrderType::Fok,
        price: 100,
        qty: 6,
    });
    assert!(!fok_fail.accepted);
    assert_eq!(fok_fail.reject_reason, Some(RejectReason::FokInsufficientLiquidity));
    assert_eq!(lob.account(1).open_ask_qty, 5);

    // Agent 1 sends Limit bid for 6 lots at 100: STP cancels own 5 ask, fills 4 from Agent 2, rests 2.
    let limit_stp = lob.submit_order(OrderRequest {
        agent_id: 1,
        side: Side::Bid,
        order_type: OrderType::Limit,
        price: 100,
        qty: 6,
    });
    assert!(limit_stp.accepted);
    assert_eq!(limit_stp.stp_cancelled_qty, 5);
    assert_eq!(limit_stp.filled_qty, 4);
    assert_eq!(limit_stp.resting_qty, 2);
    assert_eq!(lob.account(1).inventory, 4);
    assert_eq!(lob.account(2).inventory, -4);
    assert!(lob.verify_invariants().is_ok());
}

#[test]
fn edge_cases_invalid_orders_and_empty_market_sweep() {
    let mut lob = LimitOrderBook::new(FeeSchedule::default());

    let bad_qty = lob.submit_order(OrderRequest {
        agent_id: 1,
        side: Side::Bid,
        order_type: OrderType::Limit,
        price: 100,
        qty: 0,
    });
    assert!(!bad_qty.accepted);
    assert_eq!(bad_qty.reject_reason, Some(RejectReason::NonPositiveQty));

    let bad_price = lob.submit_order(OrderRequest {
        agent_id: 1,
        side: Side::Bid,
        order_type: OrderType::Limit,
        price: 0,
        qty: 5,
    });
    assert!(!bad_price.accepted);
    assert_eq!(bad_price.reject_reason, Some(RejectReason::NonPositivePrice));

    // Market order on empty book does not panic and leaves zero resting qty.
    let mkt = lob.submit_order(OrderRequest {
        agent_id: 1,
        side: Side::Bid,
        order_type: OrderType::Market,
        price: 0,
        qty: 10,
    });
    assert!(mkt.accepted);
    assert_eq!(mkt.filled_qty, 0);
    assert_eq!(mkt.resting_qty, 0);
    assert!(lob.cancel_order(999_999).is_none());
    assert!(lob.verify_invariants().is_ok());
}

#[test]
fn randomized_fuzz_stress_preserves_exact_conservation_and_non_crossed_book() {
    let mut lob = LimitOrderBook::new(FeeSchedule::default());
    let mut rng = DeterministicRng::from_seed(0xDEAD_BEEF_CAFE_1234);
    let mut active_ids = Vec::new();

    for step in 0..5_000u64 {
        lob.advance_time(step);
        let agent_id = rng.gen_range_i64(1, 10) as u32;
        let side = if rng.bernoulli(0.5) { Side::Bid } else { Side::Ask };
        let price = rng.gen_range_i64(9_985, 10_015);
        let qty = rng.gen_range_i64(1, 12);

        let r = rng.next_f64();
        if r < 0.20 && !active_ids.is_empty() {
            let idx = (rng.next_u64() as usize) % active_ids.len();
            let oid = active_ids.swap_remove(idx);
            lob.cancel_order(oid);
        } else {
            let order_type = if r < 0.55 {
                OrderType::Limit
            } else if r < 0.75 {
                OrderType::PostOnly
            } else if r < 0.88 {
                OrderType::Ioc
            } else if r < 0.96 {
                OrderType::Fok
            } else {
                OrderType::Market
            };
            let ack = lob.submit_order(OrderRequest {
                agent_id,
                side,
                order_type,
                price,
                qty,
            });
            for f in &ack.fills {
                assert_ne!(f.maker_id, f.taker_id, "Self-trade occurred in fuzz run");
            }
            if ack.accepted && ack.resting_qty > 0 {
                active_ids.push(ack.order_id);
            }
        }

        if let Err(e) = lob.verify_invariants() {
            panic!("LOB invariant broken at fuzz step {step}: {e}");
        }
    }
    assert!(lob.total_fills() > 100);
}
