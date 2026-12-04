**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** S Harshitha  
**Institution & Roll Identifier:** Vellore Institute of Technology, VIT, Vellore | 23BAI0069  
**GitHub Repository Link:** https://github.com/<your-username>/yubi-challenge-aegis-mm  
**Target Commit Hash:** `<REPLACE_WITH_FROZEN_COMMIT_SHA>`

## 1. Problem Definition
Automated market makers quote two-sided liquidity (`bid`/`ask`) to earn spread while controlling inventory risk. In adversarial venues, naive quoters suffer **adverse selection**: informed snipers pick off stale quotes after fundamental jumps, while Hawkes sweepers and spoofers trap makers in toxic inventory before dislocations. The goal is a deterministic, low-latency market maker maximizing risk-adjusted PnL across shifting regimes while enforcing strict inventory, non-crossing, and conservation invariants.

## 2. Solution Approach with Usecase
**User Flow:**
1. Run `cargo run --release --locked` (or Docker) to launch the priority-rotated arena against `VanillaAS-MM` and `NaiveSymmetric-MM`.
2. Each tick, the exchange publishes an L2 snapshot and tape volume; Aegis-MM updates fair value and toxicity, computes asymmetric quotes, enforces a pre-trade safety firewall, and submits `PostOnly` orders.
3. The harness audits invariants every tick and emits a console leaderboard, `reports/benchmark_results.json`, and `reports/aegis_report.html`.

**Trade-Off Rationale:** Rather than widening both sides uniformly under stress—losing benign flow—Aegis-MM widens **asymmetrically** on the toxic-threatened side while keeping the safe side competitive.

## 3. User Interface Design
Provides two offline interfaces: (1) a CLI leaderboard showing PnL, annualized Sharpe, Max Drawdown, 5-tick markout, p99 latency, and invariant audit status; and (2) `reports/aegis_report.html`, a standalone HTML5 Canvas dashboard plotting cumulative equity across shaded toxic regimes, inventory vs. `±Q_max`, and toxicity posterior $\theta_t$.

## 4. System Architecture & Technical Approach
- **Fixed-Point Ledger:** Integer prices (`i64`), lots (`i64`), and scaled micro-cash (`i128`, `10,000` units per tick-lot so `1 bps` is exact integer math).
- **Anti-Spoofed Fair Value ($\hat{S}_t$):** Blends BBO microprice with multi-level OBI weighted by $(1-\theta_t)$ to resist spoof layers, plus EWMA variance $\hat{\sigma}_t^2$.
- **Bayesian Toxicity Posterior ($\theta_t \in [0,1]$) & Direction ($\phi_t \in [-1,1]$):** Fuses volume-synchronized **VPIN**, 3-tick realized markouts on own maker fills, volatility surge, trade burstiness, and unilateral fill streaks via log-odds sigmoid.
- **Asymmetric Avellaneda-Stoikov:** Risk aversion $\gamma_t = \gamma_0(1 + \alpha_{\text{tox}}\theta_t + \alpha_{\text{inv}}(q_t/Q_{\max})^2)$, reservation $r_t = \hat{S}_t - q_t\gamma_t\hat{\sigma}_t^2\tau + 0.45\phi_t\theta_t\hat{\sigma}_t$, and directional padding gated on $\theta_t > 0.35$.
- **Data Structures:** `BTreeMap` + `VecDeque` + `HashMap` LOB; fixed-capacity `VecDeque` buffers in Aegis-MM for zero hot-path allocations.

## 5. Invariants, Concurrency & Edge Conditions
**Enforced Invariants:** (1) Zero-sum conservation (`sum(cash_micros) + fee_pool == 0`, `sum(inventory) == 0`); (2) non-crossed book (`best_bid < best_ask`) and quotes (`bid < ask`); (3) hard ceiling (`|inventory + open_side| <= Q_max`) and zero self-trades (`CancelResting` STP); (4) `DeRiskOnly` breaker at $\theta_t \ge 0.91$.

**Tested Cases:** Empty/one-sided books, 1-tick spread, `Q_max = 1`, `FOK` under STP, `PostOnly` rejections, 5,000-order fuzzing, determinism, and OOS stress suites (`tests/lob_invariants.rs`, `tests/agent_and_arena_invariants.rs`; 9/9 passing).

## 6. Empirical Benchmarks & Performance Metrics
Environment: Rust `--release`, `steps = 3000`, `Q_max = 24`, `quote_qty = 4`, fees `-1/+3 bps`, `DynamicAdversarialMix`, `seed = 20261206`:
- **Single-Seed (69,429 steps/sec, 43.21 ms):** `Aegis-MM` **14,357.00** PnL, **119.44** Ann. Sharpe, **237.57** MaxDD, **1.46 bps** 5-tick markout, **500 ns** p99 latency; vs `VanillaAS-MM` (**11,610.83** PnL, **79.95** Sharpe, **323.36** MaxDD); vs `NaiveSymmetric-MM` (**11,205.97** PnL, **52.38** Sharpe, **464.96** MaxDD).
- **20-Seed OOS (40,000 ticks):** **100.0% win rate** vs both baselines (**8,859.85** vs **7,054.08** vs **4,702.55** mean PnL; **101.26** vs **60.15** vs **23.65** mean Sharpe; **0** violations).

## 7. Trade-Off Analysis & Scalability Limits
Single-threaded zero-crate execution guarantees reproducibility and `500 ns` p99 latency, trading away multi-node horizontal scaling. At 10× scale (multi-symbol / 100k+ ticks/sec), `BTreeMap` allocations and per-tick `snapshot(5)` clones become bottlenecks. **Remediation:** shard symbols across pinned thread-per-core actors over lock-free SPSC queues using flat tick arrays.

## 8. AI Assistance Audit Log (Mandatory)
**Tools Used:** Antigravity AI engineering assistant (Google Gemini) for Rust scaffolding and invariant tests.  
**Flawed AI Logic & Fix:** Initial quoting in `src/agent/aegis.rs` combined an un-gated `sym_pad = 0.35 * theta * sigma` with `floor()`/`ceil()` rounding. Whenever `half_spread` rose from `1.00` to `1.05` ticks under mild noise, `floor`/`ceil` doubled spread from 2 to 4 ticks, starving FIFO priority against `VanillaAS-MM` (`5,130` vs `10,698` volume, `0%` OOS win rate). **Fix:** Switched to `.round()` and gated symmetric padding on `active_tox = ((theta - 0.35)/0.65).clamp(0,1)`, raising 20-seed OOS PnL win rate from `0%` to `100%`.
