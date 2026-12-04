# Aegis-MM: Toxicity-Aware Fixed-Point Adversarial Market-Making Agent

**Yubi Engineering Campus Challenge — Problem 3: Adversarial Market-Making Agent (Bonus Track: The Yubi Market-Making Challenge)**

Aegis-MM is a deterministic, zero-external-dependency Rust market-making engine and multi-agent tournament arena designed to capture spread profitably in calm flow while remaining resilient against latency-arbitrage snipers, Hawkes-excited directional sweepers, spoofing traps, and flash-crash liquidity shocks.

---

## One-Command Execution Routine

Run the complete build, automated invariant test suite, 3,000-tick head-to-head tournament, 20-seed out-of-sample validation (40,000 additional ticks), and HTML/JSON telemetry generation in under 15 seconds:

```bash
cargo test --locked && cargo run --release --locked
```

Or via `make` (runs both `cargo test --locked` and `cargo run --release --locked`):

```bash
make run
```

Or via Docker (runs all tests during `docker build`, then executes the tournament container):

```bash
docker build -t aegis-mm . && docker run --rm aegis-mm
```

> **Windows Note:** If `link.exe` is not on your default `PATH`, run from a Visual Studio Developer Command Prompt or invoke `"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && cargo run --release --locked`.

---

## Architectural Execution Flow

```text
  +------------------------+      Latent Jump + Stochastic Vol
  |  AdversarialMarket     |----------------------------------+
  | (Markov 5-Regime Flow) |                                  |
  +-----------+------------+                                  v
              | 1. Snipers probe stale resting quotes   +-----+--------------+
              +---------------------------------------->|  LimitOrderBook    |
              |                                         | (Price-Time FIFO,  |
              | 3. Noise + Hawkes Sweeps + Spoof Traps  |  i128 Conservation,|
              +---------------------------------------->|  STP, PostOnly)    |
                                                        +-----+--------------+
                                                              ^
  +------------------------+      2. Rotated Quote Refresh    |
  |  Market Makers (Arena) |<-- Snapshot + Tape + Own Fills --+
  |  1. Aegis-MM (Ours)    |--- PostOnly Quotes (Pre-Trade Firewall) -->+
  |  2. VanillaAS-MM       |
  |  3. NaiveSymmetric-MM  |
  +------------------------+
              |
              v
  +------------------------+
  | Telemetry & Invariants |--> Console Leaderboard + reports/benchmark_results.json
  | (0-Violation Audit)    |--> Interactive Offline Dashboard: reports/aegis_report.html
  +------------------------+
```

### Repository Layout

| Path | Responsibility |
| :--- | :--- |
| `src/types.rs` | Fixed-point ticks (`PriceTicks = i64`), lots (`Qty = i64`), and scaled micro-cash (`CashMicros = i128`). |
| `src/rng.rs` | Cross-platform deterministic `Xoshiro256++` PRNG + Box-Muller / Poisson samplers. |
| `src/lob.rs` | FIFO Limit Order Book (`Limit`, `PostOnly`, `Ioc`, `Fok`, `Market`), Self-Trade Prevention, exact zero-sum ledger checks. |
| `src/market.rs` | Dynamic Markov-switching adversarial regimes (`CalmPoisson`, `InformedSniper`, `ToxicHawkesSweep`, `FlashShock`, `MeanRevertingWhale`). |
| `src/agent/aegis.rs` | **Aegis-MM**: anti-spoofed microprice, signed VPIN, realized markout tracker, Bayesian toxicity posterior, asymmetric AS quoting, pre-trade safety firewall. |
| `src/agent/mod.rs` | `MarketMaker` trait + `VanillaAvellanedaStoikovMm` and `NaiveSymmetricMm` baselines. |
| `src/arena.rs` | Priority-rotated head-to-head tournament engine, nanosecond latency profiler, 5-tick ground-truth markout scorer. |
| `src/telemetry.rs` | Terminal summary, JSON metrics exporter, and zero-CDN interactive HTML5 Canvas dashboard. |
| `tests/` | Automated unit, edge-case, fuzz conservation, circuit-breaker, determinism, and OOS generalization tests. |

---

## CLI Options & Verification

```bash
# Run full automated unit, edge-case, and invariant test suite
cargo test --locked

# Customize scenario, steps, or out-of-sample seed count
cargo run --release --locked -- --scenario gauntlet --steps 3000 --oos-seeds 20 --out-dir reports
```

Supported scenarios: `mix` (`DynamicAdversarialMix`), `calm` (`CalmBaseline`), `gauntlet` (`PredatorGauntlet`), `flash` (`FlashCrashStress`).
