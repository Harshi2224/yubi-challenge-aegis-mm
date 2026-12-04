//! Console reporting, JSON benchmark export, and self-contained HTML5 SVG telemetry dashboard.

use std::fs;
use std::path::Path;

use crate::arena::{AgentMetrics, TournamentResult};
use crate::market::MarketRegime;

/// Summary across multiple out-of-sample randomized seeds.
#[derive(Debug, Clone)]
pub struct MultiSeedSummary {
    pub profile_name: String,
    pub seed_count: usize,
    pub steps_per_seed: u64,
    pub aegis_mean_pnl: f64,
    pub vanilla_mean_pnl: f64,
    pub naive_mean_pnl: f64,
    pub aegis_win_rate_vs_vanilla: f64,
    pub aegis_win_rate_vs_naive: f64,
    pub aegis_mean_markout_bps: f64,
    pub vanilla_mean_markout_bps: f64,
    pub naive_mean_markout_bps: f64,
    pub aegis_mean_sharpe: f64,
    pub vanilla_mean_sharpe: f64,
    pub naive_mean_sharpe: f64,
    pub all_invariants_passed: bool,
}

/// Prints a formatted tournament leaderboard and invariant audit to stdout.
pub fn print_console_report(res: &TournamentResult, mc: Option<&MultiSeedSummary>) {
    println!("==========================================================================================");
    println!("  AEGIS-MM :: ADVERSARIAL MARKET-MAKING ARENA  (Scenario: {}, Seed: {}, Steps: {})",
        res.config.profile.name(), res.config.seed, res.config.steps);
    println!("  Wall Time: {:.2} ms | Exchange Fills: {} | Throughput: {:.0} steps/sec",
        res.wall_time_ms,
        res.total_exchange_fills,
        (res.config.steps as f64) / (res.wall_time_ms / 1000.0).max(1e-6));
    println!("==========================================================================================");
    println!(
        "{:<20} {:>10} {:>8} {:>9} {:>8} {:>9} {:>9} {:>10}",
        "Agent", "PnL(ticks)", "Sharpe*", "MaxDD", "Volume", "Max|Q|", "Markout5t", "p99(ns)"
    );
    println!("------------------------------------------------------------------------------------------");
    for a in &res.agents {
        println!(
            "{:<20} {:>10.2} {:>8.2} {:>9.2} {:>8} {:>9} {:>8.2}bp {:>10}",
            a.name,
            a.final_equity_ticks,
            a.sharpe_annualized,
            a.max_drawdown_ticks,
            a.total_volume,
            a.max_abs_inventory,
            a.avg_markout_5t_bps,
            a.p99_latency_ns
        );
    }
    println!("------------------------------------------------------------------------------------------");
    println!("  *Annualized Sharpe scaled by sqrt(252*390). Markout5t = 5-tick post-fill adverse selection.");
    println!(
        "  Invariants Verified ({} ticks): PASS={} | ConservationViolations={} | CrossedBook={} | InvBound={} | CrossedQuote={} | STP={}",
        res.invariants.ticks_verified,
        res.invariants.all_passed(),
        res.invariants.conservation_violations,
        res.invariants.crossed_book_violations,
        res.invariants.inventory_bound_violations,
        res.invariants.crossed_quote_violations,
        res.invariants.self_trade_preventions
    );

    if let Some(m) = mc {
        println!("------------------------------------------------------------------------------------------");
        println!(
            "  OUT-OF-SAMPLE MULTI-SEED VALIDATION ({} seeds x {} steps | {})",
            m.seed_count, m.steps_per_seed, m.profile_name
        );
        println!(
            "  Mean PnL     -> Aegis: {:>8.2} | VanillaAS: {:>8.2} | Naive: {:>8.2}",
            m.aegis_mean_pnl, m.vanilla_mean_pnl, m.naive_mean_pnl
        );
        println!(
            "  Mean Sharpe* -> Aegis: {:>8.2} | VanillaAS: {:>8.2} | Naive: {:>8.2}",
            m.aegis_mean_sharpe, m.vanilla_mean_sharpe, m.naive_mean_sharpe
        );
        println!(
            "  5t Markout   -> Aegis: {:>6.2}bp | VanillaAS: {:>6.2}bp | Naive: {:>6.2}bp",
            m.aegis_mean_markout_bps, m.vanilla_mean_markout_bps, m.naive_mean_markout_bps
        );
        println!(
            "  Head-to-Head Win Rate -> vs VanillaAS: {:.1}% | vs Naive: {:.1}% | All Invariants: {}",
            m.aegis_win_rate_vs_vanilla * 100.0,
            m.aegis_win_rate_vs_naive * 100.0,
            m.all_invariants_passed
        );
    }
    println!("==========================================================================================");
}

/// Writes machine-readable JSON benchmark metrics and an offline interactive HTML dashboard.
pub fn write_reports(
    out_dir: &Path,
    res: &TournamentResult,
    mc: Option<&MultiSeedSummary>,
) -> Result<(String, String), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("Failed creating {}: {e}", out_dir.display()))?;

    let json_path = out_dir.join("benchmark_results.json");
    let html_path = out_dir.join("aegis_report.html");

    let json_str = build_json(res, mc);
    fs::write(&json_path, json_str).map_err(|e| format!("Failed writing JSON: {e}"))?;

    let html_str = build_html(res, mc);
    fs::write(&html_path, html_str).map_err(|e| format!("Failed writing HTML: {e}"))?;

    Ok((
        json_path.to_string_lossy().into_owned(),
        html_path.to_string_lossy().into_owned(),
    ))
}

fn agent_json(a: &AgentMetrics) -> String {
    format!(
        r#"    {{
      "agent_id": {},
      "name": "{}",
      "final_equity_ticks": {:.4},
      "sharpe_step": {:.6},
      "sharpe_annualized": {:.4},
      "max_drawdown_ticks": {:.4},
      "total_volume": {},
      "fill_count": {},
      "maker_ratio": {:.4},
      "final_inventory": {},
      "max_abs_inventory": {},
      "avg_abs_inventory": {:.4},
      "avg_markout_5t_bps": {:.4},
      "circuit_breaker_trips": {},
      "p50_latency_ns": {},
      "p95_latency_ns": {},
      "p99_latency_ns": {},
      "max_latency_ns": {}
    }}"#,
        a.agent_id,
        a.name,
        a.final_equity_ticks,
        a.sharpe_step,
        a.sharpe_annualized,
        a.max_drawdown_ticks,
        a.total_volume,
        a.fill_count,
        a.maker_ratio,
        a.final_inventory,
        a.max_abs_inventory,
        a.avg_abs_inventory,
        a.avg_markout_5t_bps,
        a.circuit_breaker_trips,
        a.p50_latency_ns,
        a.p95_latency_ns,
        a.p99_latency_ns,
        a.max_latency_ns
    )
}

fn build_json(res: &TournamentResult, mc: Option<&MultiSeedSummary>) -> String {
    let agents_json: Vec<String> = res.agents.iter().map(agent_json).collect();
    let mc_block = if let Some(m) = mc {
        format!(
            r#",
  "multi_seed_oos": {{
    "profile": "{}",
    "seed_count": {},
    "steps_per_seed": {},
    "aegis_mean_pnl": {:.4},
    "vanilla_mean_pnl": {:.4},
    "naive_mean_pnl": {:.4},
    "aegis_win_rate_vs_vanilla": {:.4},
    "aegis_win_rate_vs_naive": {:.4},
    "aegis_mean_markout_bps": {:.4},
    "vanilla_mean_markout_bps": {:.4},
    "naive_mean_markout_bps": {:.4},
    "aegis_mean_sharpe": {:.4},
    "vanilla_mean_sharpe": {:.4},
    "naive_mean_sharpe": {:.4},
    "all_invariants_passed": {}
  }}"#,
            m.profile_name,
            m.seed_count,
            m.steps_per_seed,
            m.aegis_mean_pnl,
            m.vanilla_mean_pnl,
            m.naive_mean_pnl,
            m.aegis_win_rate_vs_vanilla,
            m.aegis_win_rate_vs_naive,
            m.aegis_mean_markout_bps,
            m.vanilla_mean_markout_bps,
            m.naive_mean_markout_bps,
            m.aegis_mean_sharpe,
            m.vanilla_mean_sharpe,
            m.naive_mean_sharpe,
            m.all_invariants_passed
        )
    } else {
        String::new()
    };

    format!(
        r#"{{
  "scenario": "{}",
  "seed": {},
  "steps": {},
  "wall_time_ms": {:.3},
  "total_exchange_fills": {},
  "invariants": {{
    "all_passed": {},
    "ticks_verified": {},
    "conservation_violations": {},
    "crossed_book_violations": {},
    "inventory_bound_violations": {},
    "crossed_quote_violations": {},
    "self_trade_preventions": {}
  }},
  "agents": [
{}
  ]{}
}}
"#,
        res.config.profile.name(),
        res.config.seed,
        res.config.steps,
        res.wall_time_ms,
        res.total_exchange_fills,
        res.invariants.all_passed(),
        res.invariants.ticks_verified,
        res.invariants.conservation_violations,
        res.invariants.crossed_book_violations,
        res.invariants.inventory_bound_violations,
        res.invariants.crossed_quote_violations,
        res.invariants.self_trade_preventions,
        agents_json.join(",\n"),
        mc_block
    )
}

fn downsample_indices(len: usize, max_points: usize) -> Vec<usize> {
    if len <= max_points {
        return (0..len).collect();
    }
    let step = (len as f64) / (max_points as f64);
    let mut idxs = Vec::with_capacity(max_points);
    for i in 0..max_points {
        let idx = ((i as f64) * step).floor() as usize;
        idxs.push(idx.min(len - 1));
    }
    idxs
}

fn build_html(res: &TournamentResult, mc: Option<&MultiSeedSummary>) -> String {
    let idxs = downsample_indices(res.series.len(), 320);

    let steps_js: Vec<String> = idxs.iter().map(|&i| res.series[i].step.to_string()).collect();
    let aegis_js: Vec<String> = idxs.iter().map(|&i| format!("{:.2}", res.series[i].aegis_equity)).collect();
    let vanilla_js: Vec<String> = idxs.iter().map(|&i| format!("{:.2}", res.series[i].vanilla_equity)).collect();
    let naive_js: Vec<String> = idxs.iter().map(|&i| format!("{:.2}", res.series[i].naive_equity)).collect();
    let inv_js: Vec<String> = idxs.iter().map(|&i| res.series[i].aegis_inv.to_string()).collect();
    let tox_js: Vec<String> = idxs.iter().map(|&i| format!("{:.3}", res.series[i].aegis_toxicity)).collect();
    let regime_js: Vec<String> = idxs
        .iter()
        .map(|&i| {
            let code = match res.series[i].regime {
                MarketRegime::CalmPoisson => 0,
                MarketRegime::InformedSniper => 1,
                MarketRegime::ToxicHawkesSweep => 2,
                MarketRegime::FlashShock => 3,
                MarketRegime::MeanRevertingWhale => 4,
            };
            code.to_string()
        })
        .collect();

    let aegis = &res.agents[0];
    let vanilla = &res.agents[1];
    let naive = &res.agents[2];

    let mc_html = if let Some(m) = mc {
        format!(
            r#"<section class="card">
  <h2>Out-of-Sample Multi-Seed Generalization ({} Seeds × {} Steps)</h2>
  <div class="grid-4">
    <div class="stat"><div class="lbl">Aegis Mean PnL</div><div class="val good">{:.1} ticks</div></div>
    <div class="stat"><div class="lbl">VanillaAS Mean PnL</div><div class="val">{:.1} ticks</div></div>
    <div class="stat"><div class="lbl">Win Rate vs VanillaAS</div><div class="val good">{:.1}%</div></div>
    <div class="stat"><div class="lbl">Win Rate vs NaiveMM</div><div class="val good">{:.1}%</div></div>
  </div>
</section>"#,
            m.seed_count, m.steps_per_seed, m.aegis_mean_pnl, m.vanilla_mean_pnl,
            m.aegis_win_rate_vs_vanilla * 100.0, m.aegis_win_rate_vs_naive * 100.0
        )
    } else {
        String::new()
    };

    let inv_badge = if res.invariants.all_passed() {
        r#"<span class="badge pass">ALL INVARIANTS VERIFIED (0 VIOLATIONS)</span>"#
    } else {
        r#"<span class="badge fail">INVARIANT VIOLATION DETECTED</span>"#
    };

    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Aegis-MM :: Adversarial Market-Making Telemetry</title>
<style>
  :root {{
    --bg: #0b1020; --panel: #131b2e; --border: #23304f;
    --text: #e6ecf8; --muted: #8fa3c7; --accent: #38bdf8;
    --good: #34d399; --warn: #fbbf24; --bad: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
  header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
  h1 {{ margin: 0; font-size: 22px; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 12px 0; font-size: 15px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .badge {{ padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .badge.pass {{ background: rgba(52,211,153,0.16); color: var(--good); border: 1px solid rgba(52,211,153,0.4); }}
  .badge.fail {{ background: rgba(248,113,113,0.16); color: var(--bad); border: 1px solid rgba(248,113,113,0.4); }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
  .stat {{ background: rgba(255,255,255,0.03); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }}
  .lbl {{ font-size: 12px; color: var(--muted); }}
  .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .good {{ color: var(--good); }}
  .bad {{ color: var(--bad); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: right; padding: 9px 10px; border-bottom: 1px solid var(--border); }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
  canvas {{ width: 100%; height: 270px; display: block; }}
  .legend {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Aegis-MM :: Adversarial Market-Making Tournament Telemetry</h1>
      <div class="sub">Scenario: {scenario} | Seed: {seed} | Steps: {steps} | Q_max: &plusmn;{qmax} | Wall Time: {wall:.2} ms</div>
    </div>
    {inv_badge}
  </header>

  <section class="card">
    <h2>Head-to-Head Leaderboard</h2>
    <table>
      <thead>
        <tr>
          <th>Agent</th><th>Final PnL (ticks)</th><th>Sharpe (Ann.)</th><th>Max Drawdown</th>
          <th>Total Volume</th><th>Max |Inv|</th><th>5-Tick Markout</th><th>p99 Latency (ns)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>{a_name}</strong></td>
          <td class="good">{a_pnl:.2}</td><td>{a_sh:.2}</td><td>{a_dd:.2}</td>
          <td>{a_vol}</td><td>{a_q}</td><td>{a_mk:.2} bps</td><td>{a_p99}</td>
        </tr>
        <tr>
          <td>{v_name}</td>
          <td>{v_pnl:.2}</td><td>{v_sh:.2}</td><td>{v_dd:.2}</td>
          <td>{v_vol}</td><td>{v_q}</td><td>{v_mk:.2} bps</td><td>{v_p99}</td>
        </tr>
        <tr>
          <td>{n_name}</td>
          <td>{n_pnl:.2}</td><td>{n_sh:.2}</td><td>{n_dd:.2}</td>
          <td>{n_vol}</td><td>{n_q}</td><td>{n_mk:.2} bps</td><td>{n_p99}</td>
        </tr>
      </tbody>
    </table>
  </section>

  {mc_html}

  <section class="card">
    <h2>Cumulative Mark-to-Market Equity Across Adversarial Regimes</h2>
    <div class="legend">
      <span><i class="dot" style="background:#34d399"></i>Aegis-MM (Ours)</span>
      <span><i class="dot" style="background:#38bdf8"></i>VanillaAS-MM</span>
      <span><i class="dot" style="background:#f87171"></i>NaiveSymmetric-MM</span>
      <span><i class="dot" style="background:rgba(248,113,113,0.28)"></i>Toxic / Sniper / Flash Regimes</span>
    </div>
    <canvas id="eqChart"></canvas>
  </section>

  <section class="card">
    <h2>Aegis-MM Inventory Bound (&plusmn;{qmax}) &amp; Bayesian Toxicity Posterior (&theta;<sub>t</sub>)</h2>
    <div class="legend">
      <span><i class="dot" style="background:#38bdf8"></i>Inventory q<sub>t</sub></span>
      <span><i class="dot" style="background:#fbbf24"></i>Toxicity &theta;<sub>t</sub> &isin; [0, 1] (scaled &times;{qmax})</span>
    </div>
    <canvas id="invChart"></canvas>
  </section>
</div>

<script>
const steps = [{steps_js}];
const aegisEq = [{aegis_js}];
const vanillaEq = [{vanilla_js}];
const naiveEq = [{naive_js}];
const invSeries = [{inv_js}];
const toxSeries = [{tox_js}];
const regimes = [{regime_js}];
const Q_MAX = {qmax};

function drawChart(canvasId, seriesList, options) {{
  const c = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth;
  const h = c.clientHeight;
  c.width = w * dpr;
  c.height = h * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);

  const pad = {{ l: 56, r: 16, t: 14, b: 24 }};
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  let minY = options.minY ?? Infinity;
  let maxY = options.maxY ?? -Infinity;
  if (options.minY === undefined || options.maxY === undefined) {{
    for (const s of seriesList) {{
      for (const v of s.data) {{
        if (v < minY) minY = v;
        if (v > maxY) maxY = v;
      }}
    }}
    const margin = (maxY - minY) * 0.08 || 1;
    minY -= margin; maxY += margin;
  }}

  const xOf = i => pad.l + (i / Math.max(1, steps.length - 1)) * pw;
  const yOf = v => pad.t + (1 - (v - minY) / Math.max(1e-9, maxY - minY)) * ph;

  // Regime background bands
  if (options.showRegimes) {{
    const bw = pw / Math.max(1, regimes.length - 1);
    for (let i = 0; i < regimes.length; i++) {{
      if (regimes[i] === 1 || regimes[i] === 2 || regimes[i] === 3) {{
        ctx.fillStyle = regimes[i] === 3 ? 'rgba(248,113,113,0.13)' : 'rgba(251,191,36,0.08)';
        ctx.fillRect(xOf(i), pad.t, bw + 1, ph);
      }}
    }}
  }}

  // Grid & axes
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.fillStyle = '#8fa3c7';
  ctx.font = '11px system-ui';
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {{
    const val = minY + (k / 4) * (maxY - minY);
    const y = yOf(val);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(val.toFixed(1), 6, y + 4);
  }}

  if (minY < 0 && maxY > 0) {{
    const y0 = yOf(0);
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(w - pad.r, y0); ctx.stroke();
  }}

  if (options.qBounds) {{
    ctx.strokeStyle = 'rgba(248,113,113,0.55)';
    ctx.setLineDash([5, 4]);
    [Q_MAX, -Q_MAX].forEach(b => {{
      const yb = yOf(b);
      ctx.beginPath(); ctx.moveTo(pad.l, yb); ctx.lineTo(w - pad.r, yb); ctx.stroke();
    }});
    ctx.setLineDash([]);
  }}

  for (const s of seriesList) {{
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2;
    ctx.beginPath();
    s.data.forEach((v, i) => {{
      const x = xOf(i), y = yOf(v);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
  }}
}}

drawChart('eqChart', [
  {{ data: naiveEq, color: '#f87171', width: 1.6 }},
  {{ data: vanillaEq, color: '#38bdf8', width: 1.8 }},
  {{ data: aegisEq, color: '#34d399', width: 2.4 }},
], {{ showRegimes: true }});

drawChart('invChart', [
  {{ data: toxSeries.map(t => t * Q_MAX), color: '#fbbf24', width: 1.5 }},
  {{ data: invSeries, color: '#38bdf8', width: 1.9 }},
], {{ minY: -Q_MAX - 2, maxY: Q_MAX + 2, qBounds: true, showRegimes: true }});
</script>
</body>
</html>
"##,
        scenario = res.config.profile.name(),
        seed = res.config.seed,
        steps = res.config.steps,
        qmax = res.config.q_max,
        wall = res.wall_time_ms,
        inv_badge = inv_badge,
        a_name = aegis.name,
        a_pnl = aegis.final_equity_ticks,
        a_sh = aegis.sharpe_annualized,
        a_dd = aegis.max_drawdown_ticks,
        a_vol = aegis.total_volume,
        a_q = aegis.max_abs_inventory,
        a_mk = aegis.avg_markout_5t_bps,
        a_p99 = aegis.p99_latency_ns,
        v_name = vanilla.name,
        v_pnl = vanilla.final_equity_ticks,
        v_sh = vanilla.sharpe_annualized,
        v_dd = vanilla.max_drawdown_ticks,
        v_vol = vanilla.total_volume,
        v_q = vanilla.max_abs_inventory,
        v_mk = vanilla.avg_markout_5t_bps,
        v_p99 = vanilla.p99_latency_ns,
        n_name = naive.name,
        n_pnl = naive.final_equity_ticks,
        n_sh = naive.sharpe_annualized,
        n_dd = naive.max_drawdown_ticks,
        n_vol = naive.total_volume,
        n_q = naive.max_abs_inventory,
        n_mk = naive.avg_markout_5t_bps,
        n_p99 = naive.p99_latency_ns,
        mc_html = mc_html,
        steps_js = steps_js.join(","),
        aegis_js = aegis_js.join(","),
        vanilla_js = vanilla_js.join(","),
        naive_js = naive_js.join(","),
        inv_js = inv_js.join(","),
        tox_js = tox_js.join(","),
        regime_js = regime_js.join(","),
    )
}
