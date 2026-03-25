"""
portfolio_risk_decomp.py
========================
Portfolio factor risk decomposition using the Fama-MacBeth factor model.

Assumes all dependencies (numpy, pandas, matplotlib, sqlalchemy, warnings,
and all factor_model_step1 functions/constants) are already loaded in the
Jupyter kernel. No imports needed.

Decomposes portfolio dollar variance into per-factor contributions using:
    sigma²_p = w'X · F · X'w  +  w'Omega·w
               (systematic)        (idiosyncratic)

Sectors are fully expanded — one row per sector in the output.

For each factor k:
    var_1st_pct[k] = (Xw)[k]² × F[k,k] / sigma²_p × 100        (diagonal)
    var_2nd_pct[k] = ((Xw)[k]×(F@Xw)[k] - (Xw)[k]²×F[k,k])
                     / sigma²_p × 100                            (cross-terms)

sum(var_1st_pct) + sum(var_2nd_pct) = 100.00% exactly.

Entry point
-----------
    result_df, decomp_s = run_risk_decomp(port_s, Pxs_df, sectors_s,
                                          volumeTrd_df=None)

Parameters
----------
    port_s        : pd.Series  — tickers in index, % allocations as values
    Pxs_df        : pd.DataFrame — standard price/macro panel
    sectors_s     : pd.Series  — ticker -> sector label mapping
    volumeTrd_df  : pd.DataFrame or None — pre-computed vol scalars (idio mom)

Returns
-------
    result_df  : pd.DataFrame — (K+1) rows × 2 cols (var_1st_pct, var_2nd_pct)
    decomp_s   : pd.Series    — total % contribution per factor (1st + 2nd)
"""

# ===============================================================================
# GLOBAL PARAMETERS — edit here
# ===============================================================================

# F matrix — estimated from lambda time series
RD_F_LOOKBACK     = 252    # trading days of lambda history
RD_F_EWMA_HL      = 42     # EWMA half-life (days)

# Omega matrix — estimated from factor_residuals_ou
RD_OMEGA_LOOKBACK = 252    # trading days of residual history
RD_OMEGA_EWMA_HL  = 42     # EWMA half-life (days)

# Metadata columns to ignore when reading lambda tables
RD_LAMBDA_META    = {'intercept', 'r2', 'ridge_lambda', 'date'}

# Scalar (non-sector, non-macro) factor -> lambda table mapping
# Note: MACRO_COLS already defined as a global in factor_model_step1
RD_SCALAR_TABLES = {
    'v1': {
        'Beta'     : 'factor_lambdas_mkt',
        'Size'     : 'factor_lambdas_size',
        'Quality'  : 'factor_lambdas_quality',
        'SI'       : 'factor_lambdas_si',
        'GK_Vol'   : 'factor_lambdas_vol',
        'Idio_Mom' : 'factor_lambdas_mom',
        'Value'    : 'factor_lambdas_joint',
        'OU'       : 'factor_lambdas_ou',
    },
    'v2': {
        'Beta'     : 'v2_factor_lambdas_mkt',
        'Size'     : 'v2_factor_lambdas_size',
        'Quality'  : 'v2_factor_lambdas_quality',
        'SI'       : 'v2_factor_lambdas_si',
        'GK_Vol'   : 'v2_factor_lambdas_vol',
        'Idio_Mom' : 'v2_factor_lambdas_mom',
        'Value'    : 'v2_factor_lambdas_value',
        'OU'       : 'v2_factor_lambdas_ou',
    },
}

# Version-specific table names for macro, sectors, residuals
RD_MACRO_TBL  = {'v1': 'factor_lambdas_macro',   'v2': 'v2_factor_lambdas_macro'}
RD_SEC_TBL    = {'v1': 'factor_lambdas_sec',      'v2': 'v2_factor_lambdas_sec'}
RD_RESID_OU   = {'v1': 'factor_residuals_ou',     'v2': 'v2_factor_residuals_ou'}
RD_RESID_MOM  = {'v1': 'factor_residuals_vol',    'v2': 'v2_factor_residuals_quality'}
RD_OU_CACHE   = {'v1': OU_REVERSION_TBL,          'v2': 'v2_ou_reversion_df'}

# ===============================================================================
# INTERNAL HELPERS
# ===============================================================================

def _rd_ewma_cov(df, hl):
    """EWMA covariance matrix (K×K). df rows=dates most-recent-last."""
    decay    = np.log(2) / hl
    T        = len(df)
    w        = np.exp(-decay * np.arange(T - 1, -1, -1))
    w       /= w.sum()
    v        = df.values
    mu       = (w[:, None] * v).sum(0)
    d        = v - mu
    return (d * w[:, None]).T @ d


def _rd_ewma_var(df, hl):
    """Terminal EWMA variance per column. Returns pd.Series indexed by column."""
    decay    = np.log(2) / hl
    T        = len(df)
    w        = np.exp(-decay * np.arange(T - 1, -1, -1))
    w       /= w.sum()
    v        = df.values
    mu       = (w[:, None] * v).sum(0)
    var      = (w[:, None] * (v - mu) ** 2).sum(0)
    return pd.Series(var, index=df.columns)


def _rd_load_lambda(table, lookback):
    """Load most recent `lookback` rows from a lambda table, indexed by date.
    Uses the global ENGINE from factor_model_step1."""
    with ENGINE.connect() as conn:
        df = pd.read_sql(
            f"SELECT * FROM {table} ORDER BY date DESC LIMIT {lookback}",
            conn
        )
    df['date'] = pd.to_datetime(df['date'])
    return df.set_index('date').sort_index()


def _rd_scalar_col(df, name):
    """
    Extract the single factor-return column from a scalar lambda table.
    Drops metadata columns; prefers 'lambda' or 'coef' if ambiguous.
    """
    num = df.drop(columns=[c for c in RD_LAMBDA_META if c in df.columns],
                  errors='ignore').select_dtypes(include=np.number)
    if num.shape[1] == 1:
        return num.iloc[:, 0].rename(name)
    for pref in ('lambda', 'coef'):
        if pref in num.columns:
            return num[pref].rename(name)
    return num.iloc[:, 0].rename(name)


def _rd_zscore(s):
    """Cross-sectional z-score. Prefixed to avoid collision with kernel zscore."""
    mu, sd = s.mean(), s.std()
    return s * 0.0 if (sd == 0 or np.isnan(sd)) else (s - mu) / sd


# ===============================================================================
# STEP 1 — Build F: factor return covariance matrix (K×K)
# ===============================================================================

def _rd_build_F(model_version='v1'):
    """
    Load all lambda series, build EWMA covariance matrix F.

    Canonical column ordering:
        Beta, Size | macro×7 | sectors×K_sec (alphabetical) |
        Quality, SI, GK_Vol, Idio_Mom, Value, OU

    Returns: F (np.ndarray K×K), factor_names (list[str]), sec_cols (list[str])
    """
    tbls   = RD_SCALAR_TABLES[model_version]
    frames = []

    # Scalar factors
    for fname, tbl in tbls.items():
        df = _rd_load_lambda(tbl, RD_F_LOOKBACK)
        frames.append(_rd_scalar_col(df, fname))

    # Macro
    mdf  = _rd_load_lambda(RD_MACRO_TBL[model_version], RD_F_LOOKBACK)
    mnum = mdf.drop(columns=[c for c in RD_LAMBDA_META if c in mdf.columns],
                    errors='ignore').select_dtypes(include=np.number)
    for mc in MACRO_COLS:
        if mc in mnum.columns:
            frames.append(mnum[mc].rename(mc))
        else:
            warnings.warn(f"Macro lambda column '{mc}' not found — skipping.")

    # Sectors — wide format, drop metadata, take all remaining float cols
    sdf      = _rd_load_lambda(RD_SEC_TBL[model_version], RD_F_LOOKBACK)
    sec_cols = sorted([
        c for c in sdf.columns
        if c not in RD_LAMBDA_META
        and pd.api.types.is_float_dtype(sdf[c])
    ])
    if not sec_cols:
        raise ValueError(f"No sector lambda columns found in {RD_SEC_TBL[model_version]}.")
    for sc in sec_cols:
        frames.append(sdf[sc].rename(sc))

    # Align on date index (inner join)
    combined = pd.concat(frames, axis=1).dropna()
    if len(combined) < 30:
        raise ValueError(
            f"Only {len(combined)} overlapping lambda dates — need ≥30."
        )

    # Enforce canonical ordering
    head    = ['Beta', 'Size']
    tail    = ['Quality', 'SI', 'GK_Vol', 'Idio_Mom', 'Value', 'OU']
    ordered = (
        [c for c in head         if c in combined.columns]
        + [c for c in MACRO_COLS if c in combined.columns]
        + [c for c in sec_cols   if c in combined.columns]
        + [c for c in tail       if c in combined.columns]
    )
    combined     = combined[ordered]
    F            = _rd_ewma_cov(combined, RD_F_EWMA_HL)
    factor_names = ordered

    print(f"  F matrix [{model_version}]: {F.shape[0]}×{F.shape[1]}  "
          f"({len(sec_cols)} sectors · {len(combined)} dates · hl={RD_F_EWMA_HL}d)")
    return F, factor_names, sec_cols


# ===============================================================================
# STEP 2 — Build X: raw (non-orthogonalized) factor exposures (N×K)
# ===============================================================================

def _rd_sector_dummies(universe, sectors_s, sec_cols):
    """
    Binary {0, 1} sector dummies for the X matrix.
    Each stock: 1 in its own sector column, 0 everywhere else.

    The sum-to-zero constraint lives in the regression that produced the
    lambdas — it does not apply to risk attribution exposures. A stock
    either belongs to a sector or it doesn't.
    """
    sect = sectors_s.reindex(universe).fillna('Unknown')
    data = pd.DataFrame(0.0, index=universe, columns=sec_cols)
    for ticker in universe:
        s = sect[ticker]
        if s in sec_cols:
            data.loc[ticker, s] = 1.0
    return data


def _rd_build_X(universe, factor_names, sec_cols, Pxs_df,
                sectors_s, volumeTrd_df, model_version='v1'):
    """
    Compute raw (non-orthogonalized, cross-sectionally z-scored) factor
    exposures for every stock on the latest available date.
    Returns DataFrame (N×K).

    All characteristic functions use the global ENGINE and their actual
    signatures from factor_model_step1.
    """
    today      = Pxs_df.index[-1]
    calc_dates = pd.DatetimeIndex([today])
    print(f"  Building X on date: {today.date()}")

    # ── Beta ─────────────────────────────────────────────────────────────────
    # calc_rolling_betas(Pxs_df, universe, calc_dates) -> DataFrame(dates x tickers)
    beta_df = calc_rolling_betas(Pxs_df, universe, calc_dates)
    beta_s  = _rd_zscore(
        beta_df.iloc[-1].reindex(universe)
    ).rename('Beta')

    # ── Size ─────────────────────────────────────────────────────────────────
    # load_dynamic_size(universe, Pxs_df, all_calc_dates) -> DataFrame(dates x tickers)
    size_df = load_dynamic_size(universe, Pxs_df, calc_dates)
    size_s  = _rd_zscore(
        np.log(size_df.iloc[-1].reindex(universe).clip(lower=1e-6))
    ).rename('Size')

    # ── Macro betas ───────────────────────────────────────────────────────────
    # calc_macro_betas(Pxs_df, universe, calc_dates) -> dict{col: DataFrame}
    macro_betas  = calc_macro_betas(Pxs_df, universe, calc_dates)
    macro_series = {}
    for mc in MACRO_COLS:
        if mc in macro_betas and not macro_betas[mc].empty:
            raw = macro_betas[mc].iloc[-1].reindex(universe)
            macro_series[mc] = _rd_zscore(raw).rename(mc)
        else:
            warnings.warn(f"Macro beta missing for '{mc}' — filling with 0.")
            macro_series[mc] = pd.Series(0.0, index=universe, name=mc)

    # ── Sector dummies (sum-to-zero, K_sec columns) ───────────────────────────
    dummies = _rd_sector_dummies(universe, sectors_s, sec_cols)
    unknown = [t for t in universe if sectors_s.get(t, 'Unknown') not in sec_cols]
    if unknown:
        warnings.warn(
            f"  {len(unknown)} stocks have unrecognised sector labels "
            f"(carry -1/(K-1) in all sector columns): {unknown[:10]}"
        )

    # ── Quality ───────────────────────────────────────────────────────────────
    # load_quality_scores(universe, calc_dates, Pxs_df, sectors_s) -> DataFrame
    quality_df = load_quality_scores(universe, calc_dates, Pxs_df, sectors_s)
    quality_s  = _rd_zscore(
        quality_df.reindex(calc_dates).iloc[-1].reindex(universe)
    ).rename('Quality')

    # ── SI Composite ──────────────────────────────────────────────────────────
    # load_si_composite(universe, all_calc_dates) -> DataFrame (uses global ENGINE)
    # Load a small window so forward-fill works for the latest date
    recent_dates = Pxs_df.index[-60:]
    si_full      = load_si_composite(universe, recent_dates)
    si_s         = _rd_zscore(
        si_full.reindex(recent_dates).ffill().iloc[-1].reindex(universe)
    ).rename('SI')

    # ── GK Volatility ─────────────────────────────────────────────────────────
    # calc_vol_factor(Pxs_df, universe, calc_dates, open_df, high_df, low_df)
    # Load OHLC for GK estimator; gracefully falls back to close-to-close
    open_df, high_df, low_df = load_ohlc_tables(universe)
    vol_df = calc_vol_factor(Pxs_df, universe, calc_dates,
                             open_df=open_df, high_df=high_df, low_df=low_df)
    vol_s  = _rd_zscore(
        vol_df.iloc[-1].reindex(universe)
    ).rename('GK_Vol')

    # ── Idiosyncratic Momentum ────────────────────────────────────────────────
    # v1: momentum computed on factor_residuals_vol (after GK vol step)
    # v2: momentum computed on v2_factor_residuals_quality (after quality step)
    try:
        mom_resid_tbl = RD_RESID_MOM[model_version]
        with ENGINE.connect() as conn:
            res_mom = pd.read_sql(
                f"SELECT * FROM {mom_resid_tbl} ORDER BY date",
                conn
            )
        res_mom['date'] = pd.to_datetime(res_mom['date'])
        if 'ticker' in res_mom.columns and 'resid' in res_mom.columns:
            res_mom = res_mom.pivot_table(
                index='date', columns='ticker', values='resid', aggfunc='last'
            ).reindex(columns=universe)
        else:
            res_mom = res_mom.set_index('date').reindex(columns=universe)

        if volumeTrd_df is not None:
            mom_df = calc_idio_momentum_volscaled(
                res_mom, volumeTrd_df, calc_dates
            )
        else:
            mom_df = calc_idio_momentum(res_mom, calc_dates)

        mom_s = _rd_zscore(
            mom_df.iloc[-1].reindex(universe)
        ).rename('Idio_Mom')
    except Exception as e:
        warnings.warn(f"Idio momentum load failed ({e}) — filling with 0.")
        mom_s = pd.Series(0.0, index=universe, name='Idio_Mom')

    # ── Value ─────────────────────────────────────────────────────────────────
    # load_value_scores(universe, calc_dates, sectors_s) -> DataFrame
    value_df = load_value_scores(universe, calc_dates, sectors_s)
    value_s  = _rd_zscore(
        value_df.reindex(calc_dates).iloc[-1].reindex(universe)
    ).rename('Value')

    # ── O-U Mean Reversion ────────────────────────────────────────────────────
    # Load cached ou_reversion_df directly — avoids re-running the expensive
    # AR(1) fit. The cache is always up to date after the daily incremental run.
    try:
        ou_cache_tbl = RD_OU_CACHE[model_version]
        with ENGINE.connect() as conn:
            ou_raw = pd.read_sql(
                f"SELECT * FROM {ou_cache_tbl} ORDER BY date DESC LIMIT "
                f"{len(universe) * 5}",
                conn
            )
        ou_raw['date'] = pd.to_datetime(ou_raw['date'])
        ou_pivot = ou_raw.pivot_table(
            index='date', columns='ticker', values='ou_score', aggfunc='last'
        ).reindex(columns=universe)
        ou_s = _rd_zscore(
            ou_pivot.iloc[-1].reindex(universe)
        ).rename('OU')
    except Exception as e:
        warnings.warn(f"O-U reversion load failed ({e}) — filling with 0.")
        ou_s = pd.Series(0.0, index=universe, name='OU')

    # ── Assemble columns in factor_names order ────────────────────────────────
    scalar_map = {
        'Beta': beta_s, 'Size': size_s,
        'Quality': quality_s, 'SI': si_s,
        'GK_Vol': vol_s, 'Idio_Mom': mom_s,
        'Value': value_s, 'OU': ou_s,
    }
    cols = []
    for fname in factor_names:
        if fname in scalar_map:
            cols.append(scalar_map[fname])
        elif fname in MACRO_COLS:
            cols.append(macro_series[fname])
        elif fname in sec_cols:
            cols.append(dummies[fname].rename(fname))
        else:
            warnings.warn(f"Unknown factor '{fname}' — filling with 0.")
            cols.append(pd.Series(0.0, index=universe, name=fname))

    return pd.concat(cols, axis=1).reindex(universe)


# ===============================================================================
# STEP 3 — Build Omega: diagonal idiosyncratic variance (N,)
# ===============================================================================

def _rd_build_omega(universe, model_version='v1'):
    """EWMA variance of factor_residuals_ou per stock over RD_OMEGA_LOOKBACK days.
    Uses global ENGINE."""
    omega_tbl = RD_RESID_OU[model_version]
    with ENGINE.connect() as conn:
        res_ou = pd.read_sql(
            f"SELECT * FROM {omega_tbl} ORDER BY date DESC "
            f"LIMIT {RD_OMEGA_LOOKBACK * len(universe)}",
            conn
        )
    res_ou['date'] = pd.to_datetime(res_ou['date'])

    # Table is long format (date, ticker, resid) — pivot to wide
    if 'ticker' in res_ou.columns and 'resid' in res_ou.columns:
        res_ou = res_ou.pivot_table(
            index='date', columns='ticker', values='resid', aggfunc='last'
        ).sort_index()
    else:
        res_ou = res_ou.set_index('date').sort_index()

    # Keep only the most recent RD_OMEGA_LOOKBACK dates
    res_ou = res_ou.iloc[-RD_OMEGA_LOOKBACK:]

    avail   = [t for t in universe if t in res_ou.columns]
    missing = [t for t in universe if t not in res_ou.columns]
    if missing:
        warnings.warn(
            f"  Omega: {len(missing)} stocks absent from factor_residuals_ou "
            f"(using median variance): {missing[:10]}"
        )

    omega      = _rd_ewma_var(res_ou[avail].dropna(how='all'), RD_OMEGA_EWMA_HL)
    omega_full = pd.Series(np.nan, index=universe)
    omega_full.update(omega)
    med = omega_full.median()
    if omega_full.isna().any():
        omega_full = omega_full.fillna(med)

    print(f"  Omega: {len(avail)} stocks · hl={RD_OMEGA_EWMA_HL}d · "
          f"median daily sigma={np.sqrt(med)*100:.3f}%")
    return omega_full


# ===============================================================================
# STEP 4 — Portfolio weight vector w
# ===============================================================================

def _rd_build_w(port_s, universe):
    """% allocation series -> weight vector aligned to universe (sums to 1)."""
    p = port_s.copy()
    p.index = [clean_ticker(t) for t in p.index]   # clean_ticker from factor_model_step1

    out = [t for t in p.index if t not in universe]
    if out:
        warnings.warn(
            f"  {len(out)} portfolio ticker(s) NOT in model universe — "
            f"EXCLUDED ({p[out].sum():.1f}% of portfolio): {out}"
        )
        p = p.drop(out)

    w = pd.Series(0.0, index=universe)
    w.update(p / p.sum())
    return w


# ===============================================================================
# STEP 5 — Variance decomposition
# ===============================================================================

def _rd_decompose(w, X, F, omega, factor_names, sec_cols):
    """
    Core decomposition.

    var_1st[k] = (Xw)[k]^2 * F[k,k]                           (own-variance)
    var_2nd[k] = (Xw)[k] * (F@Xw)[k] - (Xw)[k]^2 * F[k,k]    (cross-terms)
    Idiosyncratic: var_1st = w'Omega*w, var_2nd = 0.

    Both columns sum jointly to 100% exactly.
    """
    Xw        = X.T @ w
    FXw       = F @ Xw
    var_sys   = float(Xw @ FXw)
    var_idio  = float(w @ (omega * w))
    var_total = var_sys + var_idio

    diag_F  = np.diag(F)
    var_1st = Xw ** 2 * diag_F
    var_2nd = Xw * FXw - var_1st

    v1_pct   = var_1st  / var_total * 100
    v2_pct   = var_2nd  / var_total * 100
    idio_pct = var_idio / var_total * 100

    rows = factor_names + ['Idiosyncratic']
    v1   = np.append(v1_pct,  idio_pct)
    v2   = np.append(v2_pct,  0.0)

    result  = pd.DataFrame(
        {'var_1st_pct': np.round(v1, 2),
         'var_2nd_pct': np.round(v2, 2)},
        index=rows
    )
    ann_vol = np.sqrt(var_total * 252) * 100
    return result, ann_vol


# ===============================================================================
# STEP 6 — Print summary
# ===============================================================================

def _rd_print(result_df, ann_vol, port_s, sec_cols, model_version='v1'):
    total_check = result_df['var_1st_pct'].sum() + result_df['var_2nd_pct'].sum()
    mv_tag = f" [{model_version}]" if model_version != 'v1' else ''

    print("\n" + "=" * 72)
    print(f"  PORTFOLIO RISK DECOMPOSITION{mv_tag}")
    print("=" * 72)
    print(f"  Portfolio: {len(port_s)} stocks   |   Ann. vol: {ann_vol:.2f}%")
    print(f"  Sum check: {total_check:.4f}%  (should be 100.00%)")

    def _block(label, factors):
        sub = result_df.reindex([f for f in factors if f in result_df.index])
        if sub.empty:
            return
        print(f"\n  -- {label} --")
        for factor, row in sub.iterrows():
            v1, v2 = row['var_1st_pct'], row['var_2nd_pct']
            vt     = v1 + v2
            flag   = "  <-- large cross" if abs(v2) > 2.0 else ""
            print(f"  {factor:<28}  {v1:>8.2f}%  {v2:>8.2f}%  {vt:>8.2f}%{flag}")
        g1 = sub['var_1st_pct'].sum()
        g2 = sub['var_2nd_pct'].sum()
        print(f"  {'  subtotal':<28}  {g1:>8.2f}%  {g2:>8.2f}%  {g1+g2:>8.2f}%")

    print(f"\n  {'Factor':<28}  {'1st order':>8}   {'2nd order':>8}   {'Total':>8}")
    print("  " + "-" * 64)

    _block("Structural",    ['Beta', 'Size'])
    _block("Macro",         MACRO_COLS)
    _block("Sectors",       sec_cols)
    _block("Alpha",         ['Quality', 'SI', 'GK_Vol', 'Idio_Mom', 'Value', 'OU'])
    _block("Idiosyncratic", ['Idiosyncratic'])

    sys_t  = result_df.loc[
        result_df.index != 'Idiosyncratic', ['var_1st_pct', 'var_2nd_pct']
    ].sum().sum()
    idio_t = result_df.loc['Idiosyncratic', 'var_1st_pct']
    print("\n  " + "-" * 64)
    print(f"  {'SYSTEMATIC TOTAL':<28}  {'':>8}   {'':>8}   {sys_t:>8.2f}%")
    print(f"  {'IDIOSYNCRATIC':<28}  {'':>8}   {'':>8}   {idio_t:>8.2f}%")
    print("=" * 72 + "\n")


# ===============================================================================
# STEP 7 — Bar chart
# ===============================================================================

def _rd_plot(result_df, ann_vol, sec_cols, model_version='v1'):
    """
    Horizontal stacked bar chart grouped by Structural / Macro / Sectors /
    Alpha / Idiosyncratic. Within each group sorted by total contribution.
    1st order: teal (pos) / coral (neg). 2nd order: lighter shade stacked on.
    """
    TEAL    = '#1D9E75';  CORAL   = '#D85A30'
    TEAL_L  = '#9FE1CB';  CORAL_L = '#F5C4B3'
    SEP_CLR = '#B4B2A9'

    df          = result_df.copy()
    df['total'] = df['var_1st_pct'] + df['var_2nd_pct']

    # Groups listed bottom-to-top
    groups = [
        ('Idiosyncratic', ['Idiosyncratic']),
        ('Alpha',      [f for f in ['Quality','SI','GK_Vol','Idio_Mom','Value','OU']
                        if f in df.index]),
        ('Sectors',    [f for f in sec_cols      if f in df.index]),
        ('Macro',      [f for f in MACRO_COLS    if f in df.index]),
        ('Structural', [f for f in ['Beta','Size'] if f in df.index]),
    ]

    ordered, sep_y, lbl_y = [], [], []
    cursor = 0
    for gname, gfactors in groups:
        sub    = df.loc[gfactors].sort_values('total', ascending=True)
        start  = cursor
        ordered.extend(sub.index.tolist())
        cursor += len(sub)
        lbl_y.append(((start + cursor - 1) / 2, gname))
        if cursor < len(df):
            sep_y.append(cursor - 0.5)

    n     = len(ordered)
    fig_h = max(8, n * 0.42 + 2.0)
    fig, ax = plt.subplots(figsize=(11, fig_h))
    fig.patch.set_facecolor('#FAFAF9')
    ax.set_facecolor('#FAFAF9')

    for i, factor in enumerate(ordered):
        v1 = df.loc[factor, 'var_1st_pct']
        v2 = df.loc[factor, 'var_2nd_pct']
        c1 = TEAL if v1 >= 0 else CORAL
        ax.barh(i, v1, height=0.60, color=c1, zorder=3)
        if abs(v2) > 0.005:
            c2 = TEAL_L if v2 >= 0 else CORAL_L
            ax.barh(i, v2, left=v1, height=0.60, color=c2, zorder=3,
                    linewidth=0.5, edgecolor=c1)
        total   = v1 + v2
        x_label = max(total, v1, 0) + 0.2
        ax.text(x_label, i, f"{total:.1f}%",
                va='center', ha='left', fontsize=8.5, color='#444441')

    for y_sep in sep_y:
        ax.axhline(y_sep, color=SEP_CLR, linewidth=0.8, linestyle='--', zorder=2)

    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(ordered, fontsize=9)
    ax.axvline(0, color='#888780', linewidth=0.8, zorder=2)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_xlabel("% of total portfolio variance", fontsize=10, color='#5F5E5A')
    ax.set_title(
        f"Factor Risk Decomposition [{model_version}]  |  Ann. vol: {ann_vol:.2f}%",
        fontsize=12, fontweight='500', color='#2C2C2A', pad=12
    )

    xmax = ax.get_xlim()[1]
    for y_mid, gname in lbl_y:
        ax.text(xmax * 1.01, y_mid, gname,
                va='center', ha='left', fontsize=8.5,
                color='#888780', style='italic')

    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor=TEAL,   label='1st order (positive)'),
            Patch(facecolor=CORAL,  label='1st order (negative)'),
            Patch(facecolor=TEAL_L, label='2nd order / cross-factor'),
        ],
        fontsize=9, loc='lower right', framealpha=0.85, edgecolor='#D3D1C7'
    )
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#D3D1C7')
    ax.spines['bottom'].set_color('#D3D1C7')
    ax.tick_params(colors='#5F5E5A')
    ax.grid(axis='x', color='#D3D1C7', linewidth=0.5, zorder=1)

    plt.tight_layout()
    plt.show()
    return fig


# ===============================================================================
# ENTRY POINT
# ===============================================================================

def run_risk_decomp(port_s, Pxs_df, sectors_s, volumeTrd_df=None,
                    model_version='v1'):
    """
    Run portfolio risk decomposition.

    Parameters
    ----------
    port_s        : pd.Series  — tickers in index, % allocations as values
    Pxs_df        : pd.DataFrame — price/macro panel
    sectors_s     : pd.Series  — ticker -> sector label
    volumeTrd_df  : optional vol scalars for idio momentum
    model_version : 'v1' (default, unversioned tables) or 'v2' (v2_* tables)

    Returns
    -------
    result_df : pd.DataFrame — (K+1) rows × 2 cols (var_1st_pct, var_2nd_pct)
    decomp_s  : pd.Series   — total % var per factor (1st + 2nd)
    """
    # Deduplicate inputs (mirrors factor model convention)
    Pxs_df    = Pxs_df.loc[:, ~Pxs_df.columns.duplicated(keep='first')]
    sectors_s = sectors_s[~sectors_s.index.duplicated(keep='first')]

    print(f"\nPortfolio Risk Decomposition [{model_version}] — starting...\n")

    print("[1/5] Building F (factor covariance matrix)...")
    F, factor_names, sec_cols = _rd_build_F(model_version=model_version)

    print("[2/5] Loading universe...")
    # extended_st_dt = start of Pxs_df (already extended by factor model convention)
    extended_st_dt = Pxs_df.index[0]
    universe       = get_universe(Pxs_df, sectors_s, extended_st_dt)

    print("[3/5] Building X (raw factor exposures)...")
    X_df = _rd_build_X(universe, factor_names, sec_cols,
                       Pxs_df, sectors_s, volumeTrd_df,
                       model_version=model_version)
    missing = X_df.isna().any(axis=1)
    if missing.any():
        warnings.warn(
            f"  {missing.sum()} stocks have ≥1 missing characteristic "
            f"(filled with 0): {missing[missing].index.tolist()[:10]}"
        )
    X_df = X_df.fillna(0.0)

    print("[4/5] Building Omega (idiosyncratic variance)...")
    omega_s = _rd_build_omega(universe, model_version=model_version)

    print("[5/5] Building portfolio weight vector w...")
    w_s = _rd_build_w(port_s, universe)
    print(f"  Held positions in universe: {(w_s > 0).sum()}")

    result_df, ann_vol = _rd_decompose(
        w_s.values,
        X_df.values,
        F,
        omega_s.reindex(universe).values,
        factor_names,
        sec_cols,
    )

    _rd_print(result_df, ann_vol, port_s, sec_cols, model_version=model_version)
    _rd_plot(result_df, ann_vol, sec_cols, model_version=model_version)

    decomp_s = (
        result_df['var_1st_pct'] + result_df['var_2nd_pct']
    ).rename('var_total_pct')

    return result_df, decomp_s
