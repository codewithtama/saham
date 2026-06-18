import matplotlib.pyplot as plt
import mplfinance as mpf
import mplfinance._utils as mpf_utils
import numpy as np
import pandas as pd


# Monkey-patch untuk memperbaiki bug internal KeyError di mplfinance pada Pandas 2.0+ (Issue #686)
def patched_calculate_atr(atr_length, highs, lows, closes):
    if atr_length < 1:
        raise ValueError("Specified atr_length may not be less than 1")
    elif atr_length >= len(closes):
        raise ValueError(
            "Specified atr_length is larger than the length of the dataset: "
            + str(len(closes))
        )

    # Konversi Series ke Numpy Array agar aman dari KeyError index non-integer di Pandas baru
    if hasattr(highs, "values"):
        highs = highs.values
    if hasattr(lows, "values"):
        lows = lows.values
    if hasattr(closes, "values"):
        closes = closes.values

    atr = 0
    for i in range(len(highs) - atr_length, len(highs)):
        high = highs[i]
        low = lows[i]
        close_prev = closes[i - 1]
        tr = max(abs(high - low), abs(high - close_prev), abs(low - close_prev))
        atr += tr
    return atr / atr_length


mpf_utils._calculate_atr = patched_calculate_atr

from indicators import (
    hitung_atr,
    hitung_bollinger,
    hitung_ma,
    hitung_macd,
    hitung_obv,
    hitung_rsi,
    hitung_stochastic,
)


def buat_candlestick(
    df: pd.DataFrame,
    ticker: str,
    show_ma20: bool,
    show_ma50: bool,
    show_bb: bool,
    tipe_grafik: str = "candle",
    show_regression: bool = False,
    sr_levels: list[dict] | None = None,
) -> plt.Figure:
    # Warna utama grafik: hijau untuk naik, merah untuk turun
    mc = mpf.make_marketcolors(
        up="#00e676",
        down="#ff1744",
        edge={"up": "#00e676", "down": "#ff1744"},
        wick={"up": "#00e676", "down": "#ff1744"},
        volume={"up": "#00e676", "down": "#ff1744"},
    )
    style = mpf.make_mpf_style(
        marketcolors=mc,
        base_mpf_style="nightclouds",
        gridcolor="#121212",
        gridstyle="-",
        figcolor="#000000",
        facecolor="#000000",
        edgecolor="#222222",
        rc={
            "font.size": 8,
            "axes.labelcolor": "#ffa500",  # Amber
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
        },
    )

    # 1. Penanganan Heikin-Ashi (Kalkulasi Lilin Tren Halus)
    if tipe_grafik == "heikin_ashi":
        df_plot = df.copy()
        ha_close = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0

        ha_open = np.zeros(len(df))
        ha_open[0] = (df["Open"].iloc[0] + df["Close"].iloc[0]) / 2.0
        for i in range(1, len(df)):
            ha_open[i] = (ha_open[i - 1] + ha_close.iloc[i - 1]) / 2.0

        df_plot["Close"] = ha_close
        df_plot["Open"] = ha_open
        df_plot["High"] = np.maximum(np.maximum(df["High"], ha_open), ha_close)
        df_plot["Low"] = np.minimum(np.minimum(df["Low"], ha_open), ha_close)
        tipe_plot = "candle"
    else:
        df_plot = df
        tipe_plot = tipe_grafik

    addplots = []
    # 2. Garis rata-rata harga 20 hari
    if show_ma20 and tipe_grafik not in ["renko", "pnf"]:
        ma20 = hitung_ma(df["Close"], 20)
        if not ma20.isnull().all():
            addplots.append(
                mpf.make_addplot(ma20, color="#ffa500", width=1.4)
            )  # Core line
            addplots.append(
                mpf.make_addplot(ma20, color="#ffa500", width=3.5, alpha=0.25)
            )  # Inner glow
            addplots.append(
                mpf.make_addplot(ma20, color="#ffa500", width=7.0, alpha=0.10)
            )  # Outer glow

    # 3. Garis rata-rata harga 50 hari
    if show_ma50 and tipe_grafik not in ["renko", "pnf"]:
        ma50 = hitung_ma(df["Close"], 50)
        if not ma50.isnull().all():
            addplots.append(
                mpf.make_addplot(ma50, color="#00ffff", width=1.4)
            )  # Core line
            addplots.append(
                mpf.make_addplot(ma50, color="#00ffff", width=3.5, alpha=0.25)
            )  # Inner glow
            addplots.append(
                mpf.make_addplot(ma50, color="#00ffff", width=7.0, alpha=0.10)
            )  # Outer glow

    # 4. Batas atas/bawah harga
    if show_bb and tipe_grafik not in ["renko", "pnf"]:
        upper, mid, lower = hitung_bollinger(df["Close"])
        if (
            not upper.isnull().all()
            and not mid.isnull().all()
            and not lower.isnull().all()
        ):
            # Upper Band (Magenta)
            addplots.append(
                mpf.make_addplot(upper, color="#ff00ff", width=1.0, linestyle="--")
            )
            addplots.append(
                mpf.make_addplot(
                    upper, color="#ff00ff", width=3.0, alpha=0.15, linestyle="--"
                )
            )
            # Mid Band (Soft Magenta)
            addplots.append(
                mpf.make_addplot(mid, color="#ff00ff", width=0.8, linestyle=":")
            )
            # Lower Band (Magenta)
            addplots.append(
                mpf.make_addplot(lower, color="#ff00ff", width=1.0, linestyle="--")
            )
            addplots.append(
                mpf.make_addplot(
                    lower, color="#ff00ff", width=3.0, alpha=0.15, linestyle="--"
                )
            )

    # 5. Garis bantu arah harga
    if show_regression and tipe_grafik not in ["renko", "pnf"]:
        x = np.arange(len(df_plot))
        y = df_plot["Close"].values
        if len(y) > 1:
            slope, intercept = np.polyfit(x, y, 1)
            reg_line = slope * x + intercept
            residuals = y - reg_line
            std_dev = np.std(residuals)
            upper_reg = reg_line + 2 * std_dev
            lower_reg = reg_line - 2 * std_dev

            reg_series = pd.Series(reg_line, index=df_plot.index)
            upper_series = pd.Series(upper_reg, index=df_plot.index)
            lower_series = pd.Series(lower_reg, index=df_plot.index)

            # Tengah (Cyan)
            addplots.append(mpf.make_addplot(reg_series, color="#00ffff", width=1.4))
            addplots.append(
                mpf.make_addplot(reg_series, color="#00ffff", width=3.5, alpha=0.20)
            )
            # Atas (+2 SD - Magenta)
            addplots.append(
                mpf.make_addplot(
                    upper_series, color="#ff00ff", width=1.0, linestyle="--"
                )
            )
            addplots.append(
                mpf.make_addplot(
                    upper_series, color="#ff00ff", width=3.0, alpha=0.15, linestyle="--"
                )
            )
            # Bawah (-2 SD - Hijau)
            addplots.append(
                mpf.make_addplot(
                    lower_series, color="#00e676", width=1.0, linestyle="--"
                )
            )
            addplots.append(
                mpf.make_addplot(
                    lower_series, color="#00e676", width=3.0, alpha=0.15, linestyle="--"
                )
            )

    kwargs = dict(
        type=tipe_plot,
        style=style,
        figsize=(13, 6),
        returnfig=True,
        tight_layout=True,
        ylabel="Harga (Rp)",
    )

    # Proteksi: Grafik non-kronologis (Renko, P&F) tidak mendukung volume & overlay secara matematis
    if tipe_grafik not in ["renko", "pnf"]:
        kwargs["volume"] = True
        kwargs["ylabel_lower"] = "Volume"
        if addplots:
            kwargs["addplot"] = addplots
    else:
        kwargs["volume"] = False

    fig, axes = mpf.plot(df_plot, **kwargs)
    fig.patch.set_facecolor("#000000")

    # Legenda manual jika garis bantu ditampilkan
    legend_items = []
    if tipe_grafik not in ["renko", "pnf"]:
        if show_ma20 and "ma20" in locals() and not ma20.isnull().all():
            legend_items.append(
                plt.Line2D(
                    [0], [0], color="#ffa500", linewidth=1.5, label="MA20 (Glow)"
                )
            )
        if show_ma50 and "ma50" in locals() and not ma50.isnull().all():
            legend_items.append(
                plt.Line2D(
                    [0], [0], color="#00ffff", linewidth=1.5, label="MA50 (Glow)"
                )
            )
        if show_bb and "upper" in locals() and not upper.isnull().all():
            legend_items.append(
                plt.Line2D(
                    [0],
                    [0],
                    color="#ff00ff",
                    linewidth=1.0,
                    linestyle="--",
                    label="Bollinger Bands",
                )
            )
        if show_regression and "reg_series" in locals():
            legend_items.append(
                plt.Line2D(
                    [0], [0], color="#00ffff", linewidth=1.5, label="Regresi (Tengah)"
                )
            )
            legend_items.append(
                plt.Line2D(
                    [0],
                    [0],
                    color="#ff00ff",
                    linewidth=1.0,
                    linestyle="--",
                    label="Regresi +2 SD (Atas)",
                )
            )
            legend_items.append(
                plt.Line2D(
                    [0],
                    [0],
                    color="#00e676",
                    linewidth=1.0,
                    linestyle="--",
                    label="Regresi -2 SD (Bawah)",
                )
            )

        if legend_items:
            axes[0].legend(
                handles=legend_items,
                loc="upper left",
                fontsize=8,
                labelcolor="#ffffff",
                framealpha=0.5,
                facecolor="#080808",
                edgecolor="#333333",
            )

    label_tipe = {
        "candle": "Candlestick",
        "line": "Garis",
        "ohlc": "OHLC",
        "heikin_ashi": "Heikin-Ashi",
        "renko": "Renko",
        "pnf": "Point & Figure",
    }.get(tipe_grafik, "Utama")
    axes[0].set_title(
        f"{ticker} -- Grafik Harga ({label_tipe})",
        color="#ffa500",
        fontsize=11,
        loc="left",
        pad=8,
        fontweight="bold",
    )

    # Gambar garis Support & Resistance jika ada
    if sr_levels and tipe_grafik not in ["renko", "pnf"]:
        for level in sr_levels:
            harga = level["harga"]
            label = level["label"]
            jenis = level["jenis"]
            color = "#ff3333" if jenis == "R" else "#00e676"
            axes[0].axhline(
                harga, color=color, linewidth=0.9,
                linestyle="--", alpha=0.75
            )
            # Label kecil di sisi kanan
            axes[0].text(
                df.index[-1], harga,
                f" {label} {harga:,.0f}",
                color=color, fontsize=7.5,
                va="bottom", ha="right",
                fontweight="bold",
            )

    return fig


def buat_rsi_chart(df: pd.DataFrame) -> plt.Figure:
    rsi = hitung_rsi(df["Close"])
    fig, ax = plt.subplots(figsize=(13, 2.8), facecolor="#000000")
    ax.set_facecolor("#000000")

    # Garis RSI dengan efek pendar neon amber
    ax.plot(df.index, rsi, color="#ffa500", linewidth=1.5, label="RSI(14)")
    ax.plot(df.index, rsi, color="#ffa500", linewidth=3.5, alpha=0.25)
    ax.plot(df.index, rsi, color="#ffa500", linewidth=7.0, alpha=0.10)

    # Batas Jenuh Beli & Jual
    ax.axhline(
        70, color="#ff1744", linewidth=1.0, linestyle="--", alpha=0.8
    )  # Neon Rose
    ax.axhline(
        30, color="#00e676", linewidth=1.0, linestyle="--", alpha=0.8
    )  # Neon Green
    ax.axhline(50, color="#333333", linewidth=0.8, linestyle=":", alpha=0.6)

    # Area isi pendar transparan untuk area ekstrim
    ax.fill_between(df.index, rsi, 70, where=(rsi >= 70), alpha=0.15, color="#ff1744")
    ax.fill_between(df.index, rsi, 30, where=(rsi <= 30), alpha=0.15, color="#00e676")

    ax.set_ylim(0, 100)
    ax.text(
        df.index[-1],
        72,
        "Mulai terlalu ramai dibeli (70)",
        color="#ff1744",
        fontsize=7.5,
        ha="right",
        va="bottom",
        fontweight="bold",
    )
    ax.text(
        df.index[-1],
        28,
        "Mulai banyak dijual (30)",
        color="#00e676",
        fontsize=7.5,
        ha="right",
        va="top",
        fontweight="bold",
    )
    ax.set_ylabel("RSI", color="#ffa500", fontsize=9)
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.set_title(
        "RSI -- Cek apakah harga mulai terlalu mahal atau murah",
        color="#ffa500",
        fontsize=10,
        loc="left",
        fontweight="bold",
    )

    for spine in ax.spines.values():
        spine.set_color("#222222")
    ax.grid(color="#121212", linestyle="-", linewidth=0.8)

    plt.tight_layout()
    return fig


def buat_macd_chart(df: pd.DataFrame) -> plt.Figure:
    macd_line, signal_line, histogram = hitung_macd(df["Close"])
    # Cyber neon bar colors
    colors = ["#00e676" if v >= 0 else "#ff1744" for v in histogram]

    fig, ax = plt.subplots(figsize=(13, 2.8), facecolor="#000000")
    ax.set_facecolor("#000000")

    # MACD Histogram dengan pendar
    ax.bar(df.index, histogram, color=colors, alpha=0.45, width=0.8, label="Histogram")

    # Garis MACD (Cyan) & Sinyal (Amber) dengan pendar
    ax.plot(df.index, macd_line, color="#00ffff", linewidth=1.4, label="MACD(12,26)")
    ax.plot(df.index, macd_line, color="#00ffff", linewidth=3.5, alpha=0.25)

    ax.plot(df.index, signal_line, color="#ffa500", linewidth=1.4, label="Signal(9)")
    ax.plot(df.index, signal_line, color="#ffa500", linewidth=3.5, alpha=0.25)

    ax.axhline(0, color="#333333", linewidth=0.8)

    ax.set_ylabel("MACD", color="#ffa500", fontsize=9)
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.set_title(
        "MACD -- Cek perubahan tenaga naik/turun",
        color="#ffa500",
        fontsize=10,
        loc="left",
        fontweight="bold",
    )

    for spine in ax.spines.values():
        spine.set_color("#222222")
    ax.grid(color="#121212", linestyle="-", linewidth=0.8)
    ax.legend(
        loc="upper left",
        fontsize=8,
        labelcolor="#ffffff",
        framealpha=0.5,
        facecolor="#080808",
        edgecolor="#333333",
    )

    plt.tight_layout()
    return fig


def buat_compare_chart(tickers: list[str], dfs: list[pd.DataFrame]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(13, 4.5), facecolor="#000000")
    ax.set_facecolor("#000000")

    # Warna pembeda untuk maksimal 5 saham
    colors = ["#00ffff", "#00e676", "#ff00ff", "#ffa500", "#ff1744"]

    for df, ticker, color in zip(dfs, tickers, colors):
        # Tentukan basis awal yang valid (bukan NaN dan bukan nol)
        first_close = df["Close"].iloc[0]
        if pd.isna(first_close) or first_close == 0:
            valid_closes = df["Close"].dropna()
            first_close = valid_closes.iloc[0] if len(valid_closes) > 0 else 1.0

        norm = (df["Close"] / float(first_close)) * 100

        # Garis dengan efek pendar neon ganda
        ax.plot(df.index, norm, color=color, linewidth=1.6, label=ticker)
        ax.plot(df.index, norm, color=color, linewidth=3.5, alpha=0.20)
        ax.plot(df.index, norm, color=color, linewidth=7.0, alpha=0.08)

    ax.axhline(
        100, color="#8b949e", linewidth=0.8, linestyle="--", alpha=0.5
    )  # Base line
    ax.set_ylabel("Perubahan (%)", color="#ffa500", fontsize=9)
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.legend(
        fontsize=9,
        labelcolor="#ffffff",
        framealpha=0.5,
        facecolor="#080808",
        edgecolor="#333333",
        loc="upper left",
    )

    for spine in ax.spines.values():
        spine.set_color("#222222")
    ax.grid(color="#121212", linestyle="-", linewidth=0.8)
    ax.set_title(
        "Perbandingan Perubahan Harga (awal disamakan = 100)",
        color="#ffa500",
        fontsize=10,
        loc="left",
        fontweight="bold",
    )

    plt.tight_layout()
    return fig


def buat_volatilitas_chart(df: pd.DataFrame, ticker: str) -> plt.Figure:
    returns = df["Close"].pct_change().dropna()
    rolling_vol = returns.rolling(window=20).std() * np.sqrt(252) * 100

    fig, axes = plt.subplots(2, 1, figsize=(13, 5), facecolor="#000000", sharex=True)
    fig.subplots_adjust(hspace=0.08)

    ax1 = axes[0]
    ax1.set_facecolor("#000000")
    colors = ["#00e676" if v >= 0 else "#ff1744" for v in returns]
    ax1.bar(returns.index, returns * 100, color=colors, alpha=0.6, width=0.8)
    ax1.set_ylabel("Naik/Turun Harian (%)", color="#ffa500", fontsize=9)
    ax1.set_title(
        f"{ticker} -- Naik-Turun Harga Harian dan Gerak 20 Hari",
        color="#ffa500",
        fontsize=10,
        loc="left",
        fontweight="bold",
    )
    ax1.tick_params(colors="#8b949e", labelsize=8)
    ax1.axhline(0, color="#333333", linewidth=0.8)

    for spine in ax1.spines.values():
        spine.set_color("#222222")
    ax1.grid(color="#121212", linestyle="-", linewidth=0.8)

    ax2 = axes[1]
    ax2.set_facecolor("#000000")
    # Garis besarnya gerak harga
    ax2.plot(
        rolling_vol.index,
        rolling_vol,
        color="#ffa500",
        linewidth=1.5,
        label="Besarnya gerak harga 20 hari",
    )
    ax2.plot(rolling_vol.index, rolling_vol, color="#ffa500", linewidth=3.5, alpha=0.25)
    ax2.plot(rolling_vol.index, rolling_vol, color="#ffa500", linewidth=7.0, alpha=0.10)

    ax2.fill_between(rolling_vol.index, rolling_vol, alpha=0.08, color="#ffa500")
    ax2.set_ylabel("Gerak Harga (%)", color="#ffa500", fontsize=9)
    ax2.tick_params(colors="#8b949e", labelsize=8)
    ax2.legend(
        loc="upper left",
        fontsize=8,
        labelcolor="#ffffff",
        framealpha=0.5,
        facecolor="#080808",
        edgecolor="#333333",
    )

    for spine in ax2.spines.values():
        spine.set_color("#222222")
    ax2.grid(color="#121212", linestyle="-", linewidth=0.8)

    plt.tight_layout()
    return fig


def buat_stochastic_chart(df: pd.DataFrame) -> plt.Figure:
    k_line, d_line = hitung_stochastic(df["High"], df["Low"], df["Close"])
    fig, ax = plt.subplots(figsize=(13, 2.8), facecolor="#000000")
    ax.set_facecolor("#000000")

    # Garis %K (Amber) dengan pendar
    ax.plot(df.index, k_line, color="#ffa500", linewidth=1.4, label="%K (Cepat)")
    ax.plot(df.index, k_line, color="#ffa500", linewidth=3.5, alpha=0.20)

    # Garis %D (Cyan) dengan pendar
    ax.plot(df.index, d_line, color="#00ffff", linewidth=1.4, label="%D (Lambat)")
    ax.plot(df.index, d_line, color="#00ffff", linewidth=3.5, alpha=0.20)

    # Batas Jenuh
    ax.axhline(80, color="#ff1744", linewidth=1.0, linestyle="--", alpha=0.8)
    ax.axhline(20, color="#00e676", linewidth=1.0, linestyle="--", alpha=0.8)

    # Area pendar ekstrim
    ax.fill_between(
        df.index, k_line, 80, where=(k_line >= 80), alpha=0.15, color="#ff1744"
    )
    ax.fill_between(
        df.index, k_line, 20, where=(k_line <= 20), alpha=0.15, color="#00e676"
    )

    ax.set_ylim(-5, 105)
    ax.set_ylabel("Stochastic", color="#ffa500", fontsize=9)
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.set_title(
        "Stochastic -- Cek tanda harga mulai berbalik",
        color="#ffa500",
        fontsize=10,
        loc="left",
        fontweight="bold",
    )

    for spine in ax.spines.values():
        spine.set_color("#222222")
    ax.grid(color="#121212", linestyle="-", linewidth=0.8)
    ax.legend(
        loc="upper left",
        fontsize=8,
        labelcolor="#ffffff",
        framealpha=0.5,
        facecolor="#080808",
        edgecolor="#333333",
    )

    plt.tight_layout()
    return fig


def buat_obv_chart(df: pd.DataFrame) -> plt.Figure:
    obv = hitung_obv(df["Close"], df["Volume"])
    fig, ax = plt.subplots(figsize=(13, 2.8), facecolor="#000000")
    ax.set_facecolor("#000000")

    # OBV dengan pendar neon lime-green
    ax.plot(
        df.index, obv, color="#00e676", linewidth=1.5, label="OBV (Volume Laju Saldo)"
    )
    ax.plot(df.index, obv, color="#00e676", linewidth=3.5, alpha=0.25)
    ax.plot(df.index, obv, color="#00e676", linewidth=7.0, alpha=0.10)

    ax.fill_between(df.index, obv, alpha=0.08, color="#00e676")

    ax.set_ylabel("Volume Kumulatif", color="#ffa500", fontsize=9)
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.set_title(
        "OBV -- Cek apakah volume mendukung arah harga",
        color="#ffa500",
        fontsize=10,
        loc="left",
        fontweight="bold",
    )

    for spine in ax.spines.values():
        spine.set_color("#222222")
    ax.grid(color="#121212", linestyle="-", linewidth=0.8)
    ax.legend(
        loc="upper left",
        fontsize=8,
        labelcolor="#ffffff",
        framealpha=0.5,
        facecolor="#080808",
        edgecolor="#333333",
    )

    plt.tight_layout()
    return fig


def buat_atr_chart(df: pd.DataFrame) -> plt.Figure:
    atr = hitung_atr(df["High"], df["Low"], df["Close"])
    fig, ax = plt.subplots(figsize=(13, 2.8), facecolor="#000000")
    ax.set_facecolor("#000000")

    # ATR dengan pendar neon magenta
    ax.plot(df.index, atr, color="#ff00ff", linewidth=1.5, label="ATR(14)")
    ax.plot(df.index, atr, color="#ff00ff", linewidth=3.5, alpha=0.25)
    ax.plot(df.index, atr, color="#ff00ff", linewidth=7.0, alpha=0.10)

    ax.fill_between(df.index, atr, alpha=0.08, color="#ff00ff")

    ax.set_ylabel("Lebar Gerak Harga (Rp)", color="#ffa500", fontsize=9)
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.set_title(
        "ATR -- Seberapa lebar harga bergerak",
        color="#ffa500",
        fontsize=10,
        loc="left",
        fontweight="bold",
    )

    for spine in ax.spines.values():
        spine.set_color("#222222")
    ax.grid(color="#121212", linestyle="-", linewidth=0.8)
    ax.legend(
        loc="upper left",
        fontsize=8,
        labelcolor="#ffffff",
        framealpha=0.5,
        facecolor="#080808",
        edgecolor="#333333",
    )

    plt.tight_layout()
    return fig


def buat_financial_chart(df_fin: pd.DataFrame, ticker: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(13, 4.5), facecolor="#000000")
    ax.set_facecolor("#000000")
    
    # Indeks adalah tanggal laporan (biasanya datetime). Format ke Tahun.
    years = [str(date)[:4] for date in df_fin.index]
    
    raw_rev = df_fin["Revenue"]
    raw_net = df_fin["Net_Income"]
    
    # Cari nilai maksimum untuk menentukan skala
    max_val = max(raw_rev.abs().max(), raw_net.abs().max())
    if max_val >= 1e12:
        divisor = 1e12
        unit = "Rp Triliun"
    elif max_val >= 1e9:
        divisor = 1e9
        unit = "Rp Miliar"
    else:
        divisor = 1.0
        unit = "Rupiah"
        
    revenue = raw_rev / divisor
    net_income = raw_net / divisor
    
    x = np.arange(len(years))
    width = 0.35
    
    # Bar Chart dengan warna neon orange dan hijau
    rects1 = ax.bar(x - width/2, revenue, width, label="Pendapatan (Revenue)", color="#ffa500", alpha=0.85)
    rects2 = ax.bar(x + width/2, net_income, width, label="Laba Bersih (Net Income)", color="#00e676", alpha=0.85)
    
    # Tambahkan angka di atas setiap bar
    for r in rects1:
        h = r.get_height()
        sign = 1 if h >= 0 else -1
        offset = 3 if h >= 0 else -10
        ax.annotate(f"{h:.1f}",
                    xy=(r.get_x() + r.get_width() / 2, h),
                    xytext=(0, offset),  # 3 points vertical offset
                    textcoords="offset points",
                    ha="center", va="bottom" if h >= 0 else "top", color="#ffa500", fontsize=7.5)
                    
    for r in rects2:
        h = r.get_height()
        sign = 1 if h >= 0 else -1
        offset = 3 if h >= 0 else -10
        ax.annotate(f"{h:.1f}",
                    xy=(r.get_x() + r.get_width() / 2, h),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center", va="bottom" if h >= 0 else "top", color="#00e676", fontsize=7.5)
    
    ax.set_ylabel(f"Nilai ({unit})", color="#ffa500", fontsize=9)
    ax.set_title(f"{ticker} -- Tren Laporan Keuangan Tahunan (Revenue vs Net Income)", color="#ffa500", fontsize=11, fontweight="bold", loc="left", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.tick_params(colors="#8b949e", labelsize=8)
    
    for spine in ax.spines.values():
        spine.set_color("#222222")
    ax.grid(color="#121212", linestyle="-", linewidth=0.8)
    
    ax.legend(
        loc="upper left",
        fontsize=8,
        labelcolor="#ffffff",
        framealpha=0.5,
        facecolor="#080808",
        edgecolor="#333333"
    )
    
    plt.tight_layout()
    return fig


def buat_korelasi_chart(tickers: list[str], dfs: list[pd.DataFrame]) -> plt.Figure:
    """
    Render heatmap korelasi return harian antar ticker.
    Hanya muncul kalau setiap df punya >= 30 baris.
    """
    # Bangun DataFrame return harian tiap ticker
    returns_dict = {}
    for ticker, df in zip(tickers, dfs):
        kode = ticker.replace(".JK", "")
        ret = df["Close"].pct_change().dropna()
        returns_dict[kode] = ret

    df_ret = pd.DataFrame(returns_dict).dropna()
    if df_ret.empty or len(df_ret) < 5:
        fig, ax = plt.subplots(figsize=(5, 3), facecolor="#000000")
        ax.set_facecolor("#000000")
        ax.text(0.5, 0.5, "Data tidak cukup untuk hitung korelasi",
                ha="center", va="center", color="#8b949e", fontsize=10, transform=ax.transAxes)
        ax.axis("off")
        return fig

    corr = df_ret.corr()
    n = len(corr)

    fig, ax = plt.subplots(figsize=(max(5, n * 1.8), max(4, n * 1.6)), facecolor="#000000")
    ax.set_facecolor("#000000")

    # Bangun colormap manual: merah (#ff1744) untuk -1, hitam untuk 0, hijau (#00e676) untuk +1
    cmap = plt.cm.RdYlGn

    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    # Label sumbu
    labels = corr.columns.tolist()
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, color="#c9d1d9", fontsize=9, fontweight="bold")
    ax.set_yticklabels(labels, color="#c9d1d9", fontsize=9, fontweight="bold")
    ax.tick_params(colors="#8b949e", labelsize=9)

    # Annotasi nilai di setiap sel
    for i in range(n):
        for j in range(n):
            val = corr.values[i, j]
            txt_color = "#000000" if abs(val) > 0.5 else "#ffffff"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color=txt_color, fontsize=9, fontweight="bold")

    # Colorbar tipis
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#8b949e", labelsize=7)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#8b949e")

    for spine in ax.spines.values():
        spine.set_color("#222222")

    ax.set_title(
        "Korelasi Return Harian Antar Saham",
        color="#ffa500", fontsize=10, loc="left", fontweight="bold", pad=10
    )
    ax.set_xlabel("(+1 = bergerak bersama, -1 = berlawanan, 0 = tidak berhubungan)",
                  color="#8b949e", fontsize=7.5)

    plt.tight_layout()
    return fig


def buat_efficient_frontier_chart(
    sim_vols: list[float],
    sim_returns: list[float],
    sim_sharpes: list[float],
    max_sharpe: dict,
    min_vol: dict,
    tickers: list[str]
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(13, 5.5), facecolor="#000000")
    ax.set_facecolor("#000000")

    # Konversi ke persen
    vols_pct = np.array(sim_vols) * 100
    rets_pct = np.array(sim_returns) * 100

    # Scatter plot titik portofolio dengan colormap plasma
    sc = ax.scatter(
        vols_pct, rets_pct, c=sim_sharpes, cmap="plasma", marker="o", s=8, alpha=0.3
    )

    # Colorbar
    cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.03)
    cbar.ax.yaxis.set_tick_params(color="#8b949e", labelsize=8)
    cbar.set_label("Sharpe Ratio", color="#ffa500", fontsize=9, fontweight="bold")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#8b949e")

    # Tandai Max Sharpe (Bintang Merah)
    ax.scatter(
        max_sharpe["volatility"] * 100,
        max_sharpe["return"] * 100,
        color="#ff1744",
        marker="*",
        s=250,
        label="Maks Sharpe Ratio (Kombinasi Optimal)",
        edgecolors="black",
        linewidths=1.2,
        zorder=5
    )

    # Tandai Min Volatility (Bintang Cyan)
    ax.scatter(
        min_vol["volatility"] * 100,
        min_vol["return"] * 100,
        color="#00ffff",
        marker="*",
        s=250,
        label="Min Risiko (Volatilitas Terendah)",
        edgecolors="black",
        linewidths=1.2,
        zorder=5
    )

    ax.set_xlabel("Risiko (Volatilitas Ekspektasi Tahunan %)", color="#8b949e", fontsize=9, fontweight="bold")
    ax.set_ylabel("Imbal Hasil (Return Ekspektasi Tahunan %)", color="#8b949e", fontsize=9, fontweight="bold")
    ax.tick_params(colors="#8b949e", labelsize=8)

    ax.grid(color="#121212", linestyle="-", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#222222")

    ax.set_title(
        f"Alokasi Portofolio Optimal (Efficient Frontier) - {', '.join([t.replace('.JK', '') for t in tickers])}",
        color="#ffa500", fontsize=11, loc="left", fontweight="bold", pad=12
    )

    ax.legend(
        loc="upper left",
        fontsize=8.5,
        labelcolor="#ffffff",
        framealpha=0.5,
        facecolor="#080808",
        edgecolor="#333333"
    )

    plt.tight_layout()
    return fig


def buat_pie_chart_alokasi(labels: list[str], values: list[float], judul: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#000000")
    ax.set_facecolor("#000000")

    # Buat palet warna kustom bernuansa neon gelap
    colors = ["#ffa500", "#00ffff", "#00e676", "#ff00ff", "#ff1744", "#3d5afe", "#d500f9", "#00e5ff"]
    colors = colors[:len(labels)]
    if len(labels) > len(colors):
        # Tambahkan warna berulang jika emiten > 8
        colors = colors * (len(labels) // len(colors) + 1)
        colors = colors[:len(labels)]

    # Draw pie chart (Donut Style)
    pie_res = ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        textprops=dict(color="#ffffff", fontsize=8.5, fontweight="bold"),
        wedgeprops=dict(width=0.4, edgecolor="#000000", linewidth=1.5)
    )
    
    if len(pie_res) == 3:
        wedges, texts, autotexts = pie_res
    else:
        wedges, texts = pie_res
        autotexts = []
        
    # Sesuaikan style teks agar tidak tabrakan
    for autotext in autotexts:
        autotext.set_fontsize(8.5)
        autotext.set_color("#000000")

    ax.set_title(judul, color="#ffa500", fontsize=11, fontweight="bold", pad=15, loc="center")
    plt.tight_layout()
    return fig


def buat_bar_chart_dividen(tickers: list[str], values: list[float], judul: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(13, 4.5), facecolor="#000000")
    ax.set_facecolor("#000000")

    # Bersihkan nama ticker
    clean_tickers = [t.replace(".JK", "") for t in tickers]

    # Bar chart
    bars = ax.bar(clean_tickers, values, color="#00e676", alpha=0.8, width=0.5)

    # Tambahkan label nilai di atas bar
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            if h >= 1e6:
                label_val = f"Rp {h / 1e6:.2f} jt"
            elif h >= 1e3:
                label_val = f"Rp {h / 1e3:.0f} rb"
            else:
                label_val = f"Rp {h:,.0f}"
            ax.annotate(
                label_val,
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),  # offset 4 pt vertical
                textcoords="offset points",
                ha="center", va="bottom",
                color="#00e676", fontsize=8, fontweight="bold"
            )

    ax.set_ylabel("Estimasi Dividen (Rp)", color="#ffa500", fontsize=9, fontweight="bold")
    ax.tick_params(colors="#8b949e", labelsize=8)

    ax.grid(color="#121212", linestyle="-", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#222222")

    ax.set_title(judul, color="#ffa500", fontsize=11, fontweight="bold", pad=15, loc="left")
    plt.tight_layout()
    return fig


def buat_chart_relative_valuation(
    df_peers: pd.DataFrame, target_ticker: str, sector_name: str
) -> plt.Figure:
    """
    Membuat scatter plot relative valuation (PBV vs ROE %) grup sejenis (peer group).
    Sumbu X = PBV (Valuasi)
    Sumbu Y = ROE (%) (Profitabilitas)
    Garis median membagi 4 kuadran: Golden Zone, Premium Buy, Value Trap, Overvalued.
    """
    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor="#000000")
    ax.set_facecolor("#000000")
    
    # 1. Pastikan kolom yang dibutuhkan ada dan konversi ke numeric
    df = df_peers.copy()
    df["PBV"] = pd.to_numeric(df["PBV"], errors="coerce").fillna(0.0)
    df["ROE (%)"] = pd.to_numeric(df["ROE (%)"], errors="coerce").fillna(0.0)
    
    # Target ticker clean
    target_code = target_ticker.replace(".JK", "")
    
    # 2. Hitung median (kita saring data != 0.0 agar median akurat)
    valid_pbv = df["PBV"][df["PBV"] > 0]
    valid_roe = df["ROE (%)"][df["ROE (%)"] != 0.0]
    
    median_pbv = float(valid_pbv.median()) if not valid_pbv.empty else 1.0
    median_roe = float(valid_roe.median()) if not valid_roe.empty else 10.0
    
    # 3. Plot peers
    for _, row in df.iterrows():
        code = row["Kode"]
        pbv = row["PBV"]
        roe = row["ROE (%)"]
        is_target = (row["_ticker"] == target_ticker)
        
        if is_target:
            # Emiten target digambar sebagai bintang besar oranye menyala
            ax.scatter(
                pbv, roe,
                color="#ffa500",
                marker="*",
                s=300,
                edgecolors="#ffffff",
                linewidths=1.5,
                zorder=5,
                label=f"{code} (Target)"
            )
            # Label dengan font tebal putih
            ax.text(
                pbv + 0.05, roe + 0.2,
                code,
                color="#ffffff",
                fontsize=9.5,
                fontweight="bold",
                zorder=6
            )
        else:
            # Emiten kompetitor digambar sebagai bubble abu-abu semi-transparan
            ax.scatter(
                pbv, roe,
                color="#8b949e",
                alpha=0.6,
                s=120,
                edgecolors="#222222",
                linewidths=1,
                zorder=4
            )
            # Label kompetitor abu-abu
            ax.text(
                pbv + 0.05, roe + 0.2,
                code,
                color="#8b949e",
                fontsize=8,
                zorder=5
            )
            
    # 4. Tambahkan garis median sektoral
    ax.axvline(median_pbv, color="#333333", linestyle="--", linewidth=1.2, zorder=2)
    ax.axhline(median_roe, color="#333333", linestyle="--", linewidth=1.2, zorder=2)
    
    # 5. Beri label kuadran
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    # Lebarkan sedikit range agar teks kuadran tidak menempel di tepi
    margin_x = (xlim[1] - xlim[0]) * 0.15
    margin_y = (ylim[1] - ylim[0]) * 0.15
    ax.set_xlim(xlim[0] - margin_x/2, xlim[1] + margin_x)
    ax.set_ylim(ylim[0] - margin_y/2, ylim[1] + margin_y)
    
    # Update range setelah dilebarkan
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    # Label Kuadran
    # Kiri Atas: Golden Zone
    ax.text(
        xlim[0] + (median_pbv - xlim[0])*0.1,
        ylim[1] - (ylim[1] - median_roe)*0.15,
        "🏆 GOLDEN ZONE\n(Murah & ROE Tinggi)",
        color="#00e676", fontsize=7.5, fontweight="bold", alpha=0.75,
        va="top", ha="left"
    )
    # Kanan Atas: Premium Performers
    ax.text(
        xlim[1] - (xlim[1] - median_pbv)*0.1,
        ylim[1] - (ylim[1] - median_roe)*0.15,
        "💎 PREMIUM\n(Bagus tapi Mahal)",
        color="#00e5ff", fontsize=7.5, fontweight="bold", alpha=0.75,
        va="top", ha="right"
    )
    # Kiri Bawah: Value Traps
    ax.text(
        xlim[0] + (median_pbv - xlim[0])*0.1,
        ylim[0] + (median_roe - ylim[0])*0.15,
        "⚠️ VALUE TRAP\n(Murah tapi ROE Rendah)",
        color="#ffa500", fontsize=7.5, fontweight="bold", alpha=0.75,
        va="bottom", ha="left"
    )
    # Kanan Bawah: Overvalued
    ax.text(
        xlim[1] - (xlim[1] - median_pbv)*0.1,
        ylim[0] + (median_roe - ylim[0])*0.15,
        "🚨 OVERPRICED\n(Mahal & ROE Rendah)",
        color="#ff1744", fontsize=7.5, fontweight="bold", alpha=0.75,
        va="bottom", ha="right"
    )
    
    # 6. Label dan Style
    ax.set_xlabel("Price to Book Value (PBV) - Valuasi", color="#8b949e", fontsize=9, fontweight="bold")
    ax.set_ylabel("Return on Equity (ROE %) - Profitabilitas", color="#8b949e", fontsize=9, fontweight="bold")
    ax.tick_params(colors="#8b949e", labelsize=8)
    
    # Grid
    ax.grid(color="#121212", linestyle="-", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#222222")
        
    ax.set_title(
        f"Matriks Valuasi Sektoral (PBV vs ROE) - Sektor: {sector_name}",
        color="#ffa500", fontsize=11, fontweight="bold", pad=15, loc="left"
    )
    
    # Tambahkan garis penjelas median
    ax.text(
        median_pbv, ylim[0] + (ylim[1]-ylim[0])*0.05, f"Median PBV Sektor: {median_pbv:.2f}x",
        color="#555555", fontsize=7, rotation=90, ha="right", va="bottom"
    )
    ax.text(
        xlim[0] + (xlim[1]-xlim[0])*0.05, median_roe, f"Median ROE Sektor: {median_roe:.2f}%",
        color="#555555", fontsize=7, ha="left", va="bottom"
    )
    
    plt.tight_layout()
    return fig


