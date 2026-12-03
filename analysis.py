"""
무엇이 자동차 연비를 결정하나 — UCI Auto MPG 데이터 분석

흐름: ① 읽기·구조 보기 → ② 결측 처리 → ③ 이상치 점검 → ④ 중복 점검
      → ⑤ 파생 열 → ⑥ 그룹 비교 → ⑦ 상관 분석 → ⑧ 시각화 → ⑨ 결론

실행: py -3.14 analysis.py   (images/, data/processed/ 를 다시 만든다)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# ── 경로 ──────────────────────────────────────────────
BASE = Path(__file__).resolve().parent
RAW_PATH = BASE / "data" / "raw" / "auto-mpg.data"
CLEAN_PATH = BASE / "data" / "processed" / "auto_mpg_clean.csv"
IMG_DIR = BASE / "images"

# ── 단위 변환 상수 ────────────────────────────────────
MPG_TO_KML = 0.425144   # 1 mpg(미국 갤런) = 0.425144 km/L
LB_TO_KG = 0.453592     # 1 lb = 0.453592 kg
CUIN_TO_L = 0.0163871   # 1 in³ = 0.0163871 L

# ── 레이싱 팔레트 (레드·블랙·그레이) ─────────────────
RED = "#E10600"
BLACK = "#111111"
DARK_GRAY = "#555555"
GRAY = "#9A9A9A"
LIGHT_GRAY = "#D9D9D9"

ORIGIN_COLORS = {"미국": BLACK, "유럽": GRAY, "일본": RED}
CYL_COLORS = {"4기통": RED, "6기통": GRAY, "8기통": BLACK, "기타(3·5기통)": "#E8A09E"}

COLUMNS = ["mpg", "cylinders", "displacement", "horsepower", "weight",
           "acceleration", "model_year", "origin", "car_name"]


def setup_style():
    """그래프 공통 스타일: 한글 폰트, 마이너스 기호, 해상도."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.family": "Malgun Gothic",
        "axes.unicode_minus": False,
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.edgecolor": DARK_GRAY,
        "grid.color": "#EBEBEB",
    })


def section(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


# ① 읽기·구조 보기 ───────────────────────────────────
def load_data():
    section("① 데이터 읽기·구조 보기")
    # 공백 구분 + 차 이름은 큰따옴표, 결측은 '?'
    df = pd.read_csv(RAW_PATH, sep=r"\s+", names=COLUMNS, quotechar='"', na_values="?")
    print(f"크기: {df.shape[0]}행 × {df.shape[1]}열")
    print(df.dtypes.to_string())
    print("\n결측 개수:")
    print(df.isna().sum()[lambda s: s > 0].to_string())
    print("\n기초 통계:")
    print(df.describe().round(1).to_string())
    return df


# ② 결측 처리 ─────────────────────────────────────────
def fill_missing(df):
    section("② 결측 처리 (horsepower '?')")
    missing = df[df["horsepower"].isna()]
    print(missing[["car_name", "cylinders", "displacement", "weight"]].to_string())

    # 근거: 마력은 실린더 수와 강하게 연관 → 전체 중앙값보다 같은 실린더 그룹 중앙값이 현실적
    cyl_median = df.groupby("cylinders")["horsepower"].median()
    print("\n실린더별 마력 중앙값:")
    print(cyl_median.to_string())

    df = df.copy()
    df["hp_imputed"] = df["horsepower"].isna()  # 채운 행 표시(투명성)
    df["horsepower"] = df["horsepower"].fillna(df["cylinders"].map(cyl_median))
    print(f"\n채운 값: {df.loc[df['hp_imputed'], 'horsepower'].tolist()}")
    print(f"남은 결측: {df['horsepower'].isna().sum()}개")
    return df


# ③ 이상치 점검 (IQR) ─────────────────────────────────
def check_outliers(df):
    section("③ 이상치 점검 (IQR 1.5배) — 지우지 않고 판단만")
    cols = ["mpg", "displacement", "horsepower", "weight", "acceleration"]
    result = {}
    for col in cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out = df[(df[col] < low) | (df[col] > high)]
        result[col] = len(out)
        print(f"{col:13s} 범위 [{low:7.1f}, {high:7.1f}]  이상치 {len(out)}개")
        if len(out):
            show = out.sort_values(col)[["car_name", col, "cylinders"]]
            print("   " + show.head(5).to_string(index=False).replace("\n", "\n   "))
    print("\n판단: 이상치는 고마력 8기통 머슬카, 경량 디젤·소형차 같은 '실제 존재하는 차'다."
          "\n      입력 오류가 아니라 차종 차이라는 신호이므로 삭제하지 않는다.")
    return result


# ④ 중복 점검 ─────────────────────────────────────────
def check_duplicates(df):
    section("④ 중복 점검")
    full_dup = df.duplicated().sum()
    name_dup = df["car_name"].duplicated(keep=False).sum()
    print(f"완전히 같은 행: {full_dup}개")
    print(f"차 이름이 겹치는 행: {name_dup}개 (연식·사양이 달라 별개 모델로 보고 유지)")
    return full_dup


# ⑤ 파생 열 ───────────────────────────────────────────
def add_features(df):
    section("⑤ 파생 열 만들기")
    df = df.copy()
    df["year"] = 1900 + df["model_year"]
    df["origin_name"] = df["origin"].map({1: "미국", 2: "유럽", 3: "일본"})
    df["kml"] = (df["mpg"] * MPG_TO_KML).round(2)
    df["weight_kg"] = (df["weight"] * LB_TO_KG).round(0)
    df["displacement_l"] = (df["displacement"] * CUIN_TO_L).round(2)
    df["cyl_group"] = df["cylinders"].map({4: "4기통", 6: "6기통", 8: "8기통"}).fillna("기타(3·5기통)")
    # 오일쇼크(1973, 1979)를 기준으로 시기 구분
    df["era"] = pd.cut(df["year"], bins=[1969, 1973, 1979, 1982],
                       labels=["1970~73 (1차 오일쇼크 전)", "1974~79", "1980~82 (2차 오일쇼크 후)"])
    print("추가: year, origin_name, kml(km/L), weight_kg, displacement_l, cyl_group, era")
    print(df[["car_name", "year", "origin_name", "mpg", "kml", "weight_kg"]].head(3).to_string(index=False))
    return df


# ⑥ 그룹 비교 ─────────────────────────────────────────
def compare_groups(df):
    section("⑥ 그룹 비교")
    agg = {"대수": ("kml", "size"), "평균 km/L": ("kml", "mean"), "중앙값 km/L": ("kml", "median"),
           "평균 mpg": ("mpg", "mean"), "평균 무게 kg": ("weight_kg", "mean"), "평균 마력": ("horsepower", "mean")}

    by_origin = df.groupby("origin_name").agg(**agg).round(1)
    by_cyl = df.groupby("cylinders").agg(**agg).round(1)
    by_era = df.groupby("era", observed=True).agg(**agg).round(1)
    by_year = df.groupby("year").agg(**agg).round(1)

    for name, table in [("제조국별", by_origin), ("실린더별", by_cyl),
                        ("시기별", by_era), ("연식별", by_year)]:
        print(f"\n[{name}]")
        print(table.to_string())

    # 연식 × 제조국 평균 km/L
    pivot = df.pivot_table(index="year", columns="origin_name", values="kml", aggfunc="mean").round(1)
    print("\n[연식 × 제조국 평균 km/L]")
    print(pivot.to_string())
    return {"origin": by_origin, "cyl": by_cyl, "era": by_era, "year": by_year, "pivot": pivot}


# ⑦ 상관 분석 ─────────────────────────────────────────
CORR_LABELS = {"kml": "연비(km/L)", "weight_kg": "무게(kg)", "displacement_l": "배기량(L)",
               "horsepower": "마력(hp)", "cylinders": "실린더 수",
               "acceleration": "가속(0→60mph, 초)", "year": "연식"}


def correlation(df):
    section("⑦ 상관 분석 (피어슨)")
    corr = df[list(CORR_LABELS)].corr().round(2)
    print(corr.to_string())
    print("\n연비와의 상관 (강한 순):")
    kml_corr = corr["kml"].drop("kml").sort_values(key=abs, ascending=False)
    print(kml_corr.to_string())

    # 같은 무게대 안에서도 연식 효과가 남는지 확인 (무게 3구간)
    df = df.copy()
    df["weight_band"] = pd.qcut(df["weight_kg"], 3, labels=["가벼움", "중간", "무거움"])
    band = df.pivot_table(index="weight_band", columns="era", values="kml",
                          aggfunc="mean", observed=True).round(1)
    print("\n[무게 구간(3등분) × 시기 평균 km/L] — 무게를 맞춰도 연식 효과가 남는가?")
    print(band.to_string())
    return corr, band


# ⑧ 시각화 ───────────────────────────────────────────
def save(fig, name):
    path = IMG_DIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"저장: images/{name}")


def plot_distribution(df, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df["kml"], bins=np.arange(3, 20.5, 1), color=DARK_GRAY, edgecolor="white")
    mean, median = df["kml"].mean(), df["kml"].median()
    ax.axvline(median, color=RED, lw=2, label=f"중앙값 {median:.1f} km/L")
    ax.axvline(mean, color=BLACK, lw=2, ls="--", label=f"평균 {mean:.1f} km/L")
    ax.set(title="연비 분포 (398대)", xlabel="연비 (km/L)", ylabel="차량 수 (대)")
    ax.legend(frameon=False)
    if own:
        sec = ax.secondary_xaxis("top", functions=(lambda x: x / MPG_TO_KML, lambda x: x * MPG_TO_KML))
        sec.set_xlabel("연비 (mpg)", color=DARK_GRAY)
        save(fig, "01_kml_distribution.png")


def plot_year_trend(df, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(9, 5))
    for shock, label in [(1973, "1차 오일쇼크\n(1973)"), (1979, "2차 오일쇼크\n(1979)")]:
        ax.axvline(shock, color=LIGHT_GRAY, lw=6, zorder=0)
        ax.text(shock + 0.15, 5.3, label, fontsize=9, color=DARK_GRAY, va="bottom")
    for origin, color in ORIGIN_COLORS.items():
        s = df[df["origin_name"] == origin].groupby("year")["kml"].mean()
        ax.plot(s.index, s.values, color=color, lw=1.3, ls="--", alpha=0.8, marker="o", ms=4, label=origin)
    total = df.groupby("year")["kml"].mean()
    ax.plot(total.index, total.values, color=RED, lw=3.5, label="전체 평균", zorder=5)
    ax.annotate(f"{total.iloc[0]:.1f}", (total.index[0], total.iloc[0]), xytext=(-24, -4),
                textcoords="offset points", color=BLACK, fontweight="bold")
    ax.annotate(f"{total.iloc[-1]:.1f}", (total.index[-1], total.iloc[-1]), xytext=(4, 6),
                textcoords="offset points", color=BLACK, fontweight="bold")
    ax.set(title="연식별 평균 연비 추세 (1970→1982)", xlabel="연식 (년)",
           ylabel="평균 연비 (km/L)", ylim=(5, 19), xlim=(1969.2, 1982.8), xticks=range(1970, 1983, 2))
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=9)
    if own:
        save(fig, "02_year_trend.png")


def plot_origin_box(df, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8, 5))
    order = ["미국", "유럽", "일본"]
    sns.boxplot(data=df, x="origin_name", y="kml", hue="origin_name", order=order,
                palette=ORIGIN_COLORS, width=0.5, legend=False, ax=ax,
                boxprops={"alpha": 0.85}, medianprops={"color": "white", "lw": 2},
                flierprops={"marker": "o", "markersize": 4})
    medians = df.groupby("origin_name")["kml"].median()
    counts = df["origin_name"].value_counts()
    for i, o in enumerate(order):
        ax.text(i, medians[o] + 0.3, f"중앙값 {medians[o]:.1f}", ha="center",
                fontsize=9, color=BLACK, fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xticks(range(3), [f"{o}\n(n={counts[o]})" for o in order])
    ax.set(title="제조국별 연비 분포", xlabel="제조국", ylabel="연비 (km/L)")
    if own:
        save(fig, "03_origin_boxplot.png")


def plot_weight_scatter(df, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(9, 5.5))
    for grp in ["8기통", "6기통", "기타(3·5기통)", "4기통"]:
        sub = df[df["cyl_group"] == grp]
        ax.scatter(sub["weight_kg"], sub["kml"], s=28, color=CYL_COLORS[grp],
                   edgecolor="white", linewidth=0.6, alpha=0.85, label=f"{grp} ({len(sub)}대)")
    # 추세선(1차 직선) — 경향 확인용, 예측 모델 아님
    slope, intercept = np.polyfit(df["weight_kg"], df["kml"], 1)
    xs = np.linspace(df["weight_kg"].min(), df["weight_kg"].max(), 50)
    ax.plot(xs, slope * xs + intercept, color=BLACK, lw=1.5, ls="--",
            label=f"추세선 (100kg당 {slope * 100:+.2f} km/L)")
    r = df["weight_kg"].corr(df["kml"])
    ax.set(title="무게가 무거울수록 연비는 낮아진다", xlabel="차량 무게 (kg)", ylabel="연비 (km/L)")
    leg = ax.legend(frameon=False, fontsize=9, loc="upper right", title=f"상관계수 r = {r:.2f}")
    leg.get_title().set_fontweight("bold")
    if own:
        save(fig, "04_weight_vs_kml.png")


def plot_heatmap(corr, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8, 6.5))
    cmap = LinearSegmentedColormap.from_list("race", [BLACK, "#F2F2F2", RED])
    labels = [CORR_LABELS[c] for c in corr.columns]
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1, square=True,
                linewidths=1, linecolor="white", cbar_kws={"shrink": 0.8},
                xticklabels=labels, yticklabels=labels, ax=ax, annot_kws={"fontsize": 9})
    ax.collections[0].colorbar.set_label("상관계수 r", labelpad=12)
    ax.set_title("변수 간 상관계수 (피어슨 r)")
    ax.tick_params(axis="x", rotation=40)
    plt.setp(ax.get_xticklabels(), ha="right")
    if own:
        save(fig, "05_correlation_heatmap.png")


def plot_cylinders(df, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8, 4.5))
    g = df.groupby("cylinders").agg(kml=("kml", "mean"), n=("kml", "size"))
    colors = [RED if c == 4 else (BLACK if c == 8 else GRAY) for c in g.index]
    bars = ax.bar([f"{c}기통" for c in g.index], g["kml"], color=colors, width=0.6)
    for bar, (kml, n) in zip(bars, g[["kml", "n"]].itertuples(index=False)):
        ax.text(bar.get_x() + bar.get_width() / 2, kml + 0.2, f"{kml:.1f}\n(n={n})",
                ha="center", va="bottom", fontsize=9)
    ax.set(title="실린더 수별 평균 연비", xlabel="실린더 수", ylabel="평균 연비 (km/L)",
           ylim=(0, g["kml"].max() * 1.3))
    if own:
        save(fig, "06_cylinders_bar.png")


def plot_dashboard(df, corr):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    fig.patch.set_facecolor("white")
    plot_year_trend(df, axes[0, 0])
    plot_origin_box(df, axes[0, 1])
    plot_weight_scatter(df, axes[1, 0])
    plot_cylinders(df, axes[1, 1])
    # 상단 KPI 띠
    kpi = (f"398대 · 1970~1982 · 평균 {df['kml'].mean():.1f} km/L ({df['mpg'].mean():.1f} mpg)   |   "
           f"무게-연비 r = {corr.loc['weight_kg', 'kml']:.2f}   |   "
           f"연식-연비 r = {corr.loc['year', 'kml']:.2f}")
    fig.suptitle("연비 피트 리포트 — UCI Auto MPG",
                 fontsize=20, fontweight="bold", color=BLACK, y=1.0)
    fig.text(0.5, 0.955, kpi, ha="center", fontsize=12, color="white",
             bbox={"facecolor": RED, "edgecolor": "none", "pad": 6})
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3)
    save(fig, "07_dashboard.png")


def make_plots(df, corr):
    section("⑧ 시각화")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for old in IMG_DIR.glob("*.png"):
        old.unlink()  # 이전 결과 정리 후 다시 생성
    plot_distribution(df)
    plot_year_trend(df)
    plot_origin_box(df)
    plot_weight_scatter(df)
    plot_heatmap(corr)
    plot_cylinders(df)
    plot_dashboard(df, corr)


# ⑨ 결론 ─────────────────────────────────────────────
def conclude(df, groups, corr, band):
    section("⑨ 결론")
    o = groups["origin"]["평균 km/L"]
    y = groups["year"]["평균 km/L"]
    c = groups["cyl"]["평균 km/L"]
    print(f"1) 무게가 핵심: 무게-연비 r = {corr.loc['weight_kg', 'kml']:.2f}, "
          f"배기량 {corr.loc['displacement_l', 'kml']:.2f}, 마력 {corr.loc['horsepower', 'kml']:.2f}, "
          f"실린더 {corr.loc['cylinders', 'kml']:.2f}")
    print(f"2) 실린더: 4기통 {c[4]:.1f} km/L vs 8기통 {c[8]:.1f} km/L ({c[4] / c[8]:.1f}배)")
    print(f"3) 연식: 1970년 {y[1970]:.1f} → 1982년 {y[1982]:.1f} km/L "
          f"({(y[1982] / y[1970] - 1) * 100:+.0f}%), 연식-연비 r = {corr.loc['year', 'kml']:.2f}")
    print(f"4) 제조국: 일본 {o['일본']:.1f} / 유럽 {o['유럽']:.1f} / 미국 {o['미국']:.1f} km/L — "
          f"평균 무게 미국 {groups['origin'].loc['미국', '평균 무게 kg']:.0f}kg vs "
          f"일본 {groups['origin'].loc['일본', '평균 무게 kg']:.0f}kg")
    print("5) 무게 구간을 맞춰도 시기가 늦을수록 연비가 높다 → 무게 외 기술 개선 흔적(단, 인과 아님)")
    print(band.to_string())


def save_clean(df):
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cols = ["car_name", "year", "origin_name", "cylinders", "cyl_group", "mpg", "kml",
            "displacement", "displacement_l", "horsepower", "hp_imputed",
            "weight", "weight_kg", "acceleration", "era"]
    df[cols].to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")
    print(f"\n정제 데이터 저장: data/processed/{CLEAN_PATH.name} ({len(df)}행)")


def main():
    setup_style()
    df = load_data()
    df = fill_missing(df)
    check_outliers(df)
    check_duplicates(df)
    df = add_features(df)
    groups = compare_groups(df)
    corr, band = correlation(df)
    make_plots(df, corr)
    save_clean(df)
    conclude(df, groups, corr, band)


if __name__ == "__main__":
    main()
