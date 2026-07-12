import math
from typing import Dict, Optional, Tuple

import pandas as pd
import streamlit as st


# ==================================================
# 0. 画面設定
# ==================================================
st.set_page_config(
    page_title="5大商社 ストレス格付シミュレーション",
    layout="wide",
)

st.title("5大商社 株価・信用格付ストレスシミュレーション")
st.markdown(
    """
マクロ経済指標のショックを標準偏差単位で入力し、Factor1〜Factor3を経由して
5大商社の株価変動率を推定します。さらに、ストレス時の時価総額、MDE
（有利子負債÷時価総額）、推定格付、格付内ポジション、追加借入余力を計算します。
"""
)


# ==================================================
# 1. マクロ・株価モデル
# ==================================================
MACRO_STD = {
    "z_global_stock": {"label": "世界株式", "std": 0.0486948, "unit": "対数差分"},
    "z_commodity": {"label": "商品市況", "std": 0.0475297, "unit": "対数差分"},
    "z_ir_usd": {"label": "米国金利", "std": 0.2672409, "unit": "単純差分"},
    "z_tc_bulker": {"label": "バルカー市況", "std": 0.1109817, "unit": "対数差分"},
    "z_vix": {"label": "VIX", "std": 0.2337528, "unit": "対数差分"},
    "z_jpy_usd": {"label": "円ドル", "std": 0.0282876, "unit": "対数差分"},
    "z_credit": {"label": "信用スプレッド", "std": 12.9939199, "unit": "単純差分"},
}

STOCK_STD = {
    "三井物産": 0.0797268,
    "伊藤忠商事": 0.0754037,
    "丸紅": 0.0866867,
    "三菱商事": 0.0828284,
    "住友商事": 0.0701995,
}

LOADINGS = {
    "三井物産": {"Factor1": 0.72590, "Factor2": 0.49199, "Factor3": 0.36047},
    "伊藤忠商事": {"Factor1": 0.40506, "Factor2": 0.40488, "Factor3": 0.81858},
    "丸紅": {"Factor1": 0.64118, "Factor2": 0.61796, "Factor3": 0.31174},
    "三菱商事": {"Factor1": 0.86815, "Factor2": 0.28135, "Factor3": 0.32979},
    "住友商事": {"Factor1": 0.34664, "Factor2": 0.83044, "Factor3": 0.38545},
}


# ==================================================
# 2. 順序ロジットモデル
# ==================================================
# SASのInterceptは負値で出力されているため、潜在スコア上の境界は符号反転して使用。
# スコアが高いほど高格付。
BETA_LNMCAP = 1.6382
BETA_MDE = -0.1402
BETA_TRADING = 1.2700

# 格付の下限・上限。単位は潜在スコア。
# AAAの上限、Bの下限は開区間。
RATING_BOUNDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "AA": (22.5905, None),
    "A": (18.2362, 22.5905),
    "BBB": (14.6687, 18.2362),
    "BB": (10.6384, 14.6687),
    "B": (None, 10.6384),
}

RATING_ORDER = ["AA", "A", "BBB", "BB", "B"]

# 元資料の単位：USD million
DEFAULT_COMPANY_DATA = pd.DataFrame(
    [
        {"会社名": "伊藤忠商事", "Ticker": "8001 JP Equity", "有利子負債_USD百万": 29933.012079, "時価総額_USD百万": 92131.69576305027},
        {"会社名": "丸紅", "Ticker": "8002 JP Equity", "有利子負債_USD百万": 16711.104141, "時価総額_USD百万": 49622.461167893016},
        {"会社名": "三菱商事", "Ticker": "8058 JP Equity", "有利子負債_USD百万": 39743.807706, "時価総額_USD百万": 101324.92077337702},
        {"会社名": "住友商事", "Ticker": "8053 JP Equity", "有利子負債_USD百万": 29609.491113, "時価総額_USD百万": 47533.991793556954},
        {"会社名": "三井物産", "Ticker": "8031 JP Equity", "有利子負債_USD百万": 39587.098896, "時価総額_USD百万": 81670.06973117728},
    ]
)


def rating_score(market_cap: float, debt: float) -> float:
    """順序ロジットの潜在スコアを計算する。金額単位は双方同一であればよい。"""
    if market_cap <= 0:
        raise ValueError("時価総額は0より大きい必要があります。")
    if debt < 0:
        raise ValueError("有利子負債は0以上である必要があります。")

    lnmcap = math.log(market_cap)
    mde = debt / market_cap
    return BETA_LNMCAP * lnmcap + BETA_MDE * mde + BETA_TRADING


def estimate_rating(score: float) -> str:
    """潜在スコアを格付カテゴリーに変換する。"""
    if score >= 22.5905:
        return "AA"
    if score >= 18.2362:
        return "A"
    if score >= 14.6687:
        return "BBB"
    if score >= 10.6384:
        return "BB"
    return "B"


def rating_position(score: float, rating: str) -> Optional[float]:
    """
    格付区間内の順位を0〜100%で返す。
    0%は一つ上の格付との境界、100%は一つ下の格付との境界。
    したがって、数値が小さいほど信用力が高く、ストレスで信用力が悪化すると数値は大きくなる。
    AA・Bは片側が開区間のためNoneを返す。
    """
    lower, upper = RATING_BOUNDS[rating]
    if lower is None or upper is None:
        return None

    # 潜在スコアは高いほど信用力が高い。
    # 従来の位置（下限=0%、上限=100%）を反転し、上限=0%、下限=100%とする。
    position = 100.0 * (upper - score) / (upper - lower)
    return min(max(position, 0.0), 100.0)


def max_additional_debt_without_downgrade(
    stress_market_cap: float,
    current_debt: float,
    stress_rating: str,
) -> Optional[float]:
    """
    ストレス時の推定格付から一段下に落ちない最大追加有利子負債額を解析的に計算。
    BB格はモデル上の最下位カテゴリーなのでNone。
    """
    lower_bound, _ = RATING_BOUNDS[stress_rating]
    if lower_bound is None:
        return None

    score_without_mde = BETA_LNMCAP * math.log(stress_market_cap) + BETA_TRADING

    # lower_bound = score_without_mde + BETA_MDE * (debt_max / stress_market_cap)
    debt_max = stress_market_cap * (lower_bound - score_without_mde) / BETA_MDE
    additional_debt = debt_max - current_debt

    # 既に境界以下にいる場合や丸め誤差を考慮し、負値は0とする。
    return max(additional_debt, 0.0)


def format_position(position: Optional[float]) -> str:
    return "—" if position is None else f"{position:.1f}%"


def format_rating_with_position(rating: str, position: Optional[float]) -> str:
    return rating if position is None else f"{rating}（{position:.1f}%）"


# ==================================================
# 3. Session Stateとサイドバー
# ==================================================
for key in MACRO_STD:
    st.session_state.setdefault(key, 0.0)

st.sidebar.header("マクロ経済指標ショック")

if st.sidebar.button("全ショックをゼロに戻す", use_container_width=True):
    for key in MACRO_STD:
        st.session_state[key] = 0.0
    st.rerun()

shock_values = {}
for key, item in MACRO_STD.items():
    shock_values[key] = st.sidebar.slider(
        item["label"],
        min_value=-5.0,
        max_value=5.0,
        step=0.1,
        key=key,
        help=f"1σ = {item['std']:.6f}（{item['unit']}）",
    )


# ==================================================
# 4. 会社別基礎データ入力
# ==================================================
st.subheader("会社別基礎データ")
st.caption(
    "単位はUSD百万です。時価総額は直近値へ更新して使用してください。"
    "有利子負債と時価総額は同一通貨・同一単位で入力します。"
)

company_data = st.data_editor(
    DEFAULT_COMPANY_DATA,
    use_container_width=True,
    hide_index=True,
    disabled=["会社名", "Ticker"],
    column_config={
        "有利子負債_USD百万": st.column_config.NumberColumn(
            "有利子負債（USD百万）", min_value=0.0, format="%.1f"
        ),
        "時価総額_USD百万": st.column_config.NumberColumn(
            "直近時価総額（USD百万）", min_value=0.000001, format="%.1f"
        ),
    },
    key="company_data_editor",
)


# ==================================================
# 5. Factor推定
# ==================================================
z_global_stock = shock_values["z_global_stock"]
z_commodity = shock_values["z_commodity"]
z_ir_usd = shock_values["z_ir_usd"]
z_tc_bulker = shock_values["z_tc_bulker"]
z_vix = shock_values["z_vix"]
z_jpy_usd = shock_values["z_jpy_usd"]
z_credit = shock_values["z_credit"]

factor1 = (
    0.32811 * z_global_stock
    + 0.17123 * z_commodity
    + 0.29563 * z_ir_usd
    + 0.11983 * z_tc_bulker
)

factor2 = (
    0.14307 * z_global_stock
    - 0.20085 * z_vix
    + 0.23310 * z_ir_usd
)

factor3 = (
    0.25139 * z_jpy_usd
    + 0.41651 * z_global_stock
    + 0.21302 * z_credit
)

factor_df = pd.DataFrame(
    {
        "因子": ["Factor1", "Factor2", "Factor3"],
        "名称": ["商品市況因子", "インフラ投資因子", "消費需要因子"],
        "推定値": [factor1, factor2, factor3],
    }
)

macro_rows = []
for key, z_value in shock_values.items():
    item = MACRO_STD[key]
    macro_rows.append(
        {
            "指標名": item["label"],
            "変動幅の定義": item["unit"],
            "標準偏差単位ショック": z_value,
            "標準偏差": item["std"],
            "実数値変動幅": z_value * item["std"],
        }
    )
macro_df = pd.DataFrame(macro_rows)


# ==================================================
# 6. 株価・格付ストレス計算
# ==================================================
company_lookup = company_data.set_index("会社名").to_dict("index")
result_rows = []

for company, loading in LOADINGS.items():
    if company not in company_lookup:
        st.error(f"会社別基礎データに {company} がありません。")
        st.stop()

    debt = float(company_lookup[company]["有利子負債_USD百万"])
    current_market_cap = float(company_lookup[company]["時価総額_USD百万"])

    if current_market_cap <= 0 or debt < 0:
        st.error(f"{company}の時価総額または有利子負債が不正です。")
        st.stop()

    z_log_return = (
        loading["Factor1"] * factor1
        + loading["Factor2"] * factor2
        + loading["Factor3"] * factor3
    )
    log_return_est = z_log_return * STOCK_STD[company]
    pct_return_est = math.exp(log_return_est) - 1.0

    stress_market_cap = current_market_cap * (1.0 + pct_return_est)
    current_mde = debt / current_market_cap
    stress_mde = debt / stress_market_cap

    current_score = rating_score(current_market_cap, debt)
    stress_score = rating_score(stress_market_cap, debt)
    current_rating = estimate_rating(current_score)
    stress_rating = estimate_rating(stress_score)
    current_position = rating_position(current_score, current_rating)
    stress_position = rating_position(stress_score, stress_rating)

    same_rating_position_change = (
        stress_position - current_position
        if current_rating == stress_rating
        and current_position is not None
        and stress_position is not None
        else None
    )

    rating_notch_change = RATING_ORDER.index(stress_rating) - RATING_ORDER.index(current_rating)
    additional_debt = max_additional_debt_without_downgrade(
        stress_market_cap=stress_market_cap,
        current_debt=debt,
        stress_rating=stress_rating,
    )

    result_rows.append(
        {
            "会社名": company,
            "推定株価変動率": pct_return_est,
            "現状時価総額_USD百万": current_market_cap,
            "ストレス時時価総額_USD百万": stress_market_cap,
            "有利子負債_USD百万": debt,
            "現状MDE": current_mde,
            "ストレス時MDE": stress_mde,
            "現状潜在スコア": current_score,
            "ストレス時潜在スコア": stress_score,
            "現状推定格付": current_rating,
            "現状格付内位置": current_position,
            "ストレス時推定格付": stress_rating,
            "ストレス時格付内位置": stress_position,
            "格付変化ノッチ": rating_notch_change,
            "同一格付内位置変化_pt": same_rating_position_change,
            "追加借入余力_USD百万": additional_debt,
        }
    )

result_df = pd.DataFrame(result_rows)


# ==================================================
# 7. 画面表示
# ==================================================
with st.expander("入力マクロ経済指標ショックと推定ファクター", expanded=False):
    left, right = st.columns(2)
    with left:
        st.dataframe(
            macro_df.style.format(
                {
                    "標準偏差単位ショック": "{:.2f}",
                    "標準偏差": "{:.6f}",
                    "実数値変動幅": "{:.6f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    with right:
        st.dataframe(
            factor_df.style.format({"推定値": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

st.subheader("ストレス計算結果")

summary_df = result_df.copy()
summary_df["現状推定格付"] = summary_df.apply(
    lambda row: format_rating_with_position(row["現状推定格付"], row["現状格付内位置"]),
    axis=1,
)
summary_df["ストレス時推定格付"] = summary_df.apply(
    lambda row: format_rating_with_position(row["ストレス時推定格付"], row["ストレス時格付内位置"]),
    axis=1,
)
summary_df["同一格付内位置変化"] = summary_df["同一格付内位置変化_pt"].apply(
    lambda x: "格付変更" if pd.isna(x) else f"{x:+.1f}pt"
)
summary_df["格付変化"] = summary_df["格付変化ノッチ"].apply(
    lambda x: "据え置き" if x == 0 else (f"{x}ノッチ低下" if x > 0 else f"{abs(x)}ノッチ上昇")
)
summary_df["追加借入余力_USD百万"] = summary_df["追加借入余力_USD百万"].apply(
    lambda x: None if pd.isna(x) else x
)

summary_columns = [
    "会社名",
    "推定株価変動率",
    "現状時価総額_USD百万",
    "ストレス時時価総額_USD百万",
    "現状MDE",
    "ストレス時MDE",
    "現状推定格付",
    "ストレス時推定格付",
    "格付変化",
    "同一格付内位置変化",
    "追加借入余力_USD百万",
]

st.dataframe(
    summary_df[summary_columns].style.format(
        {
            "推定株価変動率": "{:.2%}",
            "現状時価総額_USD百万": "{:,.1f}",
            "ストレス時時価総額_USD百万": "{:,.1f}",
            "現状MDE": "{:.3f}x",
            "ストレス時MDE": "{:.3f}x",
            "追加借入余力_USD百万": lambda x: "—" if pd.isna(x) else f"{x:,.1f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.subheader("会社別 格付余裕度")
for _, row in result_df.iterrows():
    company = row["会社名"]
    current_pos = row["現状格付内位置"]
    stress_pos = row["ストレス時格付内位置"]
    additional_debt = row["追加借入余力_USD百万"]

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.4, 1.4, 1.8])
        c1.markdown(f"### {company}")
        c2.metric(
            "現状推定格付",
            format_rating_with_position(row["現状推定格付"], current_pos),
        )
        c3.metric(
            "ストレス時推定格付",
            format_rating_with_position(row["ストレス時推定格付"], stress_pos),
            delta=(
                "据え置き"
                if row["格付変化ノッチ"] == 0
                else f"{int(row['格付変化ノッチ'])}ノッチ低下"
            ),
            delta_color="inverse",
        )
        c4.metric(
            "格下げ回避可能な追加借入額",
            "—" if pd.isna(additional_debt) else f"USD {additional_debt:,.1f}百万",
        )

        if stress_pos is not None:
            st.progress(
                int(round(stress_pos)),
                text=(
                    f"ストレス時の{row['ストレス時推定格付']}格内ポジション："
                    f"{stress_pos:.1f}%（0%が一段上、100%が一段下の格付境界）"
                ),
            )
        else:
            st.caption("最上位または最下位カテゴリーのため、格付内位置は表示していません。")

st.subheader("推定株価変動率")
chart_df = result_df.set_index("会社名")[["推定株価変動率"]]
st.bar_chart(chart_df)

with st.expander("計算明細", expanded=False):
    detail_columns = [
        "会社名",
        "現状潜在スコア",
        "ストレス時潜在スコア",
        "現状格付内位置",
        "ストレス時格付内位置",
        "有利子負債_USD百万",
        "追加借入余力_USD百万",
    ]
    st.dataframe(
        result_df[detail_columns].style.format(
            {
                "現状潜在スコア": "{:.4f}",
                "ストレス時潜在スコア": "{:.4f}",
                "現状格付内位置": lambda x: format_position(x),
                "ストレス時格付内位置": lambda x: format_position(x),
                "有利子負債_USD百万": "{:,.1f}",
                "追加借入余力_USD百万": lambda x: "—" if pd.isna(x) else f"{x:,.1f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

st.info(
    "格付内順位は、0%が一つ上の格付との境界、100%が一つ下の格付との境界です。"
    "追加借入余力は、ストレス時時価総額を固定し、有利子負債の増加がMDEを通じて"
    "潜在スコアを低下させるものとして計算しています。"
)

st.caption(
    "モデル式：潜在スコア = 1.6382 × ln(時価総額) − 0.1402 × "
    "（有利子負債÷時価総額） + 1.2700（商社・流通業ダミー）。"
    "金額単位はUSD百万。"
)