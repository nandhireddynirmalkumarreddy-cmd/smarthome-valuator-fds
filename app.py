

import warnings
warnings.filterwarnings("ignore")

import inspect
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import gradio as gr

rng = np.random.default_rng(42)

facing_map = {"East": 1.03, "North": 1.02, "West": 1.00, "South": 0.99}

catalog_rows = [
    # 1 BHK (East, North, West, South)
    ("HOME-101", "East",  1,  2,  620, 4300, 58),
    ("HOME-102", "North", 1,  4,  660, 4500, 64),
    ("HOME-103", "West",  1,  7,  600, 4100, 52),
    ("HOME-104", "South", 1, 11,  580, 3900, 45),
    # 2 BHK (East, North, West, South)
    ("HOME-201", "East",  2,  3, 1120, 4600, 82),
    ("HOME-202", "North", 2,  5, 1180, 4800, 88),
    ("HOME-203", "West",  2,  8, 1080, 4350, 74),
    ("HOME-204", "South", 2, 14, 1050, 4100, 62),
    # 3 BHK (East, North, West, South)
    ("HOME-301", "East",  3,  2, 1620, 5100, 96),
    ("HOME-302", "North", 3,  6, 1700, 5250, 102),
    ("HOME-303", "West",  3,  9, 1580, 4800, 84),
    ("HOME-304", "South", 3, 16, 1540, 4500, 70),
    # 4 BHK (East, North, West, South)
    ("HOME-401", "East",  4,  1, 2450, 5900, 78),
    ("HOME-402", "North", 4,  4, 2600, 6100, 85),
    ("HOME-403", "West",  4,  7, 2350, 5500, 66),
    ("HOME-404", "South", 4, 13, 2280, 5200, 54),
]

df = pd.DataFrame(
    catalog_rows,
    columns=[
        "property_id", "facing", "bhk",
        "house_age", "area_sqft", "price_per_sqft", "monthly_demand",
    ],
)

facing_mult = df["facing"].map(facing_map)
age_factor = np.clip(1.0 - 0.012 * df["house_age"], 0.55, 1.0)
df["selling_price"] = (
    df["price_per_sqft"] * df["area_sqft"] * age_factor * facing_mult
    + df["bhk"] * 150000
).clip(1200000, None)

df["log_price"] = np.log(df["selling_price"])
df["segment"] = pd.qcut(df["selling_price"], q=3, labels=["Modern", "Duplex", "Luxury"])

ts_df = pd.DataFrame({
    "month": pd.date_range("2025-01-01", periods=12, freq="ME"),
    "index_rate": np.cumprod(1 + rng.normal(0.008, 0.015, 12)) * 4500,
    "transactions": rng.integers(180, 360, 12),
})

print(f"Catalog ready: {len(df)} houses (4 per BHK across East, North, West, South).")

import plotly.graph_objects as go

FEATURES = ["house_age", "price_per_sqft", "bhk", "area_sqft", "monthly_demand"]
X = df[FEATURES]
y_log = df["log_price"]
y_seg = LabelEncoder().fit_transform(df["segment"])
SEG_NAMES = ["Modern", "Duplex", "Luxury"]

price_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
price_model.fit(X, y_log)

seg_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
seg_model.fit(X, y_seg)

X_scaled = StandardScaler().fit_transform(X)
df["market_cluster"] = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X_scaled)

rec_cols = ["bhk", "house_age", "area_sqft", "price_per_sqft"]
rec_scaler = StandardScaler().fit(df[rec_cols])
rec_matrix = rec_scaler.transform(df[rec_cols])

def format_inr(amount: float) -> str:
    amount = float(amount)
    if amount >= 1e7:
        return f"₹{amount / 1e7:.2f} Cr"
    return f"₹{amount / 1e5:.2f} L"

def recommend_similar_properties(bhk: int, age: int, area_sqft: int, ppsf: float, top_k: int = 4) -> pd.DataFrame:
    query = pd.DataFrame([[bhk, age, area_sqft, ppsf]], columns=rec_cols)
    sims = cosine_similarity(rec_scaler.transform(query), rec_matrix)[0]
    top_ids = np.argsort(sims)[::-1][:top_k]
    out = df.iloc[top_ids][["property_id", "facing", "bhk", "house_age", "area_sqft", "selling_price"]].copy()
    out["Estimated Value"] = out["selling_price"].apply(format_inr)
    out["Match Score"] = np.round(sims[top_ids] * 100, 1).astype(str) + "%"
    return out[["property_id", "facing", "bhk", "house_age", "area_sqft", "Estimated Value", "Match Score"]]

def make_market_overview_plot():
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        ax.title.set_color("#f8fafc")

    sns.histplot(df["selling_price"] / 1e5, bins=10, kde=True, ax=axes[0, 0], color="#3b82f6")
    axes[0, 0].set_title("Price Distribution (₹ Lakhs)")
    axes[0, 0].set_xlabel("Price (₹ Lakhs)")

    axes[0, 1].plot(ts_df["month"], ts_df["index_rate"], marker="o", color="#10b981", linewidth=2)
    axes[0, 1].set_title("12-Month Rate Index (₹/sq ft)")
    axes[0, 1].tick_params(axis="x", rotation=30)

    corr_cols = ["house_age", "bhk", "area_sqft", "price_per_sqft", "selling_price"]
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1, 0], cbar=False)
    axes[1, 0].set_title("Feature Correlation Matrix")

    sns.scatterplot(
        data=df, x="area_sqft", y="selling_price", hue="segment",
        palette="viridis", ax=axes[1, 1], alpha=0.9, s=70
    )
    axes[1, 1].set_title("Area vs Selling Price by Segment")
    axes[1, 1].set_xlabel("Built-up Area (sq ft)")
    axes[1, 1].set_ylabel("Price (₹)")
    axes[1, 1].legend(facecolor="#0f172a", labelcolor="#f8fafc")

    plt.tight_layout()
    return fig

def make_future_price_plotly(
    property_id: str,
    bhk: int,
    facing: str,
    age: int,
    area_sqft: int,
    current_price: float,
    horizon_years: int = 10,
    annual_growth: float = 0.065,
):
    years = list(range(0, int(horizon_years) + 1))
    age_0 = int(np.clip(age, 0, 60))
    age_factor_0 = float(np.clip(1.0 - 0.012 * age_0, 0.55, 1.0))

    prices_lakhs = []
    for t in years:
        age_t = age_0 + t
        age_factor_t = float(np.clip(1.0 - 0.012 * age_t, 0.55, 1.0))
        dep_ratio = age_factor_t / max(age_factor_0, 1e-6)
        price_t = float(current_price) * ((1.0 + annual_growth) ** t) * dep_ratio
        prices_lakhs.append(round(price_t / 1e5, 2))

    high_lakhs = [round(v * 1.05, 2) for v in prices_lakhs]
    low_lakhs = [round(v * 0.95, 2) for v in prices_lakhs]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=years + years[::-1],
            y=high_lakhs + low_lakhs[::-1],
            fill="toself",
            fillcolor="rgba(30, 58, 95, 0.45)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="±5% Range",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=years,
            y=prices_lakhs,
            mode="lines+markers",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=7, color="#38bdf8"),
            name="Projected Price (₹ Lakhs)",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        title=f"Future Selling Price Prediction — {property_id} ({bhk} BHK, {facing} Facing, {int(area_sqft):,} sq ft)",
        xaxis=dict(title="Years From Now", tickmode="linear", dtick=2, gridcolor="#334155"),
        yaxis=dict(title="Predicted Selling Price (₹ Lakhs)", gridcolor="#334155"),
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        height=400,
        margin=dict(l=40, r=20, t=55, b=40),
        legend=dict(orientation="v", y=0.95, x=1.02),
    )
    return fig

def make_explorer_3d_for_input(bhk: int, facing: str, age: int, area_sqft: int, current_price: float):
    fig = go.Figure()
    palette = {"Modern": "#38bdf8", "Duplex": "#22c55e", "Luxury": "#a855f7"}
    for seg_name, color in palette.items():
        sub = df[df["segment"].astype(str) == seg_name]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter3d(
                x=sub["area_sqft"].astype(float).tolist(),
                y=sub["house_age"].astype(float).tolist(),
                z=sub["selling_price"].astype(float).tolist(),
                mode="markers",
                name=seg_name,
                text=[f"{r.property_id} ({r.bhk} BHK, {r.facing})" for r in sub.itertuples(index=False)],
                marker=dict(size=6, color=color, opacity=0.85),
            )
        )

    fig.add_trace(
        go.Scatter3d(
            x=[float(area_sqft)],
            y=[float(age)],
            z=[float(current_price)],
            mode="markers+text",
            name="Selected Estimator House",
            text=[f"Selected ({bhk} BHK, {facing})"],
            textposition="top center",
            marker=dict(size=11, color="#f97316", symbol="diamond"),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        title="3D Property Explorer (With Selected House Highlighted)",
        scene=dict(
            xaxis_title="Area (sq ft)",
            yaxis_title="Age (yrs)",
            zaxis_title="Price (₹)",
        ),
        paper_bgcolor="#0b0f17",
        height=500,
        margin=dict(l=0, r=0, t=45, b=0),
    )
    return fig

CUSTOM_CSS = """
.hero-box {
    background: linear-gradient(135deg, #0f172a, #1d4ed8);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 28px;
    text-align: center;
    margin-bottom: 14px;
}
.hero-box h1, .hero-box p {
    color: #f8fafc !important;
    margin: 0;
}
.hero-box p {
    color: #cbd5e1 !important;
    margin-top: 8px;
    font-size: 15px;
}
.prop-card {
    background: #0f172a !important;
    border: 1px solid #334155 !important;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.35);
    height: 100%;
}
.prop-img {
    width: 100%;
    height: 260px;
    object-fit: contain;
    background: #020617 !important;
    padding: 6px;
    display: block;
}
.prop-body {
    padding: 16px;
}
.prop-badges {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 10px;
}
.prop-pill {
    background: #2563eb !important;
    color: #ffffff !important;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
}
.prop-pill-alt {
    background: #334155 !important;
    color: #f1f5f9 !important;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
}
.prop-status {
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
}
.prop-title {
    color: #f8fafc !important;
    font-size: 18px;
    margin: 4px 0 8px 0;
}
.prop-line {
    color: #cbd5e1 !important;
    font-size: 13.5px;
    line-height: 1.45;
    margin: 4px 0;
}
.prop-line strong {
    color: #f8fafc !important;
}
"""

FLAT_IMAGES = {
    # 1 BHK
    (1, "East"):  "https://images.unsplash.com/photo-1502672260266-1c1ef2d93688?w=900",
    (1, "North"): "https://images.unsplash.com/photo-1522708323590-d24dbb6b0267?w=900",
    (1, "West"):  "https://images.unsplash.com/photo-1505691938895-1758d7feb511?w=900",
    (1, "South"): "https://images.unsplash.com/photo-1493809842364-78817add7ffb?w=900",
    # 2 BHK
    (2, "East"):  "https://images.unsplash.com/photo-1600585154340-be6161a56a0c?w=900",
    (2, "North"): "https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?w=900",
    (2, "West"):  "https://images.unsplash.com/photo-1600566753376-12c8ab7fb75b?w=900",
    (2, "South"): "https://images.unsplash.com/photo-1600585154526-990dced4db0d?w=900",
    # 3 BHK
    (3, "East"):  "https://images.unsplash.com/photo-1600596542815-ffad4c1539a9?w=900",
    (3, "North"): "https://images.unsplash.com/photo-1600585152220-90363fe7e115?w=900",
    (3, "West"):  "https://images.unsplash.com/photo-1512917774080-9991f1c4c750?w=900",
    (3, "South"): "https://images.unsplash.com/photo-1600047509807-ba8f99d2cdde?w=900",
    # 4 BHK
    (4, "East"):  "https://images.unsplash.com/photo-1613490493576-7fde63acd811?w=900",
    (4, "North"): "https://images.unsplash.com/photo-1600566753190-17f0baa2a6c3?w=900",
    (4, "West"):  "https://images.unsplash.com/photo-1600607687644-c7171b42498f?w=900",
    (4, "South"): "https://images.unsplash.com/photo-1600573472592-401b489a3cdc?w=900",
}

def get_building_design_card(
    bhk: int,
    age: int,
    area_sqft: int,
    facing: str = "East",
    property_id: str | None = None,
    price_label: str | None = None,
) -> str:
    bhk = int(np.clip(bhk, 1, 4))
    age = int(np.clip(age, 0, 60))
    area_sqft = max(int(area_sqft), 300)
    facing = facing if facing in {"East", "North", "West", "South"} else "East"

    profiles = {
        1: (
            "Compact Smart Studio / 1 BHK",
            "Open Kitchen + Living • 1 Bedroom • 1 Bath • Utility Balcony",
        ),
        2: (
            "Modern Contemporary 2 BHK",
            "Spacious Hall • Modular Kitchen • 2 Bedrooms • 2 Baths • Balcony",
        ),
        3: (
            "Premium Duplex / 3 BHK Residence",
            "Foyer Entry • Living + Dining • 3 Bedrooms • Study/Pooja • 3 Baths • Parking",
        ),
        4: (
            "Luxury Independent Villa (4+ BHK)",
            "Double-Height Living • Home Office • 4+ En-suite Beds • Lawn • Terrace Lounge",
        ),
    }
    style, layout = profiles[bhk]
    img_url = FLAT_IMAGES[(bhk, facing)]
    fallback_url = FLAT_IMAGES[(bhk, "East")]

    if age <= 3:
        condition, bg, fg = "New / Move-in Ready", "#14532d", "#bbf7d0"
    elif age <= 10:
        condition, bg, fg = "Well-Maintained Resale", "#713f12", "#fef08a"
    else:
        condition, bg, fg = "Renovation Potential", "#7c2d12", "#fed7aa"

    per_bhk = area_sqft // bhk
    meta_parts = [p for p in [property_id, f"{facing} Facing", price_label] if p]
    meta_html = (
        f"<div style='color:#93c5fd; font-size:12px; font-weight:700; padding:10px 16px 0 16px;'>"
        + " • ".join(meta_parts)
        + "</div>"
    )

    return f"""
    <div class="prop-card">
        <img class="prop-img" src="{img_url}" onerror="this.onerror=null;this.src='{fallback_url}';" alt="{bhk} BHK {facing} Flat">
        {meta_html}
        <div class="prop-body">
            <div class="prop-badges">
                <span class="prop-pill">{bhk} BHK</span>
                <span class="prop-pill-alt">{facing} Facing</span>
                <span class="prop-status" style="background:{bg}; color:{fg};">{condition}</span>
            </div>
            <h3 class="prop-title">{style}</h3>
            <p class="prop-line"><strong>Layout:</strong> {layout}</p>
            <p class="prop-line"><strong>Space Density:</strong> ~{per_bhk} sq ft / BHK ({area_sqft:,} sq ft total)</p>
            <p class="prop-line"><strong>Property Age:</strong> {age} years</p>
        </div>
    </div>
    """

leads = []

def get_catalog_flat(bhk: int, facing: str):
    bhk = int(np.clip(bhk if bhk is not None else 3, 1, 4))
    facing = facing if facing in facing_map else "East"
    match = df[(df["bhk"] == bhk) & (df["facing"] == facing)]
    if match.empty:
        match = df[df["bhk"] == bhk]
    return match.iloc[0]

def sync_flat_profile(bhk, facing):
    row = get_catalog_flat(bhk, facing)
    return (
        int(row["house_age"]),
        int(row["price_per_sqft"]),
        int(row["area_sqft"]),
    )

def submit_inquiry(name, phone, email, note, consent):
    if not consent:
        return "Please confirm the privacy consent checkbox before submitting."
    if not (name or "").strip() or not (phone or "").strip():
        return "Please enter both **Full Name** and **Phone Number**."
    leads.append({
        "name": name.strip(),
        "phone": phone.strip(),
        "email": (email or "").strip(),
        "note": (note or "").strip(),
    })
    return f"Thank you, **{name.strip()}**! Inquiry #{len(leads)} has been recorded. We will contact you at **{phone.strip()}**."

default_row = df[df["property_id"] == "HOME-301"]
default_price = float(default_row["selling_price"].iloc[0]) if not default_row.empty else 8800000.0

estimator_state = {
    "property_id": "HOME-301",
    "bhk": 3,
    "facing": "East",
    "age": 2,
    "area_sqft": 1620,
    "price_sqft": 5100.0,
    "final_price": default_price,
}

def refresh_insights_plots(state_dict):
    s = state_dict if isinstance(state_dict, dict) else estimator_state
    future_fig = make_future_price_plotly(
        s.get("property_id", "HOME-301"),
        s.get("bhk", 3),
        s.get("facing", "East"),
        s.get("age", 2),
        s.get("area_sqft", 1620),
        s.get("final_price", default_price),
    )
    explorer_fig = make_explorer_3d_for_input(
        s.get("bhk", 3),
        s.get("facing", "East"),
        s.get("age", 2),
        s.get("area_sqft", 1620),
        s.get("final_price", default_price),
    )
    return future_fig, explorer_fig

def analyze_property(age, price_sqft, bhk, area_sqft, facing):
    try:
        age = int(np.clip(age if age is not None else 5, 0, 60))
        price_sqft = float(np.clip(price_sqft if price_sqft is not None else 4500, 500, 50000))
        bhk = int(np.clip(bhk if bhk is not None else 3, 1, 4))
        area_sqft = int(np.clip(area_sqft if area_sqft is not None else 1500, 300, 10000))
        facing = facing if facing in facing_map else "East"

        flat_row = get_catalog_flat(bhk, facing)
        demand_val = df["monthly_demand"].median()
        demand = int(demand_val) if pd.notna(demand_val) else 70

        inp = pd.DataFrame([[age, price_sqft, bhk, area_sqft, demand]], columns=FEATURES)
        base_price = float(np.exp(price_model.predict(inp)[0]))

        mult = facing_map.get(facing, 1.0)
        final_price = base_price * mult
        low_est, high_est = final_price * 0.95, final_price * 1.05
        segment = SEG_NAMES[int(seg_model.predict(inp)[0])]

        state_dict = {
            "property_id": str(flat_row["property_id"]),
            "bhk": bhk,
            "facing": facing,
            "age": age,
            "area_sqft": area_sqft,
            "price_sqft": price_sqft,
            "final_price": final_price,
        }
        estimator_state.update(state_dict)

        summary = f"""
### Matched Flat: **{flat_row['property_id']}** ({bhk} BHK • {facing} Facing)
### Estimated Selling Price: **₹{final_price:,.0f}** ({format_inr(final_price)})
* **Suggested Listing Range:** {format_inr(low_est)} – {format_inr(high_est)}
* **Market Tier:** {segment}
* **Facing Adjustment ({facing}):** {(mult - 1) * 100:+.0f}%
* **Effective Rate:** ₹{final_price / area_sqft:,.0f} / sq ft
"""
        card_html = get_building_design_card(
            bhk=bhk,
            age=age,
            area_sqft=area_sqft,
            facing=facing,
            property_id=str(flat_row["property_id"]),
            price_label=format_inr(final_price),
        )
        recs_df = recommend_similar_properties(bhk, age, area_sqft, price_sqft, top_k=4)
        future_fig, explorer_3d_fig = refresh_insights_plots(state_dict)
        return summary, card_html, recs_df, future_fig, explorer_3d_fig, state_dict
    except Exception as exc:
        err_msg = f"### Valuation Error\n`{type(exc).__name__}: {exc}`"
        future_fig, explorer_3d_fig = refresh_insights_plots(estimator_state)
        return err_msg, "", pd.DataFrame(), future_fig, explorer_3d_fig, estimator_state

def render_catalog_grid(bhk_filter="All", facing_filter="All"):
    view = df.copy()
    if bhk_filter != "All":
        view = view[view["bhk"] == int(bhk_filter)]
    if facing_filter != "All":
        view = view[view["facing"] == facing_filter]

    cards = [
        get_building_design_card(
            bhk=row.bhk,
            age=row.house_age,
            area_sqft=row.area_sqft,
            facing=row.facing,
            property_id=row.property_id,
            price_label=format_inr(row.selling_price),
        )
        for row in view.itertuples(index=False)
    ]

    if not cards:
        return "<p style='color:#cbd5e1;'>No houses match that filter.</p>"

    return (
        "<div style='display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)); gap:16px;'>"
        + "".join(cards)
        + "</div>"
    )


blocks_kwargs = {"title": "SmartHome Valuator & Property Showcase"}
if "css" in inspect.signature(gr.Blocks.__init__).parameters:
    blocks_kwargs["css"] = CUSTOM_CSS

with gr.Blocks(**blocks_kwargs) as app:
    est_state = gr.State(estimator_state.copy())

    gr.HTML(
        """
        <div class="hero-box">
            <h1>SmartHome Valuator &amp; Property Showcase</h1>
            <p>Browse all 16 catalog homes across 1–4 BHK and East, North, West, and South facings, estimate prices, and book visits.</p>
        </div>
        """
    )

    with gr.Tabs():
        with gr.Tab("Home"):
            gr.Markdown("## Featured 16-House Catalog (4 per BHK × 4 Facings)")
            with gr.Row():
                bhk_filter = gr.Dropdown(["All", "1", "2", "3", "4"], value="All", label="Filter by BHK")
                facing_filter = gr.Dropdown(["All", "East", "North", "West", "South"], value="All", label="Filter by Facing")
            catalog_html = gr.HTML(value=render_catalog_grid("All", "All"))

            bhk_filter.change(render_catalog_grid, [bhk_filter, facing_filter], catalog_html)
            facing_filter.change(render_catalog_grid, [bhk_filter, facing_filter], catalog_html)

        with gr.Tab("Price Estimator & Design Studio"):
            with gr.Row():
                with gr.Column(scale=1):
                    bhk_in = gr.Radio([1, 2, 3, 4], value=3, label="Number of BHK")
                    facing_in = gr.Dropdown(["East", "North", "West", "South"], value="East", label="House Facing")
                    age_in = gr.Slider(0, 40, value=2, step=1, label="Age of the House (Years)")
                    price_sqft_in = gr.Number(
                        value=5100, minimum=500, maximum=50000, step=50,
                        label="Present Market Price per Sq Ft (₹)",
                    )
                    area_in = gr.Slider(300, 5000, value=1620, step=50, label="Total Built-up Area (Sq Ft)")
                    calc_btn = gr.Button("Estimate Price & Match Design", variant="primary")

                with gr.Column(scale=1):
                    price_out = gr.Markdown()
                    design_out = gr.HTML()

            recs_out = gr.Dataframe(label="Similar Properties You May Like", interactive=False)

        with gr.Tab("Market Insights & 3D Explorer") as insights_tab:
            gr.Markdown("### Future Selling Price Prediction (Synced With Estimator Inputs)")
            future_price_plot = gr.Plot(
                value=make_future_price_plotly("HOME-301", 3, "East", 2, 1620, estimator_state["final_price"]),
                label="Future Price Trajectory",
            )

            gr.Markdown("### 2D Market Overview & Correlations")
            gr.Plot(value=make_market_overview_plot(), label="2D Market Overview")

            gr.Markdown("### 3D Property Explorer (With Selected House Highlighted)")
            explorer_3d_plot = gr.Plot(
                value=make_explorer_3d_for_input(3, "East", 2, 1620, estimator_state["final_price"]),
                label="3D Property Explorer",
            )

            refresh_btn = gr.Button("Refresh Charts From Estimator")

        with gr.Tab("Book a Visit / List Property"):
            gr.Markdown("### Connect With Us to Buy or Sell")
            with gr.Row():
                c_name = gr.Textbox(label="Full Name", placeholder="Enter your name")
                c_phone = gr.Textbox(label="Phone Number", placeholder="+91 98765 43210")
            c_email = gr.Textbox(label="Email Address", placeholder="you@example.com")
            c_note = gr.Textbox(label="Property Details / Message", lines=3, placeholder="Expected price, or preferred visit time...")
            c_consent = gr.Checkbox(value=True, label="I consent to storing my contact details for this property inquiry.")
            c_btn = gr.Button("Submit Inquiry", variant="primary")
            c_status = gr.Markdown()

            c_btn.click(
                fn=submit_inquiry,
                inputs=[c_name, c_phone, c_email, c_note, c_consent],
                outputs=c_status,
            )

    est_inputs = [age_in, price_sqft_in, bhk_in, area_in, facing_in]
    est_outputs = [price_out, design_out, recs_out, future_price_plot, explorer_3d_plot, est_state]

    app.load(fn=analyze_property, inputs=est_inputs, outputs=est_outputs)
    calc_btn.click(fn=analyze_property, inputs=est_inputs, outputs=est_outputs)

    for ctrl in (bhk_in, facing_in):
        ctrl.change(
            fn=sync_flat_profile,
            inputs=[bhk_in, facing_in],
            outputs=[age_in, price_sqft_in, area_in],
        ).then(
            fn=analyze_property,
            inputs=est_inputs,
            outputs=est_outputs,
        )

    refresh_btn.click(fn=refresh_insights_plots, inputs=[est_state], outputs=[future_price_plot, explorer_3d_plot])
    insights_tab.select(fn=refresh_insights_plots, inputs=[est_state], outputs=[future_price_plot, explorer_3d_plot])

launch_kwargs = {
    "server_name": "0.0.0.0",
    "server_port": int(os.environ.get("PORT", "7860")),
    "share": False,
}
if "css" in inspect.signature(app.launch).parameters and "css" not in blocks_kwargs:
    launch_kwargs["css"] = CUSTOM_CSS
app.launch(**launch_kwargs)