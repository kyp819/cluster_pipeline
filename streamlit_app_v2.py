import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

# --------------------- #
#   Page Setup
# --------------------- #
st.set_page_config(page_title="ClustEcon Final Dashboard", layout="wide")
st.title("🌐 ClustEcon: Global Economic Intelligence Dashboard")

# --------------------- #
#   Load from S3
# --------------------- #
s3_url = "https://group-economic-data.s3.ca-central-1.amazonaws.com/outputs/clusters.csv"

try:
    df = pd.read_csv(s3_url)
except:
    st.error("CSV not found or URL unreachable.")
    st.stop()

df["cluster"] = df["cluster"].astype(str)
numeric_cols = ["GDP_Growth_avg", "Inflation_avg", "Trade_avg", "Population_avg", "Unemployment_avg"]

# --------------------- #
#   Sidebar Filters
# --------------------- #
st.sidebar.header("🔍 Filter")
selected_cluster = st.sidebar.selectbox("Select Cluster", sorted(df["cluster"].unique()))
search = st.sidebar.text_input("Search Country")

filtered_df = df[df["cluster"] == selected_cluster]
if search:
    filtered_df = filtered_df[filtered_df["Country"].str.contains(search, case=False)]

# --------------------- #
#   KPIs
# --------------------- #
col1, col2, col3 = st.columns(3)
col1.metric("Countries in Cluster", len(filtered_df))
col2.metric("Avg GDP Growth", f"{filtered_df['GDP_Growth_avg'].mean():.2f}%")
col3.metric("Avg Inflation", f"{filtered_df['Inflation_avg'].mean():.2f}%")

# --------------------- #
#   Cluster Table
# --------------------- #
st.subheader(f"📄 Countries in Cluster {selected_cluster}")
st.dataframe(filtered_df.reset_index(drop=True), use_container_width=True)

# --------------------- #
#   Cluster Summary
# --------------------- #
cluster_summary = df.groupby("cluster").mean(numeric_only=True).round(2)

# 📡 Radar Chart
# Scale numeric columns before grouping
scaler = MinMaxScaler()
scaled_values = scaler.fit_transform(df[numeric_cols])
scaled_df = pd.DataFrame(scaled_values, columns=numeric_cols)
scaled_df["cluster"] = df["cluster"]

# Group by cluster with scaled data
cluster_summary_scaled = scaled_df.groupby("cluster").mean()

# 📡 Radar Chart with scaled data
st.subheader("📡 Cluster Indicator Comparison (Radar)")
bright_colors = ["#FF5733","#33FF57", "#3357FF","#F333FF","#FFD133","#33FFF3"]
radar_fig = go.Figure()
for idx, i in enumerate(cluster_summary_scaled.index):
    radar_fig.add_trace(go.Scatterpolar(
        r=cluster_summary_scaled.loc[i].values,
        theta=numeric_cols,
        fill='toself',
        name=f"Cluster {i}",
        line=dict(color=bright_colors[idx % len(bright_colors)], width=2),
        fillcolor=bright_colors[idx % len(bright_colors)],
        opacity=0.4
    ))

radar_fig.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[-3, 3])),  # Adjust range for scaled data
    title="Economic Averages Comparison by Cluster (Scaled Data)",
    legend_title="Cluster Group",
)
st.plotly_chart(radar_fig, use_container_width=True)

# 🚀 Top 10 GDP Growth
st.subheader("🚀 Top 10 Countries by GDP Growth")
top_gdp = df.sort_values("GDP_Growth_avg", ascending=False).head(10)
fig_top_gdp = px.bar(
    top_gdp, x="Country", y="GDP_Growth_avg", color="cluster",
    title="🚀 Top 10 Countries by Avg GDP Growth (2015–2024)",
    labels={"GDP_Growth_avg": "GDP Growth (%)", "cluster": "Cluster"},
    hover_data=["Inflation_avg", "Trade_avg", "Unemployment_avg"]
)
st.plotly_chart(fig_top_gdp, use_container_width=True)

# 🌍 Bubble Chart
st.subheader("🌍 Population vs GDP vs Inflation (Bubble Chart)")
bubble_pop = px.scatter(
    df, x="GDP_Growth_avg", y="Inflation_avg", size="Population_avg", color="cluster",
    hover_name="Country",
    title="🌍 Bubble Chart: GDP Growth vs Inflation vs Population",
)
st.plotly_chart(bubble_pop, use_container_width=True)

# 🌡️ Heatmap
st.subheader("🌡️ Country Heatmap of Economic Indicators")
heat_data = df.set_index("Country")[numeric_cols]
heat_fig = go.Figure(data=go.Heatmap(
    z=heat_data.values,
    x=numeric_cols,
    y=heat_data.index,
    colorscale='Viridis',
    colorbar=dict(title="Value")
))
heat_fig.update_layout(
    xaxis_title="Indicators",
    yaxis_title="Countries",
    title="Heatmap of Country-wise Economic Indicators"
)
st.plotly_chart(heat_fig, use_container_width=True)

heat_data_scaled = heat_data.copy()

# 🌡️ Heatmap
st.subheader("🌡️ Country Heatmap of Economic Indicators (Scaled)")
heat_data = scaled_df.drop(columns=["cluster"])  # Only numeric cols
heat_fig = go.Figure(data=go.Heatmap(
    z=heat_data.values,      # Now works because it's a DataFrame
    x=heat_data.columns,     # Indicator names
    y=heat_data.index,       # Country names
    colorscale='Viridis',
    colorbar=dict(title="Scaled Value")
))
heat_fig.update_layout(
    xaxis_title="Indicators",
    yaxis_title="Countries",
    title="Heatmap of Country-wise Economic Indicators (Scaled)"
)
st.plotly_chart(heat_fig, use_container_width=True)


# 📈 Correlation Matrix
st.subheader("📈 Correlation Matrix of Key Indicators")

corr = df[numeric_cols[:-1]].corr()

# Adjust the size (e.g., 10x8 inches)
fig_corr, ax = plt.subplots(figsize=(3,2))
sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax, annot_kws={"size": 4})
# Reduce axis label font size
ax.tick_params(axis='x', labelsize=4)
ax.tick_params(axis='y', labelsize=4)
# Reduce legend (colorbar) font size
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=4)       # Tick font
cbar.set_label("Correlation", fontsize=4)  # Label font
st.pyplot(fig_corr)

# 📉 GDP vs Trade Scatter
st.subheader("📉 GDP Growth vs Trade %")
scatter_trend = px.scatter(
    df, x="GDP_Growth_avg", y="Trade_avg", color="cluster",
    hover_name="Country",
    title="📉 GDP Growth vs Trade (%) by Country"
)
st.plotly_chart(scatter_trend, use_container_width=True)

# 📦 Inflation Boxplot
st.subheader("📦 Inflation Distribution by Cluster")
box_inf = px.box(
    df, x="cluster", y="Inflation_avg", color="cluster",
    title="📦 Inflation Spread per Cluster"
)
st.plotly_chart(box_inf, use_container_width=True)

# 🌐 3D Scatter
st.subheader("🌐 3D View: GDP, Inflation, Unemployment")
scatter_3d = px.scatter_3d(
    df, x="GDP_Growth_avg", y="Inflation_avg", z="Unemployment_avg",
    color="cluster", size="Population_avg", hover_name="Country",
    title="🌐 3D Economic Clusters Overview"
)
st.plotly_chart(scatter_3d, use_container_width=True)

# 📊 Stacked Bar Chart
st.subheader("📊 Cluster-wise Stacked Indicators")
stacked_fig = go.Figure()
for col in ["GDP_Growth_avg", "Inflation_avg", "Trade_avg"]:
    stacked_fig.add_trace(go.Bar(name=col, x=cluster_summary.index, y=cluster_summary[col]))
stacked_fig.update_layout(
    barmode='stack',
    title="📊 Stacked Chart: GDP, Inflation, Trade Averages by Cluster",
    xaxis_title="Cluster",
    yaxis_title="Value"
)
st.plotly_chart(stacked_fig, use_container_width=True)

# 📥 Download
st.subheader("📥 Download Section")
st.download_button("⬇️ Download Filtered Cluster CSV", filtered_df.to_csv(index=False), file_name="filtered_cluster.csv")
st.download_button("⬇️ Download Cluster Summary CSV", cluster_summary.to_csv(), file_name="cluster_summary.csv")

# Footer
st.markdown("---")
st.caption("🧠 ClustEcon Dashboard | Built by Kirtan using Streamlit, Plotly, Seaborn")
