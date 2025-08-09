# global_health_spending_eda.py
# Project: Global Health Spending Analysis
# Description: EDA using reshaped WHO-style health spending data

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.stats import zscore
import plotly.express as px

# --------------------------------------------------
# 1. Load and Reshape WHO-style Wide Format CSV
# --------------------------------------------------

df = pd.read_csv('healthexpend.csv')

# Rename first column to 'Country'
df.rename(columns={df.columns[0]: 'Country'}, inplace=True)

# Melt year columns (X1995, X1996...) to long format
df = df.melt(id_vars=['Country'], var_name='Year', value_name='Health_Expenditure_Per_Capita')

# Clean 'Year' and convert to int
df['Year'] = df['Year'].str.replace('X', '', regex=False).astype(int)

# Drop rows with no spending data
df = df.dropna(subset=['Health_Expenditure_Per_Capita'])

# Print snapshot
print("Initial Cleaned Data Snapshot:")
print(df.head())

# --------------------------------------------------
# 2. Time-Series Analysis
# --------------------------------------------------
plt.figure(figsize=(12,6))
time_series = df.groupby("Year")["Health_Expenditure_Per_Capita"].mean()
plt.plot(time_series, marker='o', color='darkblue')
plt.title("Average Global Health Spending Per Capita Over Time")
plt.xlabel("Year")
plt.ylabel("Avg Health Expenditure Per Capita (USD)")
plt.grid(True)
plt.tight_layout()
plt.savefig("time_series_trend.png")
plt.close()

# --------------------------------------------------
# 3. Correlation Heatmap (Simulated GDP & Life Expectancy for example)
# --------------------------------------------------
# Add dummy GDP and Life Expectancy if missing (for demo)
np.random.seed(42)
df['GDP_Per_Capita'] = np.random.normal(10000, 5000, len(df))
df['Life_Expectancy'] = np.random.normal(70, 10, len(df))

plt.figure(figsize=(10,8))
corr = df[['Health_Expenditure_Per_Capita','GDP_Per_Capita','Life_Expectancy']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.close()

# --------------------------------------------------
# 4. Geospatial Visualization (requires country code, here we simulate)
# --------------------------------------------------
# Simulate Country_Code (use ISO codes in real data)
df['Country_Code'] = df['Country'].str.slice(0,3).str.upper()

# Use latest year
latest_year = df['Year'].max()
df_latest = df[df['Year'] == latest_year]

fig = px.choropleth(
    df_latest,
    locations="Country_Code",
    color="Health_Expenditure_Per_Capita",
    hover_name="Country",
    color_continuous_scale="Viridis",
    title=f"Health Spending Per Capita by Country ({latest_year})"
)
fig.write_html("health_spending_map.html")

# --------------------------------------------------
# 5. Outlier Detection
# --------------------------------------------------
df['Z_Score'] = zscore(df['Health_Expenditure_Per_Capita'])
outliers = df[np.abs(df['Z_Score']) > 3]
print("\nOutliers Detected:")
print(outliers[['Country', 'Year', 'Health_Expenditure_Per_Capita', 'Z_Score']])

# --------------------------------------------------
# 6. Histogram, Boxplot, KDE
# --------------------------------------------------
plt.figure(figsize=(10,6))
sns.histplot(df['Health_Expenditure_Per_Capita'], kde=True, color='green')
plt.title("Distribution of Health Expenditure Per Capita")
plt.tight_layout()
plt.savefig("histogram_kde.png")
plt.close()

# Boxplot by top 10 countries (most data points)
top_countries = df['Country'].value_counts().head(10).index
df_top = df[df['Country'].isin(top_countries)]

plt.figure(figsize=(12,6))
sns.boxplot(x='Country', y='Health_Expenditure_Per_Capita', data=df_top)
plt.xticks(rotation=45)
plt.title("Spending Distribution by Country (Top 10)")
plt.tight_layout()
plt.savefig("boxplot_country.png")
plt.close()

# --------------------------------------------------
# 7. PCA & KMeans Clustering
# --------------------------------------------------
features = ['Health_Expenditure_Per_Capita','GDP_Per_Capita','Life_Expectancy']
X_scaled = StandardScaler().fit_transform(df[features])

pca = PCA(n_components=2)
components = pca.fit_transform(X_scaled)

kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(components)

df['PC1'] = components[:,0]
df['PC2'] = components[:,1]
df['Cluster'] = clusters

plt.figure(figsize=(10,6))
sns.scatterplot(x='PC1', y='PC2', hue='Cluster', data=df, palette='tab10')
plt.title("PCA Clustering of Countries Based on Health Spending Patterns")
plt.tight_layout()
plt.savefig("pca_clusters.png")
plt.close()

# --------------------------------------------------
# 8. Summary Output
# --------------------------------------------------
print("\n✅ EDA Completed Successfully.")
print("📊 Generated plots:")
print("- time_series_trend.png")
print("- correlation_heatmap.png")
print("- health_spending_map.html (interactive map)")
print("- histogram_kde.png")
print("- boxplot_country.png")
print("- pca_clusters.png")
