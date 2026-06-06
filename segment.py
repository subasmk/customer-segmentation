
## segment.py (complete script)
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Sample data (replace with your actual customer data)
df = pd.DataFrame({
    'age': [25, 34, 45, 23, 54, 32, 43, 29, 38, 48],
    'annual_income': [30000, 50000, 70000, 28000, 90000, 48000, 65000, 35000, 52000, 80000],
    'spending_score': [40, 65, 75, 35, 95, 60, 70, 50, 68, 85]
})

# Scale & cluster
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)
kmeans = KMeans(n_clusters=3, random_state=42)
df['Segment'] = kmeans.fit_predict(X_scaled)

# Visualize
plt.scatter(df['annual_income'], df['spending_score'], c=df['Segment'], cmap='viridis')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segments')
plt.savefig('clusters.png')
print(df)
print("\nSegments saved to clusters.png")
