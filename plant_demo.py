"""
Plant Genotype Prediction Demo
Author: Aftab Sadaqat
Purpose: Demonstrate machine learning pipeline for fellowship application
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

print("=" * 50)
print("PLANT GENOTYPE PREDICTION DEMO")
print("=" * 50)

# Step 1: Create a small fake dataset (simulating 100 plant samples)
print("\n[Step 1] Creating simulated plant dataset...")

np.random.seed(42)  # For reproducible results

n_samples = 100
n_snps = 10

# Simulate SNP data (0, 1, or 2 for each SNP)
snp_data = np.random.choice([0, 1, 2], size=(n_samples, n_snps))

# Create column names: SNP1, SNP2, ..., SNP10
snp_columns = [f'SNP_{i}' for i in range(1, n_snps + 1)]

# Create a DataFrame
df = pd.DataFrame(snp_data, columns=snp_columns)

# Simulate a phenotype (e.g., yield in kg/plot)
# Make it partially dependent on the first 3 SNPs
phenotype = (2 * snp_data[:, 0] + 
             1.5 * snp_data[:, 1] + 
             1 * snp_data[:, 2] + 
             np.random.normal(0, 1, n_samples))

df['Yield_kg_per_plot'] = phenotype

print(f"   Created dataset with {n_samples} samples and {n_snps} SNP markers")
print(f"   Shape of data: {df.shape}")

# Step 2: Show first few rows
print("\n[Step 2] First 5 rows of the dataset:")
print(df.head())

# Step 3: Check for missing values
print("\n[Step 3] Checking for missing values:")
print(df.isnull().sum().sum(), "missing values found (good!)")

# Step 4: Prepare data for machine learning
print("\n[Step 4] Preparing data for training...")

X = df[snp_columns]  # Features: the SNP markers
y = df['Yield_kg_per_plot']  # Target: the yield

print(f"   Features shape: {X.shape}")
print(f"   Target shape: {y.shape}")

# Step 5: Split into training and testing sets
print("\n[Step 5] Splitting into training (80%) and testing (20%) sets...")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"   Training samples: {X_train.shape[0]}")
print(f"   Testing samples: {X_test.shape[0]}")

# Step 6: Train a Random Forest model
print("\n[Step 6] Training Random Forest model...")

model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

print("   Model training complete!")

# Step 7: Make predictions
print("\n[Step 7] Making predictions on test data...")

y_pred = model.predict(X_test)

# Step 8: Evaluate the model
print("\n[Step 8] Model evaluation results:")

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"   Mean Squared Error (MSE): {mse:.4f}")
print(f"   R-squared Score: {r2:.4f}")

# Step 9: Show feature importance
print("\n[Step 9] SNP importance scores (which SNPs matter most):")

importance_df = pd.DataFrame({
    'SNP': snp_columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print(importance_df)

# Step 10: Save results
print("\n[Step 10] Saving results to CSV file...")

results_df = pd.DataFrame({
    'Actual_Yield': y_test,
    'Predicted_Yield': y_pred,
    'Difference': y_test - y_pred
})
results_df.to_csv('prediction_results.csv', index=False)

print("   Results saved to 'prediction_results.csv'")

print("\n" + "=" * 50)
print("DEMO COMPLETE!")
print("=" * 50)
print("\nWhat this demo shows:")
print("✓ Loading and creating plant-like data")
print("✓ Training a Random Forest model")
print("✓ Evaluating prediction accuracy")
print("✓ Saving results")
print("\nFor a real fellowship project, I would replace the")
print("simulated data with real plant SNP data from public databases.")