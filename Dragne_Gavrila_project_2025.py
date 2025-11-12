# -*- coding: utf-8 -*-
"""
Created on Sun Nov  9 18:21:14 2025

@author: n
"""

# Relation between GDP per capita and Life Expectancy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
import os

print("Current directory:", os.getcwd())
os.chdir("C:/Users/n/Desktop")
print("Updated directory:", os.getcwd())

# Load the dataset
df = pd.read_excel("Life Expectancy vs GDP per Capita 2023.xlsx")
print(df.head())

# Rename columns for simplicity
df.rename(columns={
    "Life expectancy - Sex: all - Age: 0 - Variant: estimates": "Life_Expectancy",
    "GDP per capita, PPP (constant 2021 international $)": "GDP_per_Capita",
    "World regions according to OWID": "Region"
}, inplace=True)

# Convert to numeric and drop missing values
df["Life_Expectancy"] = pd.to_numeric(df["Life_Expectancy"], errors="coerce")
df["GDP_per_Capita"] = pd.to_numeric(df["GDP_per_Capita"], errors="coerce")
df.dropna(subset=["Life_Expectancy", "GDP_per_Capita"], inplace=True)

# Check correlation
print("Correlation between GDP per Capita and Life Expectancy:")
print(df[["GDP_per_Capita", "Life_Expectancy"]].corr())

# Mean by region
if "Region" in df.columns:
    print("Average Life Expectancy by Region:")
    print(df.groupby("Region")["Life_Expectancy"].mean().round(1))

# Linear regression model
X = df[["GDP_per_Capita"]]
y = df["Life_Expectancy"]

X = sm.add_constant(X)
model = sm.OLS(y, X).fit()

print("Regression results:")
print(model.summary())

# Plot regression line
fig, ax = plt.subplots()
sm.graphics.plot_fit(model, 1, ax=ax)
ax.set_xlabel("GDP per Capita")
ax.set_ylabel("Life Expectancy")
ax.set_title("Relation between GDP per Capita and Life Expectancy")
plt.show()

# Residual analysis
y_pred = model.predict(X)
residuals = y - y_pred

plt.scatter(y_pred, residuals)
plt.axhline(0, color='red')
plt.xlabel("Predicted values")
plt.ylabel("Residuals")
plt.title("Residuals plot")
plt.show()

plt.hist(residuals, bins=15, edgecolor='black')
plt.title("Residuals distribution")
plt.show()

# Normality test
stat, p = stats.shapiro(residuals)
print(f"Shapiro-Wilk test: stat={stat:.3f}, p-value={p:.3f}")

# Model metrics
print("Adjusted R-squared:", round(model.rsquared_adj, 3))
print("F-test p-value:", round(model.f_pvalue, 4))

# Scatter plot of raw data
plt.figure(figsize=(8,6))
plt.scatter(df["GDP_per_Capita"], df["Life_Expectancy"], alpha=0.7, color='teal')
plt.xlabel("GDP per Capita (PPP, constant 2021 $)")
plt.ylabel("Life Expectancy (years)")
plt.title("Scatter Plot: GDP per Capita vs Life Expectancy (2023)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Boxplot of Life Expectancy by Region
if "Region" in df.columns:
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df, x="Region", y="Life_Expectancy", palette="coolwarm")
    plt.title("Life Expectancy by Region (2023)")
    plt.xlabel("Region")
    plt.ylabel("Life Expectancy (years)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()

