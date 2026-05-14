import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats

import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('data/heart.csv')

print(df.head())

print(df.shape)

print(df.info())

print(df.describe())

sns.set(style="whitegrid")

plt.figure(figsize=(6,4))
sns.countplot(x='target', data=df)
plt.title('Heart Disease Distribution')
plt.savefig('images/target_distribution.png')
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['age'], kde=True)
plt.title('Age Distribution')
plt.savefig('images/age_distribution.png')
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x=df['chol'])
plt.title('Cholesterol Boxplot')
plt.savefig('images/cholesterol_boxplot.png')
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x='target', y='age', data=df)
plt.title('Age vs Heart Disease')
plt.savefig('images/age_vs_target.png')
plt.show()

corr = df.corr()

plt.figure(figsize=(12,8))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.savefig('images/correlation_matrix.png')
plt.show()

pair_data = df[['age','chol','trestbps','thalach','target']]

sns.pairplot(pair_data, hue='target')
plt.savefig('images/pairplot.png')
plt.show()

print(corr['target'].sort_values(ascending=False))

disease = df[df['target'] == 1]['chol']
no_disease = df[df['target'] == 0]['chol']

t_stat, p_value = stats.ttest_ind(disease, no_disease)

print("T-Test:", t_stat)
print("P-Value:", p_value)

print("Project Completed Successfully")