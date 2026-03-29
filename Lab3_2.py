import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#Q1:  Write a python program to demonstrate data processing by handling the missing values, encoding
# the categorical values and do feature normalization.
df1=pd.read_csv("C:/Users/KIIT0001/Downloads/dataset_spotify/spotify_data clean.csv")
df2=pd.read_csv("C:/Users/KIIT0001/Downloads/dataset_spotify/track_data_final.csv")

df=df1

print("\nMissing values before handling:")
print(df.isnull().sum())
numeric_cols=df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if df[col].isnull().sum()>0:
        df[col].fillna(df[col].mean(), inplace=True)
categorical_cols=df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if df[col].isnull().sum()>0:
        df[col].fillna(df[col].mode()[0], inplace=True)
print("\nMissing values after handling:")
print(df.isnull().sum())

print("\nEncoding categorical columns...")
for col in categorical_cols:
    # Simple label encoding using pandas factorize
    df[col + '_encoded']=pd.factorize(df[col])[0]
    print(f"{col} encoded to {col}_encoded")
print(df.head())

#Min-Max normalization
print("\nNormalizing numeric features...")
for col in numeric_cols:
    min_val=df[col].min()
    max_val=df[col].max()
    if max_val!=min_val:
        df[col+'_normalized']=(df[col]-min_val)/(max_val-min_val)
        print(f"{col} normalized to {col}_normalized")


#Q2: Plot the distribution of the feature using matplotlib.pyplot.hist()
fig,axes=plt.subplots(2, 2, figsize=(12,8))
fig.suptitle('Distribution of Numeric Features')
for idx,col in enumerate(numeric_cols[:4]):
    row=idx//2
    col_idx=idx%2 #(0,0),(0,1),(1,0),(1,1)
    axes[row,col_idx].hist(df[col].dropna(),bins=50,edgecolor='black')
    axes[row,col_idx].set_title(f'Distribution of {col}')
    axes[row,col_idx].set_xlabel(col)
    axes[row,col_idx].set_ylabel('Frequency')
plt.tight_layout()
plt.show()

#Q3. Create a sub-table which contains only numeric column, that is by extracting multiple columns and store
# it a variable. Then do correlation analysis by using .corr() function over it and then project the
# correlation matrix via heatmap function in seaborn library as mentioned in the reference code.
numeric_df=df[numeric_cols]
print("\nNumeric sub-table shape:", numeric_df.shape)
print("Numeric columns:", list(numeric_df.columns))
correlation_matrix=numeric_df.corr()
print("\nCorrelation Matrix:")
print(correlation_matrix)
plt.figure(figsize=(10,8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f', square=True, linewidths=1)
plt.title('Correlation Matrix Heatmap')
plt.tight_layout()
plt.show()