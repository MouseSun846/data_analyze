import pandas as pd 
import os 
# Construct the file path 
file_path = os.path.join(r"D:\Code\mcp\data_analyze\data", "零售业测试分表.xlsx") 
# Read the data from the specified sheet 
df = pd.read_excel(file_path, sheet_name='行业') 
# Filter the data for '五金零售' industry type 
filtered_df = df[df['行业类型'] == '五金零售'] 
# Count the number of unique '单位详细名称' 
count = filtered_df['单位详细名称'].nunique() 
# Print the result 
print(f"Number of unique 单位详细名称 for 五金零售: {count}") 