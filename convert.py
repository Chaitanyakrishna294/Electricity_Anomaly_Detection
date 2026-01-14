import pandas as pd
df=pd.read_csv("household_power_consumption.txt",sep=";",low_memory=False)
df.to_csv("power_consumption.csv",index=False)
print("CSV created")