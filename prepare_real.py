import pandas as pd
df = pd.read_csv("fraudTrain.csv", usecols=["trans_date_trans_time", "cc_num", "amt", "is_fraud"])
df = df.rename(columns={"trans_date_trans_time": "timestamp", "cc_num": "user_id", "amt": "amount"})
cards = df.user_id.drop_duplicates().sample(200, random_state=1)   # 200 cards keeps the app fast
df = df[df.user_id.isin(cards)]
df[["user_id", "timestamp", "amount"]].to_csv("real_sample.csv", index=False)
fraud = df[df.is_fraud == 1].groupby("user_id").timestamp.min().reset_index()
fraud.columns = ["user_id", "first_fraud"]
fraud.to_csv("fraud_events.csv", index=False)
print(len(df), "rows;", len(fraud), "cards with fraud")