import pandas as pd
df = pd.read_csv("fraudTrain.csv", usecols=["trans_date_trans_time", "cc_num", "amt", "is_fraud"])
df = df.rename(columns={"trans_date_trans_time": "timestamp", "cc_num": "user_id", "amt": "amount"})
fraud_cards = pd.Series(df[df.is_fraud == 1].user_id.unique())
other_cards = pd.Series(df[~df.user_id.isin(fraud_cards)].user_id.unique())
n_other = min(100, len(other_cards))
keep = pd.concat([fraud_cards.sample(100, random_state=1), other_cards.sample(n_other, random_state=1)])
d = df[df.user_id.isin(keep)]
d[["user_id", "timestamp", "amount"]].to_csv("real_sample.csv", index=False)
fe = d[d.is_fraud == 1].groupby("user_id").timestamp.min().reset_index()
fe.columns = ["user_id", "first_fraud"]
fe.to_csv("fraud_events.csv", index=False)
print(len(d), "rows;", len(fe), "fraud cards;", n_other, "non-fraud cards")