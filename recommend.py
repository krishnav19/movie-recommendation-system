import argparse
import numpy as np
import pandas as pd

def recommend(train, user, metric="cosine", k=10):
    matrix = train.pivot_table(index="user",columns="movie",values="rating")
    if user not in matrix.index:
        raise ValueError("Unknown user")
    target = matrix.loc[user]
    similarities = {}
    for other,row in matrix.iterrows():
        if other == user:
            continue
        mask = target.notna() & row.notna()
        if mask.sum() < 3:
            continue
        a,b = target[mask].to_numpy(),row[mask].to_numpy()
        if metric == "pearson":
            a,b = a-a.mean(),b-b.mean()
        denom = np.linalg.norm(a)*np.linalg.norm(b)
        if denom:
            similarities[other] = max(0,float(a@b/denom))
    weights = pd.Series(similarities,dtype=float).reindex(matrix.index).fillna(0)
    scores = matrix.fillna(0).mul(weights,axis=0).sum()/matrix.notna().mul(weights,axis=0).sum().replace(0,np.nan)
    return scores[target.isna()].dropna().nlargest(k)

def benchmark(ratings):
    test = ratings.sample(frac=.1,random_state=42)
    train = ratings.drop(test.index)
    for metric in ("cosine","pearson"):
        errors=[]
        for user,group in test.groupby("user"):
            if user not in set(train.user):
                continue
            predictions=recommend(train,user,metric,k=100000)
            for row in group.itertuples():
                if row.movie in predictions:
                    errors.append(abs(row.rating-predictions[row.movie]))
        print(metric, "MAE", np.mean(errors) if errors else None, "coverage", len(errors)/len(test))

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("ratings")
    p.add_argument("--user",type=int,default=1)
    p.add_argument("--benchmark",action="store_true")
    args=p.parse_args()
    ratings=pd.read_csv(args.ratings,sep="\t",names=["user","movie","rating","timestamp"])
    if args.benchmark:
        benchmark(ratings)
    else:
        print(recommend(ratings,args.user))
