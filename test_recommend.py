import pandas as pd
from recommend import recommend
def test_unseen_only():
    ratings=pd.DataFrame([(1,1,1),(1,2,2),(1,3,3),(2,1,1),(2,2,2),(2,3,3),(2,4,5)],columns=["user","movie","rating"])
    for metric in ("cosine","pearson"):
        result=recommend(ratings,1,metric)
        assert list(result.index)==[4]
        assert abs(result.iloc[0]-5)<1e-8
