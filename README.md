[![CI](https://github.com/krishnav19/movie-recommendation-system/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnav19/movie-recommendation-system/actions)

# Movie recommendation system
Download MovieLens 100K from https://grouplens.org/datasets/movielens/100k/ and extract it. Run pip install -r requirements.txt, then python recommend.py ml-100k/u.data --user 1. Use --benchmark to compare cosine and Pearson on held-out ratings with MAE and coverage. Results are not yet measured. Recommendations return movie IDs. AI-assisted implementation pending review.

## Tests
See GitHub Actions for actual test results. Real-data metrics remain unverified where applicable.
