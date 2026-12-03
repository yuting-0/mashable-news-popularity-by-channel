# Mashable Online News Popularity: Do the Drivers of Shares Differ by Topic Channel?

Analysis of 33,500+ Mashable articles examining whether weekend publishing,
images, videos, and subjectivity relate to social shares differently across
topic channels. Course project for Applied Machine Learning for Business
Analytics.

## Question
Do the factors associated with the number of shares of Mashable articles
differ across topic channels (business, entertainment, lifestyle, social
media, tech, world)?

## Data
UCI Online News Popularity dataset: 39,644 Mashable articles from
2013 to 2014. Download it from the UCI Machine Learning Repository and
place `OnlineNewsPopularity.csv` in the project folder.

## Method
- Cleaning: removed one article with an impossible value
  (n_unique_tokens > 1); kept articles in one of six channels (33,509)
- Outcome: ln(shares + 1)
- Models: linear regression with no channel terms, with channel
  intercepts, and separately within each channel (robust HC3 standard errors)
- Predictors: weekend publishing, images, videos, global and title
  subjectivity; controls for log word count, title length, and links
- Evaluation: 80/20 train/test split (stratified by channel), reporting
  test-set R² and RMSE
- Channel differences: joint F-test of channel interactions and a
  coefficient plot with 95% confidence intervals
- Robustness: time controls (year, month, article age) and trimmed outliers

## Key findings
- Weekend publishing is associated with more shares in all six channels,
  most strongly in Business and Entertainment
- Images, videos, and subjectivity show different relationships by channel,
  and the F-test rejects equal effects across channels (p < 0.001)
- The models explain a small share of the variation (in-sample R² of
  0.03 to 0.07 within channels; test-set R² of 4% to 9%), and results are
  associations, not causal effects

## Files
- `scripts/summary_stats.py`: cleaning and descriptive statistics
- `scripts/models.py`: regression models, train/test evaluation, F-test,
  and coefficient plot
- `report/Final_Report.pdf`: final report

To reproduce the results, run the scripts from the project root, for
example `python scripts/models.py`.

## Authors
Yuting Wu & Nicole Ng
