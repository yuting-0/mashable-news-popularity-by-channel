# Do the Drivers of Online News Popularity Differ by Topic Channel?

Course project for Applied Machine Learning for Business Analytics.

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
  intercepts, and separately within each channel
- Predictors: weekend publishing, images, videos, global and title
  subjectivity; controls for log word count, title length, and links

## Key findings
- Weekend publishing is associated with more shares in all six channels,
  most strongly in Business and Entertainment
- Images, videos, and subjectivity show different relationships by channel
- The models explain a small share of the variation (R² of 0.03 to 0.07
  within channels), and results are associations, not causal effects

## Files
- `scripts/summary_stats.py`: cleaning and descriptive statistics
- `scripts/models.py`: regression models
- `report/`: final report 

## Authors
Yuting Wu & Nicole Ng
