# Package containing all the steps of the concert purchase prediction pipeline:
# - data_loading:       read the CSV / JSON files, flatten the JSON into one row per track
# - music_features:     listening features (user, user x concert artist, user x concert genres)
# - recency_features:   how recently users listened, recency-weighted artist score
# - csv_features:       price, geography, timing, travel search and stated-genre features
# - behaviour_features: user context across the 5 offers, rank of the artist for the user
# - preprocessing:      columns to drop / categorical columns, model inputs
# - models:             Logistic Regression, Random Forest and LightGBM
# - evaluation:         grouped cross-validation, F1 threshold, result plots
# - eda:                exploration plots
# - pipeline:           full feature engineering in one call + Kaggle submission
