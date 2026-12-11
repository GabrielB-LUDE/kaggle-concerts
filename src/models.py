from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0

# LightGBM hyper-parameters.
LGB_PARAMS = dict(
    n_estimators=600,        # Number of successive boosting trees.
    learning_rate=0.03,      # How much each new tree contributes (small = slower but more robust).
    num_leaves=31,           # Maximum number of leaves per tree.
    min_child_samples=40,    # Minimum observations per leaf (limits overfitting).
    subsample=0.8,           # Randomly select 80% of rows for each tree...
    subsample_freq=1,        # ...re-drawn at every iteration.
    colsample_bytree=0.7,    # Randomly select 70% of features per tree.
    reg_lambda=1.0,          # L2 regularisation of the leaf values.
    verbose=-1,              # No training logs.
    random_state=SEED,       # Reproducible results.
)


def _one_hot():
    """Categorical columns: missing -> "NA", then one binary column per category.
    handle_unknown="ignore": a category unseen in training becomes all zeros."""
    return make_pipeline(SimpleImputer(strategy="constant", fill_value="NA"),
                         OneHotEncoder(handle_unknown="ignore"))


def build_logistic_regression(nums, cats):
    """Logistic Regression:
    numerical columns -> median imputation + missing indicators + standardisation;
    categorical columns -> one-hot encoding."""
    preprocessing = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), nums),
        (_one_hot(), cats))
    # C=0.5: moderate L2 regularisation. max_iter: enough iterations to converge.
    return make_pipeline(preprocessing, LogisticRegression(C=0.5, max_iter=3000))


def build_random_forest(nums, cats):
    """Random Forest: missing numerical values encoded as -999
    (a tree can isolate this value, so "missing" stays a separate case)."""
    preprocessing = make_column_transformer(
        (SimpleImputer(strategy="constant", fill_value=-999), nums),
        (_one_hot(), cats))
    rf = RandomForestClassifier(
        n_estimators=300,        # Number of decision trees.
        min_samples_leaf=5,      # Minimum number of observations in a leaf.
        max_features=0.3,        # 30% of the features considered at each split.
        n_jobs=-1,               # Use all available CPU cores.
        random_state=SEED)
    return make_pipeline(preprocessing, rf)


def build_lightgbm(params=None):
    """LightGBM: no preprocessing needed, it handles NaN and 'category' columns natively."""
    import lightgbm as lgb
    return lgb.LGBMClassifier(**(params or LGB_PARAMS))
