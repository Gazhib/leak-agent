"""Recognized preprocessing operations and split APIs."""

import ast


SPLIT_NAMES = {"train_test_split", "random_split"}
VALIDATION_FUNCTIONS = {"cross_val_predict", "cross_val_score", "cross_validate"}
CROSS_VALIDATORS = {
    "GroupKFold", "GroupShuffleSplit", "KFold", "ShuffleSplit", "StratifiedGroupKFold",
    "StratifiedKFold", "StratifiedShuffleSplit", "TimeSeriesSplit",
}
IMPUTATION = "imputation_before_split"
NORMALIZATION = "normalization_before_split"
AUGMENTATION = "augmentation_before_split"
ESTIMATORS = {
    "SimpleImputer": IMPUTATION,
    "KNNImputer": IMPUTATION,
    "IterativeImputer": IMPUTATION,
    "StandardScaler": NORMALIZATION,
    "MinMaxScaler": NORMALIZATION,
    "RobustScaler": NORMALIZATION,
    "MaxAbsScaler": NORMALIZATION,
    "QuantileTransformer": NORMALIZATION,
    "PowerTransformer": NORMALIZATION,
}
SCALING_FUNCTIONS = {"maxabs_scale", "minmax_scale", "quantile_transform", "robust_scale", "scale"}
AUGMENTERS = {"augment", "augment_data", "augment_dataset", "data_augmentation"}
AUGMENTATION_TRANSFORMS = {
    "ColorJitter", "RandomAffine", "RandomHorizontalFlip", "RandomRotation", "RandomVerticalFlip",
}
REDUCTIONS = {
    "mean", "median", "min", "max", "std", "var", "nanmean", "nanmedian", "nanmin",
    "nanmax", "nanstd", "nanvar",
}


def pools_samples(call: ast.Call, method: bool) -> bool:
    """Recognize default, global, and column-wise reductions."""
    axis = next((kw.value for kw in call.keywords if kw.arg in {"axis", "dim"}), None)
    position = 0 if method else 1
    if axis is None and len(call.args) > position:
        axis = call.args[position]
    return axis is None or (
        isinstance(axis, ast.Constant) and axis.value in (None, 0, "index")
    )
