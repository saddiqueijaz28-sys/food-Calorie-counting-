"""Food Calorie Estimation Using CNN
EDA, preprocessing, MobileNetV2 regression, and evaluation.

Before running: update DATA_DIR to the location of your Nutrition5k dataset.
The dataset is not included in this repository.
"""

# # Food Calorie Estimation Using CNN (Nutrition5k)
#
# **Goal:** Explore the food-image dataset, perform exploratory data analysis (EDA), and train an efficient CNN-based regression model to estimate calories from a food image.
#
# > Important: Image-only calorie estimation is approximate. Results depend on portion size, food mass, ingredients, and image coverage. This notebook predicts the calorie label supplied with the dataset; it does not guarantee nutrition-label accuracy for new meals.

# ## 1. Kaggle setup
#
# 1. Create a new Kaggle Notebook.
# 2. Attach your uploaded Nutrition5k dataset using **Add Input**.
# 3. Set `DATA_DIR` below to the dataset folder shown under `/kaggle/input/`.
# 4. Run the notebook from top to bottom.
#
# This notebook is designed to help inspect different dataset folder layouts. If the automatic image/CSV matching does not identify your dataset correctly, use the printed file list and adjust the configuration cell.

import os
from pathlib import Path
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
np.random.seed(SEED)

# CHANGE THIS to the folder containing your Kaggle dataset.
# Example: /kaggle/input/nutrition5k
DATA_DIR = Path("/kaggle/input")

print("Input folders:")
for p in DATA_DIR.iterdir():
    print(p)


# ## 2. Find dataset files

# Find common image and tabular files recursively.
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
all_files = [p for p in DATA_DIR.rglob("*") if p.is_file()]

image_files = [p for p in all_files if p.suffix.lower() in IMAGE_EXTS]
csv_files = [p for p in all_files if p.suffix.lower() == ".csv"]
parquet_files = [p for p in all_files if p.suffix.lower() == ".parquet"]

print(f"Images found: {len(image_files):,}")
print(f"CSV files found: {len(csv_files):,}")
print(f"Parquet files found: {len(parquet_files):,}")

print("\nCSV examples:")
for p in csv_files[:20]:
    print(p)

print("\nImage examples:")
for p in image_files[:10]:
    print(p)


# ## 3. Load nutrition metadata

# Try loading CSV files and identify which one contains calorie labels.
metadata_frames = []
for csv_path in csv_files:
    try:
        temp = pd.read_csv(csv_path)
        if len(temp.columns) > 1:
            temp["__source_file"] = str(csv_path)
            metadata_frames.append(temp)
            print(f"Loaded {csv_path.name}: {temp.shape}")
    except Exception as e:
        print(f"Could not read {csv_path}: {e}")

if not metadata_frames:
    raise FileNotFoundError(
        "No readable CSV metadata file was found. Check that the metadata files "
        "were included in your Kaggle dataset."
    )

# Prefer a table with a calorie-like column.
def norm_col(c):
    return str(c).strip().lower().replace(" ", "_")

candidate_tables = []
for frame in metadata_frames:
    cols = [norm_col(c) for c in frame.columns]
    if any(("calorie" in c or c in {"kcal", "energy_kcal"}) for c in cols):
        candidate_tables.append(frame)

metadata = pd.concat(candidate_tables or metadata_frames, ignore_index=True)
metadata = metadata.loc[:, ~metadata.columns.astype(str).str.startswith("__")]

print("Metadata shape:", metadata.shape)
display(metadata.head())
print("\nColumns:", metadata.columns.tolist())


# ## 4. Configure columns and match images
#
# Nutrition5k metadata commonly includes fields such as `dish_id`, `total_calories`, `total_mass`, `total_fat`, `total_carb`, and `total_protein`.
#
# The next cell detects common column names. Review the detected values and change them manually if required.

# Column detection
lower_to_original = {norm_col(c): c for c in metadata.columns}

def find_column(possible_names):
    for name in possible_names:
        if name in lower_to_original:
            return lower_to_original[name]
    return None

ID_COL = find_column(["dish_id", "id", "image_id", "filename", "food_id"])
CALORIE_COL = find_column(["total_calories", "calories", "calorie", "kcal", "energy_kcal"])

# If automatic detection fails, set the exact column names here:
# ID_COL = "dish_id"
# CALORIE_COL = "total_calories"

print("Detected ID column:", ID_COL)
print("Detected calorie column:", CALORIE_COL)

if CALORIE_COL is None:
    raise ValueError(
        "Could not detect a calorie column. Set CALORIE_COL manually using "
        "the column names printed above."
    )

# Keep only numeric, valid calorie labels.
metadata[CALORIE_COL] = pd.to_numeric(metadata[CALORIE_COL], errors="coerce")
metadata = metadata.dropna(subset=[CALORIE_COL]).copy()
metadata = metadata[metadata[CALORIE_COL] >= 0].copy()

# Create image lookup using filename and parent-folder names.
image_lookup = {}
for img in image_files:
    image_lookup[img.name] = img
    image_lookup[img.stem] = img
    image_lookup[img.parent.name] = img

def locate_image(row):
    keys = []
    if ID_COL is not None:
        value = str(row[ID_COL])
        keys.extend([value, Path(value).name, Path(value).stem])
    for key in keys:
        if key in image_lookup:
            return str(image_lookup[key])

    # Fallback: look for the ID within the full path.
    for img in image_files:
        if ID_COL is not None and str(row[ID_COL]) in str(img):
            return str(img)
    return None

if ID_COL is None:
    raise ValueError(
        "Could not detect an image/dish ID column. Set ID_COL manually."
    )

metadata["image_path"] = metadata.apply(locate_image, axis=1)
data = metadata.dropna(subset=["image_path"]).copy()
data = data.drop_duplicates(subset=["image_path"]).reset_index(drop=True)

print("Matched image-label rows:", len(data))
print("Unmatched metadata rows:", len(metadata) - len(data))
display(data[[ID_COL, CALORIE_COL, "image_path"]].head())

if len(data) < 10:
    raise ValueError(
        "Too few images were matched. Inspect the file paths above and update "
        "the image-matching logic for your dataset structure."
    )


# ## 5. Dataset overview

print("Dataset shape:", data.shape)
print("\nData types:")
display(data.dtypes.to_frame("dtype"))

print("\nMissing values:")
display(data.isna().sum().sort_values(ascending=False).to_frame("missing_count"))

print("\nDuplicate rows:", data.duplicated().sum())
print("\nCalorie summary:")
display(data[CALORIE_COL].describe())


# ## 6. EDA: calorie distribution

plt.figure(figsize=(10, 5))
sns.histplot(data[CALORIE_COL], bins=40, kde=True)
plt.title("Distribution of Calories")
plt.xlabel("Calories (kcal)")
plt.ylabel("Number of food images")
plt.show()

plt.figure(figsize=(10, 2.5))
sns.boxplot(x=data[CALORIE_COL])
plt.title("Calories: Outlier Overview")
plt.xlabel("Calories (kcal)")
plt.show()


# ## 7. EDA: inspect food images

from PIL import Image

sample_n = min(12, len(data))
sample_data = data.sample(sample_n, random_state=SEED).reset_index(drop=True)

fig, axes = plt.subplots(3, 4, figsize=(14, 10))
axes = axes.flatten()

for ax, (_, row) in zip(axes, sample_data.iterrows()):
    try:
        img = Image.open(row["image_path"]).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"{row[CALORIE_COL]:.0f} kcal")
    except Exception:
        ax.set_title("Image could not be opened")
    ax.axis("off")

for ax in axes[sample_n:]:
    ax.axis("off")

plt.tight_layout()
plt.show()


# ## 8. EDA: nutrition correlations (when available)

nutrition_candidates = {
    "Calories": CALORIE_COL,
    "Mass": find_column(["total_mass", "mass", "weight_g"]),
    "Fat": find_column(["total_fat", "fat", "fat_g"]),
    "Carbohydrates": find_column(["total_carb", "carbs", "carbohydrates"]),
    "Protein": find_column(["total_protein", "protein", "protein_g"]),
}
nutrition_cols = {label: col for label, col in nutrition_candidates.items() if col is not None}

for col in nutrition_cols.values():
    data[col] = pd.to_numeric(data[col], errors="coerce")

if len(nutrition_cols) > 1:
    corr_df = data[list(nutrition_cols.values())].rename(
        columns={v: k for k, v in nutrition_cols.items()}
    )
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Nutrition Feature Correlation")
    plt.show()
else:
    print("Only calorie labels were detected; skipping nutrition correlation.")


# ## 9. Prepare train, validation, and test sets

from sklearn.model_selection import train_test_split

# Use an 80/10/10 split.
train_df, temp_df = train_test_split(
    data, test_size=0.20, random_state=SEED
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED
)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

# Optional: cap extreme labels only if justified by domain review.
# Do not silently remove unusual meals; inspect the boxplot first.


# ## 10. Build efficient TensorFlow image pipelines

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

# Log transform helps stabilize a skewed calorie target.
# The model predicts log(1 + calories), then predictions are converted back.
def make_dataset(frame, training=False):
    paths = frame["image_path"].astype(str).values
    calories = frame[CALORIE_COL].astype("float32").values
    targets = np.log1p(calories)

    ds = tf.data.Dataset.from_tensor_slices((paths, targets))

    def load_image(path, target):
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMG_SIZE)
        image = tf.cast(image, tf.float32)
        return image, target

    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.shuffle(min(len(frame), 2000), seed=SEED)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

train_ds = make_dataset(train_df, training=True)
val_ds = make_dataset(val_df)
test_ds = make_dataset(test_df)


# ## 11. Create MobileNetV2 CNN regression model

# MobileNetV2 is a compact pretrained CNN backbone.
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

inputs = keras.Input(shape=IMG_SIZE + (3,))
x = layers.Rescaling(scale=1./127.5, offset=-1)(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.20)(x)
outputs = layers.Dense(1, activation="linear")(x)

model = keras.Model(inputs, outputs)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="mse",
    metrics=[keras.metrics.MeanAbsoluteError(name="mae")]
)

model.summary()


# ## 12. Train the model

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6
    ),
    keras.callbacks.ModelCheckpoint(
        "/kaggle/working/best_food_calorie_model.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    callbacks=callbacks
)


# ## 13. Training curves

history_df = pd.DataFrame(history.history)

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history_df["loss"], label="Train loss")
plt.plot(history_df["val_loss"], label="Validation loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history_df["mae"], label="Train MAE")
plt.plot(history_df["val_mae"], label="Validation MAE")
plt.title("Model MAE (log-calorie scale)")
plt.xlabel("Epoch")
plt.legend()
plt.tight_layout()
plt.show()


# ## 14. Evaluate on the test set

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y_true_log = np.concatenate([y.numpy() for _, y in test_ds]).reshape(-1)
y_pred_log = model.predict(test_ds, verbose=0).reshape(-1)

y_true = np.expm1(y_true_log)
y_pred = np.maximum(0, np.expm1(y_pred_log))

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2 = r2_score(y_true, y_pred)

print(f"Test MAE:  {mae:.2f} kcal")
print(f"Test RMSE: {rmse:.2f} kcal")
print(f"Test R²:   {r2:.4f}")


# ## 15. Actual vs predicted calories

plt.figure(figsize=(7, 7))
plt.scatter(y_true, y_pred, alpha=0.6)
max_value = max(float(np.max(y_true)), float(np.max(y_pred)))
plt.plot([0, max_value], [0, max_value], linestyle="--")
plt.xlabel("Actual calories (kcal)")
plt.ylabel("Predicted calories (kcal)")
plt.title("Actual vs Predicted Calories")
plt.show()

results = pd.DataFrame({
    "Actual_kcal": y_true,
    "Predicted_kcal": y_pred,
    "Absolute_Error_kcal": np.abs(y_true - y_pred)
})
display(results.head(15))


# ## 16. Predict calories for a new food image

def predict_food_calories(image_path, trained_model=model):
    image = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)
    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    predicted_log = trained_model.predict(image_array, verbose=0)[0][0]
    predicted_kcal = float(np.expm1(predicted_log))
    return max(0.0, predicted_kcal)

# Example: predict one image from the test set.
example_image = test_df.iloc[0]["image_path"]
print("Image:", example_image)
print(f"Estimated calories: {predict_food_calories(example_image):.1f} kcal")


# ## 17. Save the trained model

model.save("/kaggle/working/food_calorie_cnn.keras")
print("Model saved to /kaggle/working/food_calorie_cnn.keras")


# ## 18. Conclusion and limitations
#
# - EDA was used to inspect dataset structure, missing values, calorie distribution, image examples, and available nutrition relationships.
# - MobileNetV2 was selected as an efficient pretrained CNN feature extractor.
# - The model performs **regression**, because calorie estimation is a numeric prediction task.
# - Report test MAE, RMSE, and R² from your actual run; do not write assumed performance values in your report.
# - A single image may not reveal hidden ingredients, exact portion weight, cooking oil, or depth. Better calorie estimates require reliable portion-size or food-mass information.
# - For a fair evaluation, keep the test set separate and avoid tuning on it.

