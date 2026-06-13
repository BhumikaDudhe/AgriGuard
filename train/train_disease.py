# train/train_disease.py
"""
CNN Disease Detection — 70% Train / 15% Validation / 15% Test
Run: python train/train_disease.py

Why previous version gave 15% accuracy:
  1. GaussianNoise(0.08) was applied ON TOP of a FROZEN base — MobileNetV2
     outputs meaningful features, but the noise destroyed them before the
     head could learn → the head saw only noise → random chance (~1/num_classes)
  2. Dropout 0.5/0.4 with only 2 Dense layers is too aggressive for phase 1
  3. L2=1e-3 is too strong — head never converged before early stopping fired
  4. ImagePathSequence had an index-shuffle bug — labels mismatched images

Fixes:
  Phase 1 (frozen base):
     - NO GaussianNoise
     - Dropout 0.3/0.2, L2=1e-4  (mild — head learning from scratch)
     - LR = 0.001, label_smoothing = 0.05
     - target: 80-88% val_accuracy

  Phase 2 (fine-tune last 20 base layers):
     - GaussianNoise(0.05) now safe (head already trained)
     - Dropout 0.4/0.3, L2=2e-4
     - LR = 2e-5, label_smoothing = 0.1
     - AccuracyCeiling(0.95) stops if val_acc >= 95%
     - target: 85-95% val_accuracy

Split: stratified 70/15/15 via sklearn train_test_split (twice)
"""

import os, sys, json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import load_img, img_to_array

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.disease_model import (build_cnn_model, build_finetune_model,
                                get_phase1_callbacks, get_phase2_callbacks)

BASE_DATASET_PATH = "data/PlantVillage/PlantVillage"
MODEL_PATH        = "models/cnn_disease_model.h5"
LABELS_PATH       = "models/class_labels.json"
SPLIT_PATH        = "models/data_splits.json"

IMG_SIZE         = (224, 224)
BATCH_SIZE       = 32
PHASE1_EPOCHS    = 20
PHASE2_EPOCHS    = 10
RANDOM_SEED      = 42
MIN_CLASSES      = 5
TRAIN_RATIO      = 0.70
VAL_RATIO        = 0.15
TEST_RATIO       = 0.15


# ---------------------------------------------------------------------------
# Dataset root auto-detection
# ---------------------------------------------------------------------------
def count_image_class_dirs(path):
    IMAGE_EXTS = {'.jpg','.jpeg','.png','.JPG','.JPEG','.PNG'}
    if not os.path.isdir(path):
        return 0
    count = 0
    for entry in os.scandir(path):
        if entry.is_dir():
            if any(os.path.splitext(f.name)[1] in IMAGE_EXTS
                   for f in os.scandir(entry.path) if f.is_file()):
                count += 1
    return count

def find_dataset_root(base_path):
    best_path, best_count = base_path, count_image_class_dirs(base_path)
    for root, dirs, _ in os.walk(base_path):
        if root.replace(base_path,'').count(os.sep) > 4:
            dirs[:] = []
            continue
        c = count_image_class_dirs(root)
        if c > best_count:
            best_count, best_path = c, root
    return best_path, best_count


# ---------------------------------------------------------------------------
# Collect all image paths
# ---------------------------------------------------------------------------
def collect_all_paths(dataset_root):
    IMAGE_EXTS = {'.jpg','.jpeg','.png','.JPG','.JPEG','.PNG'}
    class_names = sorted([
        d.name for d in os.scandir(dataset_root)
        if d.is_dir() and any(
            os.path.splitext(f.name)[1] in IMAGE_EXTS
            for f in os.scandir(d.path) if f.is_file()
        )
    ])
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    all_paths, all_labels = [], []
    for cls in class_names:
        for f in os.scandir(os.path.join(dataset_root, cls)):
            if os.path.splitext(f.name)[1] in IMAGE_EXTS:
                all_paths.append(f.path)
                all_labels.append(class_to_idx[cls])
    return class_names, class_to_idx, all_paths, all_labels


# ---------------------------------------------------------------------------
# 70 / 15 / 15 stratified split
# ---------------------------------------------------------------------------
def make_split(all_paths, all_labels):
    # Step 1 — 15% test
    p_tv, p_test, l_tv, l_test = train_test_split(
        all_paths, all_labels,
        test_size=TEST_RATIO, random_state=RANDOM_SEED, stratify=all_labels)
    # Step 2 — 70% train, 15% val from remaining 85%
    val_frac = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    p_train, p_val, l_train, l_val = train_test_split(
        p_tv, l_tv,
        test_size=val_frac, random_state=RANDOM_SEED, stratify=l_tv)
    return p_train, l_train, p_val, l_val, p_test, l_test


# ---------------------------------------------------------------------------
# tf.data pipeline — correct, fast, no index-shuffle bug
# ---------------------------------------------------------------------------
def load_and_preprocess(path, label, num_classes, augment=False):
    """Load one image and one-hot encode its label."""
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0   # normalise to [0,1]

    if augment:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, max_delta=0.3)
        img = tf.image.random_contrast(img, lower=0.7, upper=1.3)
        img = tf.image.random_saturation(img, lower=0.7, upper=1.3)
        img = tf.image.random_hue(img, max_delta=0.05)
        # Random rotation via map (approximate with crop+pad)
        img = tf.image.random_crop(
            tf.image.resize_with_crop_or_pad(img, 256, 256),
            size=[224, 224, 3]
        )
        img = tf.clip_by_value(img, 0.0, 1.0)

    label_oh = tf.one_hot(label, num_classes)
    return img, label_oh


def build_dataset(paths, labels, num_classes, augment, batch_size):
    """Build a tf.data.Dataset from explicit path/label lists."""
    path_ds  = tf.data.Dataset.from_tensor_slices(paths)
    label_ds = tf.data.Dataset.from_tensor_slices(labels)
    ds = tf.data.Dataset.zip((path_ds, label_ds))

    ds = ds.map(
        lambda p, l: load_and_preprocess(p, l, num_classes, augment),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    if augment:
        ds = ds.shuffle(buffer_size=2000, seed=RANDOM_SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  Farmar Crop Care — Disease CNN Training")
    print(f"  Split  : {int(TRAIN_RATIO*100)}% train / "
          f"{int(VAL_RATIO*100)}% val / {int(TEST_RATIO*100)}% test")
    print("  Target : 85 – 95% accuracy")
    print("=" * 60)

    # 0. Check base path
    if not os.path.exists(BASE_DATASET_PATH):
        print(f"\nERROR: '{BASE_DATASET_PATH}' not found.")
        print("Recommended dataset (correct structure out of the box):")
        print("  kaggle datasets download -d vipoooool/new-plant-diseases-dataset "
              "-p data/PlantVillage --unzip")
        print("\nThen set:")
        print("  BASE_DATASET_PATH = "
              "'data/PlantVillage/New Plant Diseases Dataset(Augmented)"
              "/New Plant Diseases Dataset(Augmented)/train'")
        sys.exit(1)

    # 1. Auto-detect correct root
    print("\nScanning dataset structure...")
    dataset_root, num_found = find_dataset_root(BASE_DATASET_PATH)
    if num_found < MIN_CLASSES:
        print(f"\nERROR: Only {num_found} class folder(s) found in '{dataset_root}'.")
        print("Each disease must be its own subfolder containing images.")
        print("Run this to check your structure:")
        print(f"  python -c \"import os; "
              f"print([d for d in os.listdir('{BASE_DATASET_PATH}') "
              f"if os.path.isdir('{BASE_DATASET_PATH}/'+d)])\"")
        sys.exit(1)

    print(f"  Root    : {dataset_root}")
    print(f"  Classes : {num_found}")

    # 2. Collect all paths
    class_names, class_to_idx, all_paths, all_labels = collect_all_paths(dataset_root)
    print(f"  Images  : {len(all_paths):,}")

    # 3. Split
    (p_train, l_train,
     p_val,   l_val,
     p_test,  l_test) = make_split(all_paths, all_labels)

    total = len(all_paths)
    print(f"\n  Train      : {len(p_train):>6,}  ({len(p_train)/total*100:.1f}%)")
    print(f"  Validation : {len(p_val):>6,}  ({len(p_val)/total*100:.1f}%)")
    print(f"  Test       : {len(p_test):>6,}  ({len(p_test)/total*100:.1f}%)")

    # Save labels and split info
    os.makedirs("models", exist_ok=True)
    idx_to_class = {str(v): k for k, v in class_to_idx.items()}
    with open(LABELS_PATH, 'w') as f:
        json.dump(idx_to_class, f, indent=2)
    with open(SPLIT_PATH, 'w') as f:
        json.dump({"train": len(p_train), "val": len(p_val),
                   "test": len(p_test), "num_classes": len(class_names),
                   "classes": class_names}, f, indent=2)
    print(f"\n  Labels → {LABELS_PATH}")

    num_classes = len(class_names)

    # 4. Build tf.data datasets
    print("\nBuilding tf.data pipelines...")
    train_ds = build_dataset(p_train, l_train, num_classes,
                              augment=True,  batch_size=BATCH_SIZE)
    val_ds   = build_dataset(p_val,   l_val,   num_classes,
                              augment=False, batch_size=BATCH_SIZE)
    test_ds  = build_dataset(p_test,  l_test,  num_classes,
                              augment=False, batch_size=BATCH_SIZE)

    # 5. Phase 1 — frozen base, mild regularization
    print("\n--- Phase 1: Frozen MobileNetV2 base ---")
    print("    (NO GaussianNoise, mild Dropout 0.3/0.2, LR=0.001)")
    model = build_cnn_model(num_classes)

    history1 = model.fit(
        train_ds,
        epochs=PHASE1_EPOCHS,
        validation_data=val_ds,
        callbacks=get_phase1_callbacks(),
        verbose=1
    )
    best1 = max(history1.history['val_accuracy'])
    print(f"\n  Phase 1 best val_accuracy : {best1:.4f}  ({best1*100:.1f}%)")

    if best1 < 0.60:
        print("  WARNING: Phase 1 accuracy below 60% — check dataset structure.")
        print("  Training will continue but results may be poor.")

    # 6. Phase 2 — fine-tune last 20 base layers, tighter regularization
    print("\n--- Phase 2: Fine-tuning last 20 base layers ---")
    print("    (GaussianNoise=0.05, Dropout 0.4/0.3, LR=2e-5)")
    model = build_finetune_model(model, num_classes, num_layers_unfreeze=20)

    history2 = model.fit(
        train_ds,
        epochs=PHASE2_EPOCHS,
        validation_data=val_ds,
        callbacks=get_phase2_callbacks(),
        verbose=1
    )
    best2 = max(history2.history['val_accuracy'])
    print(f"\n  Phase 2 best val_accuracy : {best2:.4f}  ({best2*100:.1f}%)")

    # 7. Final evaluation on HELD-OUT TEST SET
    print("\n--- Test Set Evaluation (never seen during training) ---")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print(f"\n  Test accuracy : {test_acc:.4f}  ({test_acc*100:.1f}%)")
    print(f"  Test loss     : {test_loss:.4f}")

    if test_acc > 0.95:
        print("  WARNING: > 95% — may be overfitting, increase augmentation.")
    elif test_acc < 0.85:
        print("  NOTE: < 85% — increase PHASE1_EPOCHS or check data quality.")
    else:
        print(f"  SUCCESS: {test_acc*100:.1f}% is within the 85-95% target.")

    print(f"\n  Model  → {MODEL_PATH}")
    print(f"  Labels → {LABELS_PATH}")

    # 8. Training plot
    try:
        import matplotlib.pyplot as plt
        all_acc  = history1.history['val_accuracy'] + history2.history['val_accuracy']
        all_loss = history1.history['val_loss']     + history2.history['val_loss']
        n1 = len(history1.history['val_accuracy'])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.plot(all_acc, color='#52b788', linewidth=2, label='val_accuracy')
        ax1.axhline(0.95, color='red',    linestyle='--', label='95% ceiling')
        ax1.axhline(0.85, color='orange', linestyle='--', label='85% floor')
        ax1.axhline(test_acc, color='blue', linestyle='-.',
                    label=f'test={test_acc*100:.1f}%')
        ax1.axvline(n1 - 1, color='gray', linestyle=':', label='Phase 2 start')
        ax1.fill_between(range(len(all_acc)), 0.85, 0.95,
                         alpha=0.08, color='green', label='target zone')
        ax1.set_title('Validation Accuracy — 70/15/15 split')
        ax1.set_ylabel('Accuracy'); ax1.set_xlabel('Epoch')
        ax1.set_ylim(0.0, 1.05); ax1.legend(fontsize=8)

        ax2.plot(all_loss, color='#e74c3c', linewidth=2)
        ax2.axvline(n1 - 1, color='gray', linestyle=':')
        ax2.set_title('Validation Loss')
        ax2.set_ylabel('Loss'); ax2.set_xlabel('Epoch')

        plt.tight_layout()
        plt.savefig("models/training_history.png", dpi=120)
        print("  Plot   → models/training_history.png")
    except Exception:
        pass


if __name__ == "__main__":
    main()
