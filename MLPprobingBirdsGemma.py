import os
import json
from PIL import Image
import pandas as pd
import time
from transformers import AutoModelForCausalLM, AutoProcessor
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from datasets import Dataset, Image as HFImage, ClassLabel

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
import matplotlib.pyplot as plt
import itertools


os.environ["KAGGLE_USERNAME"] = "username"
os.environ["KAGGLE_KEY"] = "key"


import kaggle

import time

from huggingface_hub import login, hf_hub_download




def format_time(seconds):
    return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m {seconds % 60:.2f}s"

print("------- SCRIPT FOR STANFORD DOGS ---------")
login(token="token")

# all of this is setup basically

print("Starting the MLP probing script")
script_start_time = time.time()

os.environ["CUDA_VISIBLE_DEVICES"]="1"
model_id = "google/gemma-3-4b-pt"
batch_size = 8
epochs = 25
# num_classes = 555
# learning_rate = 1e-3


dataset_dir = "./nabirds"
if not os.path.exists(dataset_dir):
    kaggle.api.dataset_download_files(
        "duyminhle/nabirds",
        path=dataset_dir,
        unzip=True
    )

learning_rates = [1e-3, 1e-4]
# hidden_dims = [128, 256, 512]
# batch_sizes = [8, 16]
# grid = list(itertools.product(learning_rates, hidden_dims, batch_sizes))

results_list = []

# model = AutoModelForCausalLM.from_pretrained(
#     model_id,
#     device_map="cuda",
#     trust_remote_code=True,
#     torch_dtype=torch.float16,
#     _attn_implementation="eager"
# )
# processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="cuda",
    trust_remote_code=True,
    torch_dtype=torch.float16,
    _attn_implementation="eager"
)

processor = AutoProcessor.from_pretrained(
    model_id,
    trust_remote_code=True,
    num_crops=1 #reduced from 4
)

print("Loaded the Gemma model")

features = {}

# this is making the hooks to extract the features
# couldn't figure out how to freeze without hooks
def save_hook(name):
    def fn(module, input, output):
        if hasattr(output, 'detach'):
            # It's a tensor
            features[name] = output.detach()
        elif hasattr(output, 'last_hidden_state'):
            # It's a BaseModelOutput or similar
            features[name] = output.last_hidden_state.detach()
        else:
            # Store as-is for other types
            features[name] = output
    return fn


# these are choosing the layers
model.vision_tower.vision_model.encoder.register_forward_hook(save_hook("vision"))
model.multi_modal_projector.register_forward_hook(save_hook("projected"))

for param in model.parameters():
    param.requires_grad = False

# oops! stanford dogs, not NABirds
print("Loading NA Birds dataset")
root = Path("./nabirds")
images_dir = root / "images"
labels_file = root / "image_class_labels.txt"

# Load label mappings
df_labels = pd.read_csv(labels_file, sep=" ", names=["filename", "label"])
df_labels["filename"] = df_labels["filename"].str.replace("-", "", regex=False)  # remove dashes
df_labels["label"] -= 1  # 0-indexed
filename_to_label = dict(zip(df_labels["filename"], df_labels["label"]))

# Index all images
image_files = list(images_dir.rglob("*.jpg"))

records = []
for img_path in image_files:
    img_name = img_path.stem  # no extension, no dashes in actual files
    if img_name not in filename_to_label:
        print(f"Skipping unmatched image: {img_path}")
        continue

    records.append({
        "image": str(img_path),
        "label": filename_to_label[img_name]
    })

dataset = Dataset.from_list(records).cast_column("image", HFImage())


# to fix the label matching error
# label2id = {label: idx for idx, label in enumerate(sorted(set(sample["target"] for sample in dataset)))}

# this onwards is the stuff i was REALLY unsure about and just had to look online
X_all = {"vision": [], "projected": []}
y_all = []

for i, sample in enumerate(dataset):
    try:
        image = sample["image"].convert("RGB")
        label = sample["label"]

        prompt = "<start_of_image> in this image, there is"

        inputs = processor(text=prompt, images=image, return_tensors="pt").to(torch.float16).to("cuda")


        with torch.no_grad():
            trigger = model(**inputs)

        for key in ["vision", "projected"]:
            rep = features[key].squeeze(0).mean(dim=0)  # mean pooling over the sequence length
            rep = rep.cpu()
            X_all[key].append(rep)

        y_all.append(label)

        if (i + 1) % 10 == 0:
            print("Processed", i + 1, "samples")
            # print statement to monitor progress
    # i love my print statements and my exceptions; if this takes too long i'll remove em
    except Exception as e:
        print("Error on sample", i, ":", e)

# more sample processing and centralizing around the mean with std
for key in X_all:
    X_all[key] = torch.stack(X_all[key])
    X_all[key] = (X_all[key]- X_all[key].mean(0)) / (X_all[key].std(0) + 1e-6)
    print(f"Processed {len(X_all[key])} samples for {key} features")
y_all = torch.tensor(y_all)

num_classes = y_all.max().item() + 1

# just making the MLP
class MLP(nn.Module):
    def __init__(self, hidden_dim, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.5), # added dropout
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)

before_epoch_time = time.time()
print("Feature extraction took:", format_time(before_epoch_time - script_start_time))

# actual training loop
for rep_type in ["vision", "projected"]:
    print("Training MLP on", rep_type, "features")
    X = X_all[rep_type]
    y = y_all

    # i have no idea if a split was actually necessary here, but i did it anyway
    
    # additional features added to test the model
    for lr in learning_rates:
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)

        print(f"Training with learning rate: {lr}")
        clf = MLP(hidden_dim=256, input_dim=X.shape[1], num_classes=num_classes)
        clf = clf.float()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(clf.parameters(), lr=lr)

        # yeah here are the epochs
        for epoch in range(epochs):
            epoch_start_time = time.time()
            clf.train()
            total_loss = 0

            for xb, yb in train_loader:
                optimizer.zero_grad()
                xb = xb.float()
                out = clf(xb)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            clf.eval()
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.float()
                    logits = clf(xb)
                    preds = logits.argmax(1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(yb.cpu().numpy())

            # compute metrics
            val_accuracy = (np.array(all_preds) == np.array(all_labels)).mean() * 100
            precision = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
            recall = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
            f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

            # adds the values to the results list
            results_list.append({
                "rep_type": rep_type,
                "learning_rate": lr,
                "hidden_dim": 256,
                "batch_size": batch_size,
                "epoch": epoch + 1,
                "train_loss": total_loss,
                "val_accuracy": val_accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            })

            # we'll see if it overfits or underfits, but I also don't want to wait too long
            print("Epoch", epoch + 1, "Train Loss =", round(total_loss, 4), "Val Acc =", round(val_accuracy, 2), "%")
            print("Epoch took:", format_time(time.time() - epoch_start_time))

    print("Final Accuracy on", rep_type, "features:", round(val_accuracy, 2), "%")
    print("Hooray!")
    
    print("Saving the model? Hopefully this is fine")
    save_path = f"mlp_{rep_type}Dogs.pth"
    torch.save(clf.state_dict(), save_path)
    print("Saved model to", save_path)

print("Total time taken for the script:", format_time(time.time() - script_start_time))

print("Saving results to CSV and generating plots")

results = pd.DataFrame(results_list)
# creates directory for plots and saves results
os.makedirs("gemma/modality_gap_plots_birds", exist_ok=True)

results.to_csv("gemma/modality_gap_plots_birds/grid_search_results.csv", index=False)


# results = results.sort_values("val_accuracy", ascending=False).drop_duplicates(
#     subset=["rep_type", "learning_rate", "hidden_dim", "batch_size"]
# )

# # plotting function
# def plot_metric_by_rep(metric):
#     for rep in results["rep_type"].unique():
#         subset = results[results["rep_type"] == rep]
#         plt.figure()
#         for (lr, bs), group in subset.groupby(["learning_rate", "batch_size"]):
#             sorted_group = group.sort_values("hidden_dim")
#             plt.plot(
#                 sorted_group["hidden_dim"],
#                 sorted_group[metric],
#                 marker='o',
#                 label=f"LR={lr}, BS={bs}, Epoch={group['epoch'].iloc[0]}"
#             )
#         plt.title(f"{metric.replace('_', ' ').capitalize()} vs Hidden Dim ({rep})")
#         plt.xlabel("Hidden Dim")
#         plt.ylabel(metric.replace("_", " ").capitalize())
#         plt.legend()
#         plt.grid(True)
#         plt.savefig(f"gemma/modality_gap_plots_birds/{metric}_{rep}_vs_hidden_dim.png")
#         plt.close()

# # generate  plots
# for metric in ["val_accuracy", "precision", "recall", "f1_score"]:
#     plot_metric_by_rep(metric)

print("------- END BIRDS SCRIPT ---------")