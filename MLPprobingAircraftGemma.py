import os
import json
from PIL import Image
import pandas as pd
import time
from transformers import AutoModelForCausalLM, AutoProcessor

import torch
import torch.nn as nn
import torch.optim as optim

from datasets import load_dataset
from datasets import DownloadConfig

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from huggingface_hub import login

from huggingface_hub import hf_hub_download
from huggingface_hub import hf_hub_url

import numpy as np
import matplotlib.pyplot as plt
import itertools

import time

# ! tasks left:
# ! - clean up the code + add/remove comments
# ! - add configurations for different datasets
# ! - and save each output and model to aptly named files

def format_time(seconds):
    return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m {seconds % 60:.2f}s"

print("------- SCRIPT FOR FGVC Aircrafts ---------")

login(token="token")
# NOT llm, it's MLP; oops!
print("Starting the MLP probing script")
script_start_time = time.time()

os.environ["CUDA_VISIBLE_DEVICES"]="1"
model_id = "google/gemma-3-4b-pt"
batch_size = 8
epochs = 25
# learning_rate = 1e-3
# num_classes = 555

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
print("Loading FGVC Aircrafts dataset")
# config = DownloadConfig(max_retries=20, resume_download=True, use_etag=False)
dataset = load_dataset("Voxel51/FGVC-Aircraft", split="train", num_proc=1)
# dataset = load_dataset("activeloop/nabirds", split="train[:1%]")
samples_path = hf_hub_download(repo_id="Voxel51/FGVC-Aircraft", filename="samples.json", repo_type="dataset")
with open(samples_path, "r") as f:
    sample_meta = json.load(f)["samples"]

# Create mapping: filepath -> variant label
path_to_label = {
    s["filepath"]: s["variant"]["label"] for s in sample_meta
}
for s in sample_meta:
    print(s["filepath"], "->", s["variant"]["label"])

# Build label2id mapping
label_names = sorted(set(path_to_label.values()))
label2id = {name: i for i, name in enumerate(label_names)}

num_classes = len(label2id)

X_all = {"vision": [], "projected": []}
y_all = []

for i, sample in enumerate(dataset):
    try:
        img_path = sample["image"].filename.split("FGVC-Aircraft/snapshots/bb367f92bf19d60f086b95b5aef117361201dfb5/")[-1]  # normalize path
        print(img_path)
        variant = path_to_label.get(img_path)

        if variant is None:
            print(f"Warning: No label for image {img_path}")
            continue

        label = label2id[variant]
        image = sample["image"].convert("RGB")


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
    # i love my print statements and my exceptions; if this takes too long i'll remove em
    except Exception as e:
        print("Error on sample", i, ":", e)

for key in X_all:
    X_all[key] = torch.stack(X_all[key])
    X_all[key] = (X_all[key]- X_all[key].mean(0)) / (X_all[key].std(0) + 1e-6)
    print(f"Processed {len(X_all[key])} samples for {key} features")
y_all = torch.tensor(y_all)

print("Training took:", format_time(time.time() - script_start_time))

# just making the MLP
class MLP(nn.Module):
    def __init__(self, hidden_dim, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)

for rep_type in ["vision", "projected"]:
    print("Training MLP on", rep_type, "features")
    X = X_all[rep_type]
    y = y_all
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

print("Total time taken for the script:", format_time(time.time() - script_start_time))


print("Saving results to CSV and generating plots")

results = pd.DataFrame(results_list)
# creates directory for plots and saves results
os.makedirs("gemma/modality_gap_plots_aircraft", exist_ok=True)

results.to_csv("gemma/modality_gap_plots_aircraft/grid_search_results.csv", index=False)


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
#         plt.savefig(f"modality_gap_plots_aircraft_gemma/{metric}_{rep}_vs_hidden_dim.png")
#         plt.close()

# # generate  plots
# for metric in ["val_accuracy", "precision", "recall", "f1_score"]:
#     plot_metric_by_rep(metric)

print("------- END FGVC Aircrafts SCRIPT ---------")





