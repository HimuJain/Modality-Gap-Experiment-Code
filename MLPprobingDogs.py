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

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, top_k_accuracy_score
from torch.utils.data import DataLoader, TensorDataset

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

print("------- SCRIPT FOR STANFORD DOGS ---------")

# NOT llm, it's MLP; oops!
print("Starting the MLP probing script")
script_start_time = time.time()


os.environ["CUDA_VISIBLE_DEVICES"]="0"
model_id = "microsoft/phi-4-multimodal-instruct"
batch_size = 8
epochs = 25
hidden_dim=256
# learning_rate = 1e-3
num_classes = 555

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

print("Loaded Phi4 model")

features = {}

# couldn't figure out how to freeze without hooks
def save_hook(name):
    def fn(module, input, output):
        features[name] = output.detach()
    return fn

model.model.embed_tokens_extend.image_embed.img_processor.head.register_forward_hook(save_hook("vision"))
model.model.embed_tokens_extend.image_embed.img_projection.register_forward_hook(save_hook("projected"))

for param in model.parameters():
    param.requires_grad = False

# oops! stanford dogs, not NABirds
print("Loading Stanford Dogs dataset")
dataset = load_dataset("Alanox/stanford-dogs", split="full", trust_remote_code=True)


# dataset = load_dataset("activeloop/nabirds", split="train[:1%]")

# to fix the label matching error
label2id = {label: idx for idx, label in enumerate(sorted(set(sample["target"] for sample in dataset)))}

# this onwards is the stuff i was REALLY unsure about and just had to look online
X_all = {"vision": [], "projected": []}
y_all = []

for i, sample in enumerate(dataset):
    try:
        image = sample["image"].convert("RGB")
        label = label2id[sample["target"]]

        prompt = f"<|user|>\n<|image_1|>\nWhat is this?\n<|end|>\n<|assistant|>"
        prompt_input = processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = processor(prompt_input, [image], return_tensors="pt").to(torch.float16).to("cuda")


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

    # i have no idea if a split was actually necessary here, but i did it anyway
    # if it was i hope it was done right :D

    for lr in learning_rates:
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)

        print(f"Training with learning rate: {lr}, hidden dim: {hidden_dim}, batch size: {batch_size}")
        clf = MLP(hidden_dim, input_dim=X.shape[1], num_classes=num_classes)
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
                "hidden_dim": hidden_dim,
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

    # hopefully it's good!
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
os.makedirs("phi4/modality_gap_plots_dog", exist_ok=True)

results.to_csv("phi4/modality_gap_plots_dog/grid_search_results.csv", index=False)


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
#         plt.savefig(f"modality_gap_plots_dog/{metric}_{rep}_vs_hidden_dim.png")
#         plt.close()

# # generate  plots
# for metric in ["val_accuracy", "precision", "recall", "f1_score"]:
#     plot_metric_by_rep(metric)
print("------- END DOGS SCRIPT ---------")





