import shutil
from pathlib import Path
import torch
import os
from sklearn.model_selection import StratifiedKFold, train_test_split
import numpy as np
import pandas as pd
from torch import nn
from GraphTrainer import CustomGraphTrainer
from torch_geometric.data import Dataset
from GNN_model import GNNWithVICReg
from torch.utils.data import WeightedRandomSampler
import csv

DEVICE = torch.device("cuda:0")
NORMALIZE = False


class LargeGraphDataset(Dataset):
    def __init__(self, root_dir, file_list, graph_labels, transform=None, pre_transform=None):
        super().__init__(root=root_dir, transform=transform, pre_transform=pre_transform)
        self.root_dir = root_dir
        self.graph_files = file_list
        self.labels = graph_labels

    def len(self):
        return len(self.graph_files)

    def get(self, idx):
        file_path = os.path.join(self.root_dir, self.graph_files[idx])
        data = torch.load(file_path, weights_only=False)
        data.y = self.labels[idx]
        return data



# -----------------------------------
# Cross-validation and training
# -----------------------------------
def train_eval_crossval(dataset_dir, save_dir, label_file, splits_folder = None, num_folds=5, hidden_dim=512, proj_hidden_dim=512, proj_output_dim=512, out_dim=2,
                        num_epochs=5, batch_size=1, learning_rate=1e-3, weight_decay=0.00001, alpha_global=0.2, alpha_local=0.2):
    create_new_splits = splits_folder is None or (splits_folder is not None and len(os.listdir(splits_folder)) != num_folds)
    progress_file = os.path.join(save_dir, 'progress.txt')
    with open(progress_file, 'w') as f:
        f.write('Starting training...\n')
    # extract labels and files for data splitting
    all_graph_files = [f for f in os.listdir(dataset_dir) if f.endswith(".pt")]
    # -------------- Keep one slide per patient only ------------
    # Sort
    all_graph_files.sort(key=lambda f: (f.split("DX")[0], int(f.split("DX")[1].replace(".pt", ""))))
    # Keep only the last (highest DX) for each case
    graph_files = list({f.split("DX")[0]: f for f in all_graph_files}.values())

    labels = []
    valid_graph_files = []

    if create_new_splits:
        df_labels = pd.read_csv(label_file, delimiter='\t')
        for file in graph_files:
            sample_id = file[:15]
            tmb_value = df_labels.loc[df_labels['SampleID'] == sample_id, 'TMB_val'].values[0]
            label = 1 if tmb_value > 10 else 0
            # data = torch.load(os.path.join(dataset_dir, file), map_location='cpu')
            # labels.append(int(data.y.item()))
            labels.append(label)
        

        skf = StratifiedKFold(n_splits=num_folds, shuffle=True)

        for fold, (train_valid_idx, test_idx) in enumerate(skf.split(graph_files, labels)):
            test_files = [graph_files[i] for i in test_idx]
            train_valid_labels = [labels[i] for i in train_valid_idx]
            test_labels = [labels[i] for i in test_idx]
            # split training into validation and training
            train_idx, val_idx = train_test_split(
                train_valid_idx,
                test_size=0.2,
                stratify=train_valid_labels
            )

            # Map indices to files and labels
            train_files = [graph_files[i] for i in train_idx]
            val_files = [graph_files[i] for i in val_idx]
            train_labels = [labels[i] for i in train_idx]
            val_labels = [labels[i] for i in val_idx]

            if splits_folder is None:
                splits_folder = os.path.join(save_dir, 'splits_temp')

            # save splits to folder
            df = pd.DataFrame({
                'file': train_files + val_files + test_files,
                'split': ['train'] * len(train_files) + ['val'] * len(val_files) + ['test'] * len(test_files),
                'label': train_labels + val_labels + test_labels
            })

            # Save to CSV
            df.to_csv(f'{splits_folder}/fold_{fold}.csv', index=False)

    accuracies = []
    precisions = []
    recalls = []
    f1s = []
    aucs = []
    aucprs = []

    for fold in range (num_folds):
        print(f"---- Fold {fold + 1} ----")
        with open(progress_file, 'a') as f:
            f.write(f"---- Fold {fold + 1} ----\n")
        fold_save_dir = os.path.join(save_dir, f'fold_{fold}')

        # Load from CSV
        df = pd.read_csv(f'{splits_folder}/fold_{fold}.csv')
        train_files = df[df['split'] == 'train']['file'].tolist()
        val_files = df[df['split'] == 'val']['file'].tolist()
        test_files = df[df['split'] == 'test']['file'].tolist()
        train_labels = df[df['split'] == 'train']['label'].tolist()
        test_labels = df[df['split'] == 'test']['label'].tolist()
        val_labels = df[df['split'] == 'val']['label'].tolist()



        num_samples = torch.bincount(torch.tensor(train_labels, dtype=torch.long))
        weights = num_samples.sum() / (len(num_samples) * num_samples.float())
        weights = weights.to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights)


        # Sampler
        class_sample_count = np.array([np.sum(np.array(train_labels) == c) for c in np.unique(train_labels)])
        weights_per_class = 1. / class_sample_count
        samples_weight = np.array([weights_per_class[label] for label in train_labels])
        samples_weight = torch.from_numpy(samples_weight).float()

        sampler = WeightedRandomSampler(weights=samples_weight,
                                        num_samples=len(samples_weight),
                                        replacement=True)


       
        train_dataset = LargeGraphDataset(dataset_dir, train_files, train_labels)
        val_dataset = LargeGraphDataset(dataset_dir, val_files, val_labels)
        test_dataset = LargeGraphDataset(dataset_dir, test_files, test_labels)


        # Initialize model
        sample_graph = train_dataset.get(0)
        in_dim = sample_graph.x.shape[1]

        model = GNNWithVICReg(
            in_channels=in_dim,
            hidden_dim=hidden_dim,  # 256
            num_classes=out_dim,
            num_layers=3,
            conv_type='gin',
            proj_hidden_dim=proj_hidden_dim, #512,
            proj_output_dim=proj_output_dim, #1024,
            dropout=0.1,
            use_bn=True,
            use_vicreg = True
        )


        train_engine = CustomGraphTrainer(
            model,
            device= DEVICE,
            output_dir=fold_save_dir,
            model_name='TMB_GNN',
            batch_size=batch_size,
            num_workers=12,
            num_epochs=num_epochs,
            save_model = False,
            save_model_freq = 1,
            save_path=save_dir,
            early_stop=50,
            train_transform=None,
            mini_batch= 64, #18 for edge conv,
            lr = learning_rate,
            weight_decay= weight_decay,
            criterion= criterion
        )


        train_engine.prepare(train_dataset, val_dataset, test_dataset, sampler=sampler)
        val_loss, val_epoch = train_engine.train(alpha_global, alpha_local)
        print(
            f"training completed for fold {fold}, val loss: {val_loss} at epoch {val_epoch}"
        )


        test_loss, metrics = train_engine.test(save_dir)

        accuracies.append(metrics['accuracy'])
        precisions.append(metrics['precision'])
        recalls.append(metrics['recall'])
        f1s.append(metrics['f1'])
        aucs.append(metrics['auc'])
        aucprs.append(metrics['aucpr'])
        print(f"Fold {fold+1} | Val Accuracy: {metrics['accuracy']:.4f}")
        with open(progress_file, 'a') as f:
            f.write(f"training completed for fold {fold}, val loss: {val_loss} at epoch {val_epoch}\n")
            f.write(f"Fold {fold+1} | Val Accuracy: {metrics['accuracy']:.4f}\n")

        torch.cuda.empty_cache()

    # Compute means/stds
    acc_mean, acc_std = float(np.mean(accuracies)), float(np.std(accuracies))
    f1_mean, f1_std = float(np.mean(f1s)), float(np.std(f1s))
    prec_mean, prec_std = float(np.mean(precisions)), float(np.std(precisions))
    rec_mean, rec_std = float(np.mean(recalls)), float(np.std(recalls))
    auc_mean, auc_std = float(np.nanmean(aucs)), float(np.nanstd(aucs))
    aucpr_mean, aucpr_std = float(np.nanmean(aucprs)), float(np.nanstd(aucprs))


    print(f"\n--- Overall Performance ---")
    print(f"Accuracy: {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"F1:       {f1_mean:.4f} ± {f1_std:.4f}")
    print(f"Precision:{prec_mean:.4f} ± {prec_std:.4f}")
    print(f"Recall:   {rec_mean:.4f} ± {rec_std:.4f}")
    print(f"AUC:      {auc_mean:.4f} ± {auc_std:.4f}")
    print(f"AUCPR:    {aucpr_mean:.4f} ± {aucpr_std:.4f}")

    with open(progress_file, 'a') as f:
        f.write(f"\n--- Overall Performance ---\n")
        f.write(f"Accuracy: {acc_mean:.4f} ± {acc_std:.4f}\n")
        f.write(f"F1:       {f1_mean:.4f} ± {f1_std:.4f}\n")
        f.write(f"Precision:{prec_mean:.4f} ± {prec_std:.4f}\n")
        f.write(f"Recall:   {rec_mean:.4f} ± {rec_std:.4f}\n")
        f.write(f"AUC:      {auc_mean:.4f} ± {auc_std:.4f}\n")
        f.write(f"AUCPR:    {aucpr_mean:.4f} ± {aucpr_std:.4f}\n")

    # ---------- write results to a csv file -------------------
    parent_dir = Path(save_dir).resolve().parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    csv_path = parent_dir / f'Results.csv'
    fieldnames = [
        "alpha_global", "alpha_local",
        "accuracy_mean", "accuracy_std",
        "f1_mean", "f1_std",
        "precision_mean", "precision_std",
        "recall_mean", "recall_std",
        "auc_mean", "auc_std",
        "aucpr_mean", "aucpr_std",
    ]
    row = {
        "alpha_global": f"{alpha_global}", "alpha_local": f"{alpha_local}",
        "accuracy_mean": f"{acc_mean:.4f}", "accuracy_std": f"{acc_std:.4f}",
        "f1_mean": f"{f1_mean:.4f}", "f1_std": f"{f1_std:.4f}",
        "precision_mean": f"{prec_mean:.4f}", "precision_std": f"{prec_std:.4f}",
        "recall_mean": f"{rec_mean:.4f}", "recall_std": f"{rec_std:.4f}",
        "auc_mean": f"{auc_mean:.4f}", "auc_std": f"{auc_std:.4f}",
        "aucpr_mean": f"{aucpr_mean:.4f}", "aucpr_std": f"{aucpr_std:.4f}",
    }

    file_exists = csv_path.exists()
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# -----------------------------------
if __name__ == "__main__":
    dataset_dir = '/home/virchow_graphs'
    parent_folder = Path('/home/results')
    splits_folder = '/home/splits'
    # splits_folder.mkdir(exist_ok=True)
    labels_file = '/home/TMB_labels.csv'
    save_folder = parent_folder / 'GRILGNN'
    save_folder.mkdir(parents=True, exist_ok=True)

    train_eval_crossval(dataset_dir, save_dir=save_folder, label_file=labels_file, splits_folder=splits_folder,
                        hidden_dim=256, proj_hidden_dim=256, proj_output_dim=512,num_folds=5, num_epochs=300, batch_size=128, alpha_global=0.3, alpha_local=0.2)


