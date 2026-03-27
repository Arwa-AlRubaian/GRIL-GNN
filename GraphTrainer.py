import json
import math
from pathlib import Path
import gc
import numpy as np
import torch
from accelerate import Accelerator
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import torch.nn as nn
import time
from copy import deepcopy
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
from torch_geometric.utils import subgraph
from torch_geometric.utils import dropout_node, dropout_edge
import torch.nn.functional as F
import random
from torch.utils.tensorboard import SummaryWriter
import os
from torch_geometric.nn import global_mean_pool



class CustomGraphTrainer:
    def __init__(
            self,
            model,
            device,
            output_dir,
            model_name,
            batch_size,
            num_workers,
            num_epochs,
            save_model,
            save_model_freq,
            save_path,
            mini_batch = 16,
            early_stop=5,
            train_transform=None,
            lr= 0.00001,
            weight_decay=0.00001,
            criterion = nn.CrossEntropyLoss(),
    ):
        """Initialize the MultiGraph class

        Args:
            model (torch.nn.Module): The model to train and test
            device (torch.device): The device to train and test the model on
            optimizer (torch.optim.Optimizer): The optimizer to use for training
            scheduler (torch.optim.lr_scheduler): The learning rate scheduler to use for training
            model_dir (str): The directory to save the model in
            model_name (str): The name to save the model as
            batch_size (int): The batch size to use for training and testing
            num_workers (int): The number of workers to use for loading data
            num_epochs (int): The number of epochs to train for
            save_model (bool): Whether to save the model
            save_model_freq (int): The frequency (in epochs) to save the model
            save_path (str): The path to save predictions to
             defining a strat (one of 'auto', 'adaptive'). Defaults to None.
            early_stop (int, optional): Number of epochs to wait before stopping training if validation loss
                does not improve. Defaults to 0 (no early stopping).
            train_transform (torch_geometric.transforms.BaseTransform, optional): The data transform used to
            augemnt the data during training. Defaults to None (no transform)
            **acc_kwargs: Additional keyword arguments for the Accelerator class
        """
        self.model = model
        self.device = device
        self.criterion = criterion
       # self.opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.opt = torch.optim.RAdam(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95), eps=1e-8)
       #  self.opt = torch.optim.SGD(
       #      model.parameters(),
       #      lr=lr,
       #      momentum=0.9,
       #      weight_decay=weight_decay,  # L2 regularization
       #      nesterov=True
       #  )

        kwargs = {
            "mode": "max",
            "factor": 0.5,
            "patience": 5,
            "min_lr": 1e-6,
        }
        self.schedular = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, **kwargs)


        self.output_dir = Path(output_dir)
        self.model_name = model_name
        self.batch_size = batch_size
        if mini_batch == 0:
            self.mini_size = batch_size
        else:
            self.mini_size = mini_batch
        self.num_workers = num_workers
        self.num_epochs = num_epochs
        self.save_model = save_model
        self.save_model_freq = save_model_freq
        self.save_path = Path(save_path)
        self.early_stop = early_stop
        if not self.save_path.exists():
            self.save_path.mkdir(parents=True)
        self.best_val_loss = np.inf
        self.best_val_f1 = 0
        self.best_val_ap = 0
        self.best_val_epoch = 0
        self.best_model = None
        self.train_transform = train_transform
        log_dir = os.path.join(output_dir, 'logs')
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        self.writer = SummaryWriter(log_dir=log_dir)
        self.global_step = 0

    def prepare(self, train_dataset, val_dataset=None, test_dataset=None, sampler=None):
        if sampler is None:
            self.train_loader = DataLoader(
                train_dataset,
                batch_size=self.mini_size,
                shuffle=True,
                num_workers=self.num_workers,
            )
        else:
            self.train_loader = DataLoader(
                train_dataset,
                batch_size=self.mini_size,
                num_workers=self.num_workers,
                sampler=sampler,
            )
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=self.mini_size,
            num_workers=self.num_workers,

        )
        if val_dataset is None:
            self.val_loader = None
        else:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=self.mini_size,
                shuffle=False,
                num_workers=self.num_workers,
            )
        self.model = self.model.to(self.device)
        self.total_steps = math.ceil(len(self.train_loader) * self.num_epochs * (self.mini_size / self.batch_size))



    def train(self, alpha_global, alpha_local, test_every = 1):
        """Train the model

        Args:
            train_dataset (torch_geometric.data.Dataset): The training dataset
            val_dataset (torch_geometric.data.Dataset, optional): The validation dataset. Defaults to None.
        """


        torch.cuda.empty_cache()
        accum_steps = max(1, math.ceil(self.batch_size / self.mini_size))

        for epoch in range(self.num_epochs):
            start_time = time.time()
            train_metrics = self._train_epoch(self.train_loader, epoch, accum_steps, alpha_global, alpha_local)
            # gc.collect()
            if self.val_loader is None:
                val_loss = np.nan
                val_f1=np.nan
                self.schedular.step(1-train_metrics['loss'])
            elif epoch % test_every == 0 or epoch == self.num_epochs - 1:
                val_loss, y_true, y_pred, y_probs = self.evaluate(self.val_loader, mode = 'eval')
                val_acc = accuracy_score(y_true, y_pred)
                val_f1 = f1_score(y_true, y_pred, zero_division=0)
                val_ap = average_precision_score(y_true, y_probs)
                self.schedular.step(val_ap)


            end_time = time.time()
            lr = self.opt.param_groups[0]["lr"]
            print(
                f"Epoch {epoch + 1}/{self.num_epochs} "
                f"TrainLoss:{train_metrics['loss']:.4f} "
                f"TrainWCE:{train_metrics['wce']:.4f} "
                f"TrainVICRegLocal:{train_metrics['vicreg_l']:.4f} "
                f"TrainVICRegglobal:{train_metrics['vicreg_g']:.4f} "
                f"ValLoss:{val_loss:.4f} ValF1:{val_f1:.4f} "
                f"Time:{end_time - start_time:.2f}s "
                f"LR:{lr:.4e}"
            )


            # ---- LOGGING TO TENSORBOARD ----
            self.writer.add_scalar("Train/Loss", train_metrics["loss"], epoch)
            self.writer.add_scalar("Train/WCELoss", train_metrics["wce"], epoch)
            self.writer.add_scalar("Train/VICRegLoss_Local", train_metrics["vicreg_l"], epoch)
            self.writer.add_scalar("Train/VICRegLoss_global", train_metrics["vicreg_g"], epoch)
            self.writer.add_scalar("VICRegLocal/inv", train_metrics["invL"], epoch)
            self.writer.add_scalar("VICRegLocal/var", train_metrics["varL"], epoch)
            self.writer.add_scalar("VICRegLocal/cov", train_metrics["covL"], epoch)
            self.writer.add_scalar("VICRegGlobal/inv", train_metrics["invG"], epoch)
            self.writer.add_scalar("VICRegGlobal/var", train_metrics["varG"], epoch)
            self.writer.add_scalar("VICRegGlobal/cov", train_metrics["covG"], epoch)
            self.writer.add_scalar("alpha", train_metrics["alpha"], epoch)
            self.writer.add_scalar("Validation/Loss", val_loss, epoch)
            self.writer.add_scalar("Validation/F1", val_f1, epoch)
            self.writer.add_scalar("Validation/AUCPR", val_ap, epoch)

            # keep track of the best model
            if val_ap > self.best_val_ap and epoch > 0 and self.early_stop > 0:
                self.best_val_loss = val_loss
                self.best_val_f1 = val_f1
                self.best_val_ap = val_ap
                self.best_val_epoch = epoch
                self._save_model()
                self.best_model = deepcopy(self.model)


            if epoch - self.best_val_epoch > self.early_stop > 0:
                print(f"Stopping early at epoch {epoch + 1}")
                break

        print(f"Best Val Loss: {self.best_val_loss:.4f}, F1: {self.best_val_f1:.4f} at Epoch: {self.best_val_epoch + 1}")

        # load the best model
        if self.best_model is not None:
            self.model = self.best_model
        # save final model
        self._save_model()

        self.writer.close()
        return self.best_val_loss, self.best_val_epoch

    def test(self, save_dir):
        """Evaluate the model on the test dataset

        """
        metrics = {}

        test_loss, test_true, test_pred, test_probs = self.evaluate(self.test_loader, mode = 'test', smoothing_save_dir = save_dir)
        # calculate metrics on the test set
        acc = accuracy_score(test_true, test_pred)
        prec = precision_score(test_true, test_pred, zero_division=0)
        rec = recall_score(test_true, test_pred, zero_division=0)
        f1 = f1_score(test_true, test_pred, zero_division=0)
        cm = confusion_matrix(test_true, test_pred)
        metrics["accuracy"] = acc
        metrics["precision"] = prec
        metrics["recall"] = rec
        metrics["f1"] = f1

        print(f'Confusion Matrix:')
        print(cm)

        try:
            auc = roc_auc_score(test_true, test_probs)
            aucpr = average_precision_score(test_true, test_probs)
        except ValueError:
            auc = float('nan')
            aucpr = float('nan')

        metrics["auc"] = auc
        metrics["aucpr"] = aucpr


        print(f"Test Loss: {test_loss:.4f}")
        print(f'Accuracy: {acc:.2f}')
        print(f'Precision: {prec:.2f}')
        print(f'Recall: {rec:.2f}')
        print(f'F1-score: {f1:.2f}')
        print(f'ROC-AUC: {auc:.2f}')
        print(f'Average Precision (AUC-PR): {aucpr:.2f}')


        return test_loss, metrics

    def ema_m(self, step, T, m0=0.95, m1=0.996):
        t = min(step / T, 1.0)
        return m1 - (m1 - m0) * 0.5 * (1 + math.cos(math.pi * t))



    def _train_epoch(self, loader, epoch_num, accum_steps, alpha_global, alpha_local) :
        """Train the model for one epoch

        Args:
            loader (torch_geometric.data.DataLoader): The data loader

        Returns:
            float: The training loss
        """
        self.model.train()
        self.opt.zero_grad()

        # epoch accumulators (sum over graphs)
        sum_total, sum_wce, sum_vicreg_local, sum_vicreg_global = 0.0, 0.0, 0.0, 0.0
        sum_inv, sum_var, sum_cov = 0.0, 0.0, 0.0
        sum_invG, sum_varG, sum_covG = 0.0, 0.0, 0.0

        total_graphs = 0
        micro_idx = 0
        alpha = 0

        for batch in tqdm(loader):
            if self.train_transform:
                batch = self.train_transform(batch)

            batch = batch.to(self.device)

            out, layer_nodes  = self.model(batch)
            total_loss, class_loss, vicreg_loss_local, vicreg_loss_global, var_loss, cov_loss, inv_loss, alpha, inv_g, var_g,cov_g = self._compute_loss_RF_VICReg(out, layer_nodes, batch, alpha_global=alpha_global, alpha_local=alpha_local, epoch_num=epoch_num)

            (total_loss / accum_steps).backward()

            num_g = int(batch.num_graphs)
            total_graphs += num_g
            sum_total += float(total_loss.detach()) * num_g
            sum_wce += float(class_loss.detach()) * num_g
            sum_vicreg_local += float(vicreg_loss_local.detach()) * num_g
            sum_vicreg_global += float(vicreg_loss_global.detach()) * num_g
            sum_inv += float(inv_loss.detach()) * num_g
            sum_var += float(var_loss.detach()) * num_g
            sum_cov += float(cov_loss.detach()) * num_g
            sum_invG += float(inv_g.detach()) * num_g
            sum_varG += float(var_g.detach()) * num_g
            sum_covG += float(cov_g.detach()) * num_g
            micro_idx += 1


            # if we've processed batch_size graphs, update the weights
            if micro_idx % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.opt.step()
                self.global_step += 1
                self.model.update_teacher(m=self.ema_m(self.global_step, self.total_steps))
                self.opt.zero_grad()

        # handle tail micro-batches (why: if dataset size not multiple of accum_steps)
        if micro_idx % accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.opt.step()
            self.global_step += 1
            self.model.update_teacher(m=self.ema_m(self.global_step, self.total_steps))
            self.opt.zero_grad()


        denom = max(1, total_graphs)
        return {
            "loss": sum_total / denom,
            "wce": sum_wce / denom,
            "vicreg_l": sum_vicreg_local / denom,
            "vicreg_g": sum_vicreg_global / denom,
            "invL": sum_inv / denom,
            "varL": sum_var / denom,
            "covL": sum_cov / denom,
            "alpha": alpha,
            "invG": sum_invG / denom,
            "varG": sum_varG / denom,
            "covG": sum_covG / denom,
            
        }


    def evaluate(self, loader, mode, smoothing_save_dir= None):
        self.model.eval()
        total_ce = 0.0
        total_graphs = 0
        y_true, y_pred, y_probs = [], [], []


        with (torch.no_grad()):
            for data in loader:
                data = data.to(self.device)
                out, layer_nodes  = self.model(data)
                probs = torch.softmax(out, dim=1)
                preds = probs.argmax(dim=1).cpu().numpy()

                loss = self.criterion(out, data.y.to(out.device))
                ng = int(data.num_graphs)
                total_ce += float(loss) * ng
                total_graphs += ng

                y_true.extend(data.y.cpu().numpy())
                y_pred.extend(preds)
                # binary prob if C==2 else max prob
                if probs.shape[1] == 2:
                    y_probs.extend(probs[:, 1].cpu().numpy())
                else:
                    y_probs.extend(probs.max(dim=1).values.cpu().numpy())


            avg_loss = total_ce / max(1, total_graphs)
            acc = accuracy_score(y_true, y_pred)
            print(f"{mode.title()} accuracy: {acc:.4f}")


        return avg_loss, y_true, y_pred, y_probs



    def compute_vicreg_losses(self, z, gamma=1.0, eps=1e-4):
        batch_size, dim = z.size()
        if batch_size == 1:
            var_loss = torch.tensor(0.0, device=z.device)
            cov_loss = torch.tensor(0.0, device=z.device)
        else:
            std = torch.sqrt(z.var(dim=0) + eps)
            std = torch.clamp(std, min=eps)
            var_loss = torch.mean(F.relu(gamma - std))
            z = z - z.mean(dim=0)
            cov = (z.T @ z) / (batch_size - 1)
            cov = cov.fill_diagonal_(0)
            cov_loss = (cov ** 2).sum() / dim

        return var_loss, cov_loss

    def sample_equal_anchors(self,batch_vec, per_graph=256):
        device = self.device
        idxs = []
        B = int(batch_vec.max().item()) + 1
        for g in range(B):
            g_idx = (batch_vec == g).nonzero(as_tuple=False).squeeze(1)
            if g_idx.numel() == 0: continue
            k = min(per_graph, g_idx.numel())
            sel = g_idx[torch.randperm(g_idx.numel(), device=device)[:k]]
            idxs.append(sel)
        return torch.cat(idxs, dim=0)

    def _compute_loss_RF_VICReg(self, out, layer_nodes, data, alpha_global=0.1, alpha_local= 0.4, epoch_num=0):
        """
        RF-VICReg: align node embeddings at depth k=1 vs L=3 (before pooling),
        using VICReg invariance + variance floor + covariance decorrelation.
        """

        # # # --- schedule for alpha (cosine smooth scheduling) ---
        # alpha_min = 0.0001
        # warmup_epochs = 10
        # self.initialization_epochs = 2
        # if epoch_num <= self.initialization_epochs:
        #     current_alpha_local, current_alpha_global = 0.0, 0.0
        # else:
        #     t = min(1.0, epoch_num / warmup_epochs)
        #     current_alpha_local = alpha_min + (alpha_local - alpha_min) * 0.5 * (1 - math.cos(math.pi * t))
        #     current_alpha_global = alpha_min + (alpha_global - alpha_min) * 0.5 * (1 - math.cos(math.pi * t))


        # ----- For supervised only ------
        # current_alpha_local,current_alpha_global  = 0.0, 0.0

        
        #
        self.warmup_epochs = 20
        self.initialization_epochs = 2
        if epoch_num >= self.warmup_epochs:
            current_alpha_local = alpha_local
            current_alpha_global = alpha_global
        elif epoch_num <= self.initialization_epochs:
            current_alpha_local, current_alpha_global = 0.0, 0.0
        else:
            current_alpha_local = alpha_local * (epoch_num / self.warmup_epochs)
            current_alpha_global = alpha_global * (epoch_num / self.warmup_epochs)



        # --- classification loss on graph logits ---
        target = data.y.view(-1).long().to(self.device)
        class_loss = self.criterion(out, target)

        if current_alpha_local == 0.0:
            z = torch.tensor(0., device=self.device)
            return class_loss, class_loss, z, z, z, z, z, current_alpha_local, z, z, z

        # --- helpers (per-graph reductions) ---
        def per_graph_mean(vec: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            # vec: [N], b: [N] graph ids
            if vec.numel() == 0:
                return vec.new_tensor(0.0)
            G = int(b.max().item()) + 1
            sums = torch.zeros(G, device=vec.device).scatter_add_(0, b, vec)
            cnts = torch.zeros(G, device=vec.device).scatter_add_(0, b, torch.ones_like(vec, dtype=torch.float))
            return (sums / cnts.clamp_min(1)).mean()


        def vicreg_stats_per_graph(z: torch.Tensor, b: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4):
            # returns per-graph var/cov losses averaged across graphs
            if z.size(0) <= 1:
                zero = z.new_tensor(0.0)
                return zero, zero
            D = z.size(1)
            G = int(b.max().item()) + 1
            var_losses, cov_losses = [], []
            for g in range(G):
                zg = z[b == g]
                if zg.size(0) <= 1:
                    var_losses.append(zg.new_tensor(0.0))
                    cov_losses.append(zg.new_tensor(0.0))
                    continue
                std = torch.sqrt(zg.var(dim=0, unbiased=False) + eps).clamp_min(eps)
                var_losses.append(F.relu(gamma - std).mean())
                zc = zg - zg.mean(dim=0)
                cov = (zc.T @ zc) / (zg.size(0) - 1)
                cov.fill_diagonal_(0)
                cov_losses.append((cov ** 2).sum() / D)
            return torch.stack(var_losses).mean(), torch.stack(cov_losses).mean()

        # --- End helpers (per-graph reductions) ---


        # --- get short and long receptive-field node embeddings ---
        H_k = layer_nodes[0]  # [N_nodes_in_batch, hidden_dim]
        H_L = layer_nodes[len(layer_nodes)-1]  # [N_nodes_in_batch, hidden_dim]
        b = data.batch

        # -------------------- ADD: Global (graph-level) VICReg --------------------
        # 1) Pool node reps to graph-level for short and long views
        G_k = global_mean_pool(H_k, b)  # [B, hidden_dim] - short view graphs
        G_L = global_mean_pool(H_L, b)  # [B, hidden_dim] - long  view graphs

        # 2) Project with student global projectors (shared weights, both sides get gradients)
        ZgK = self.model.proj_global_short(G_k)  # short-global
        ZgL = self.model.proj_global_long(G_L)  # long-global

        inv_g = F.mse_loss(ZgL, ZgK)

        # Variance & Covariance (apply to each view, then average)
        var_gK, cov_gK = self.compute_vicreg_losses(ZgK, gamma=1.0)
        var_gL, cov_gL = self.compute_vicreg_losses(ZgL, gamma=1.0)
        var_g = 0.5 * (var_gK + var_gL)
        cov_g = 0.5 * (cov_gK + cov_gL)

        # ------------- END: global -----------------------------------------------------------



        # # Sample equal number of nodes from each graph:
        idx = self.sample_equal_anchors(data.batch, per_graph=256)  # or 128
        H_k = H_k[idx]
        H_L = H_L[idx]
        b = data.batch[idx]

        ZL_s = self.model.proj_long_nodes(H_L)  # long student
        ZL_s_pred = self.model.predictor_long(ZL_s)
        ZK_s = self.model.proj_short_nodes(H_k)  # short student
        ZK_s_pred = self.model.predictor_short(ZK_s)


        with torch.no_grad():
            ZK_t = self.model.proj_short_nodes_teacher(H_k)  # short teacher
            ZL_t = self.model.proj_long_nodes_teacher(H_L)  # long teacher



        inv_L_node = F.mse_loss(ZL_s_pred, ZK_t, reduction='none').mean(dim=1)  # [N]
        inv_K_node = F.mse_loss(ZK_s_pred, ZL_t, reduction='none').mean(dim=1)  # [N]
        inv_loss = 0.5 * (per_graph_mean(inv_L_node, b) + per_graph_mean(inv_K_node, b))

        # --- variance & covariance (per-graph stats) ---
        var_L, cov_L = vicreg_stats_per_graph(ZL_s, b, gamma=1.0)
        var_K, cov_K = vicreg_stats_per_graph(ZK_s, b, gamma=1.0)
        var_loss = 0.5 * (var_L + var_K)
        cov_loss = 0.5 * (cov_L + cov_K)


        lambda_inv = 25.0
        lambda_var = 25.0
        lambda_cov = 1.0

        lambda_inv_g = 25.0
        lambda_var_g = 25.0
        lambda_cov_g = 1.0

        vicreg_local = lambda_inv * inv_loss + lambda_var * var_loss + lambda_cov * cov_loss
        vicreg_global = lambda_inv_g * inv_g + lambda_var_g * var_g + lambda_cov_g * cov_g

        total = class_loss + current_alpha_local * vicreg_local + current_alpha_global * vicreg_global

        return total, class_loss, vicreg_local, vicreg_global, var_loss, cov_loss, inv_loss, current_alpha_local, inv_g, var_g,cov_g


    def _save_model(self):
        """Save the model

        Args:
            epoch (int): The current epoch
        """
        save_path = self.output_dir / 'Models'
        print(f"saving model to: {save_path}")
        if not save_path.exists():
            save_path.mkdir(parents=True)
        torch.save(self.model.state_dict(), save_path / "model.pt")

    def _save_state(self, epoch):
        """Save the model and optimizer states

        Args:
            epoch (int): The current epoch
        """
        print(f"saving model to: {self.save_path}")
        if not self.save_path.exists():
            self.save_path.mkdir(parents=True)
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.opt.state_dict(),
            "best_val_loss": self.best_val_loss
        }, self.save_path / f"checkpoint_{epoch}.pt")
