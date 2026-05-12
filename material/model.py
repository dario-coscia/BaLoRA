import torch 
import torch.nn as nn
import torch.nn.functional as F

from moftransformer.modules.vision_transformer_3d import VisionTransformer3D
from moftransformer.modules.cgcnn import GraphEmbeddings
from moftransformer.modules import objectives, heads

class MoFTransformer(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.max_grid_len = config["max_grid_len"]

        # graph embedding with_unique_atoms
        self.graph_embeddings = GraphEmbeddings(
            atom_fea_len=config["atom_fea_len"],
            nbr_fea_len=config["nbr_fea_len"],
            max_graph_len=config["max_graph_len"],
            hid_dim=config["hid_dim"],
            vis=False,
        )
        self.graph_embeddings.apply(objectives.init_weights)

        # token type embeddings
        self.token_type_embeddings = nn.Embedding(2, config["hid_dim"])
        self.token_type_embeddings.apply(objectives.init_weights)

        # set transformer
        self.transformer = VisionTransformer3D(
            img_size=config["img_size"],
            patch_size=config["patch_size"],
            in_chans=config["in_chans"],
            embed_dim=config["hid_dim"],
            depth=config["num_layers"],
            num_heads=config["num_heads"],
            mlp_ratio=config["mlp_ratio"],
            drop_rate=config["drop_rate"],
            mpp_ratio=config["mpp_ratio"],
        )

        # class token
        self.cls_embeddings = nn.Linear(1, config["hid_dim"])
        self.cls_embeddings.apply(objectives.init_weights)

        # volume token
        self.volume_embeddings = nn.Linear(1, config["hid_dim"])
        self.volume_embeddings.apply(objectives.init_weights)

        # pooler
        self.pooler = heads.Pooler(config["hid_dim"])
        self.pooler.apply(objectives.init_weights)

        # ===================== Downstream =====================
        hid_dim = config["hid_dim"]

        if config.get("load_path"):
            ckpt = torch.load(config["load_path"], map_location="cpu")
            state_dict = ckpt["state_dict"]
            self.load_state_dict(state_dict, strict=False)
            print(f"load model : {config['load_path']}")

        if config["task"] == "regression":
            self.head = heads.RegressionHead(hid_dim, config["n_targets"])
            self.head.apply(objectives.init_weights)
            self.mean = config["mean"]
            self.std = config["std"]

        if config["task"] == "classification":
            n_classes = config["n_classes"]
            self.head = heads.ClassificationHead(hid_dim, n_classes)
            self.head.apply(objectives.init_weights)


    def forward(self, batch):
        device = next(self.parameters()).device
        cif_id = batch["cif_id"]
        atom_num = batch["atom_num"]  # [N']
        nbr_idx = batch["nbr_idx"]  # [N', M]
        nbr_fea = batch["nbr_fea"]  # [N', M, nbr_fea_len]
        crystal_atom_idx = batch["crystal_atom_idx"]  # list [B]
        uni_idx = batch["uni_idx"]  # list [B]
        uni_count = batch["uni_count"]  # list [B]

        grid = batch["grid"]  # [B, C, H, W, D]
        volume = batch["volume"]  # list [B]

        moc = None

        # get graph embeds
        (
            graph_embeds,  # [B, max_graph_len, hid_dim],
            graph_masks,  # [B, max_graph_len],
            mo_labels,  # if moc: [B, max_graph_len], else: None
        ) = self.graph_embeddings(
            atom_num=atom_num,
            nbr_idx=nbr_idx,
            nbr_fea=nbr_fea,
            crystal_atom_idx=crystal_atom_idx,
            uni_idx=uni_idx,
            uni_count=uni_count,
            moc=moc,
        )
        # add class embeds to graph_embeds
        cls_tokens = torch.zeros(len(crystal_atom_idx)).to(graph_embeds)  # [B]
        cls_embeds = self.cls_embeddings(cls_tokens[:, None, None])  # [B, 1, hid_dim]
        cls_mask = torch.ones(len(crystal_atom_idx), 1).to(graph_masks)  # [B, 1]

        graph_embeds = torch.cat(
            [cls_embeds, graph_embeds], dim=1
        )  # [B, max_graph_len+1, hid_dim]
        graph_masks = torch.cat([cls_mask, graph_masks], dim=1)  # [B, max_graph_len+1]

        # get grid embeds
        (
            grid_embeds,  # [B, max_grid_len+1, hid_dim]
            grid_masks,  # [B, max_grid_len+1]
            grid_labels,  # [B, grid+1, C] if mask_image == True
        ) = self.transformer.visual_embed(
            grid,
            max_image_len=self.max_grid_len,
            mask_it=False,
        )

        # add volume embeds to grid_embeds
        volume = torch.FloatTensor(volume).to(grid_embeds)  # [B]
        volume_embeds = self.volume_embeddings(volume[:, None, None])  # [B, 1, hid_dim]
        volume_mask = torch.ones(volume.shape[0], 1).to(grid_masks)

        grid_embeds = torch.cat(
            [grid_embeds, volume_embeds], dim=1
        )  # [B, max_grid_len+2, hid_dim]
        grid_masks = torch.cat([grid_masks, volume_mask], dim=1)  # [B, max_grid_len+2]

        # add token_type_embeddings
        graph_embeds = graph_embeds + self.token_type_embeddings(
            torch.zeros_like(graph_masks, device=device).long()
        )
        grid_embeds = grid_embeds + self.token_type_embeddings(
            torch.ones_like(grid_masks, device=device).long()
        )

        co_embeds = torch.cat(
            [graph_embeds, grid_embeds], dim=1
        )  # [B, final_max_len, hid_dim]
        co_masks = torch.cat(
            [graph_masks, grid_masks], dim=1
        )  # [B, final_max_len, hid_dim]

        x = co_embeds

        attn_weights = []
        for i, blk in enumerate(self.transformer.blocks):
            x, _attn = blk(x, mask=co_masks)

        x = self.transformer.norm(x)
        graph_feats, grid_feats = (
            x[:, : graph_embeds.shape[1]],
            x[:, graph_embeds.shape[1] :],
        )  # [B, max_graph_len, hid_dim], [B, max_grid_len+2, hid_dim]

        cls_feats = self.pooler(x)  # [B, hid_dim]

        ret = {
            "graph_feats": graph_feats,
            "grid_feats": grid_feats,
            "cls_feats": cls_feats,
            "raw_cls_feats": x[:, 0],
            "graph_masks": graph_masks,
            "grid_masks": grid_masks,
            "grid_labels": grid_labels,  # if MPP, else None
            "mo_labels": mo_labels,  # if MOC, else None
            "cif_id": cif_id,
        }

        return ret

    def predict(self, batch):
        output = self(batch)
        predicted = self.head(output["cls_feats"])
        predicted = predicted * self.std + self.mean
        output["prediction"] = predicted
        return output

    def loss(self, batch):
        # predict
        output = self.predict(batch)
        # compute loss
        predicted = (output["prediction"] - self.mean) / self.std
        target = torch.tensor(batch["target"], device=predicted.device, dtype=predicted.dtype).reshape(predicted.shape)
        target = (target - self.mean) / self.std
        output["loss"] = F.l1_loss(predicted, target)
        return output


class AlphaHead(nn.Module):
    """Head that outputs positive coefficients using softplus activation"""
    def forward(self, x):
        # [batch, n_layers] -> [n_layers, batch]
        dims = list(range(x.dim()))
        new_order = [dims[-1]] + dims[:-1]
        x = x.permute(new_order)
        coeffs = torch.nn.functional.softplus(x).clip(min=0.001)
        return coeffs


class InferenceNetwork(nn.Module):

    def __init__(self, n_balora_layers, graph_embeddings, volume_embeddings):
        super().__init__()

        # graph embedding with_unique_atoms
        self.graph_embeddings = graph_embeddings
        self.volume_embeddings = volume_embeddings

        for param in graph_embeddings.parameters():
            param.requires_grad = False

        for param in volume_embeddings.parameters():
            param.requires_grad = False

        # MLP head: pooled graph + volume -> scalar score
        hid_dim = self.graph_embeddings.hid_dim
        self.head = nn.Sequential(
            nn.Linear(hid_dim, hid_dim // 2),
            nn.SiLU(),
            nn.Linear(hid_dim // 2, n_balora_layers),
        )
        self.head.apply(objectives.init_weights)
        self.alpha_head = AlphaHead()

    def forward(self, batch):
        # ---- graph embeddings ----
        graph_embeds, graph_masks, _ = self.graph_embeddings(
            atom_num         = batch["atom_num"],
            nbr_idx          = batch["nbr_idx"],
            nbr_fea          = batch["nbr_fea"],
            crystal_atom_idx = batch["crystal_atom_idx"],
            uni_idx          = batch["uni_idx"],
            uni_count        = batch["uni_count"],
            moc=None,
        )
        # graph_embeds: [B, max_graph_len, hid_dim]
        # graph_masks:  [B, max_graph_len]  (1 = real atom, 0 = padding)

        # ---- masked mean pool -> [B, hid_dim] ----
        mask = graph_masks.unsqueeze(-1)                          # [B, L, 1]
        graph_feats = (graph_embeds * mask).sum(1) / mask.sum(1)  # [B, hid_dim]

        # ---- volume embedding -> [B, hid_dim] ----
        volume = torch.FloatTensor(batch["volume"]).to(graph_feats)
        volume_feats = self.volume_embeddings(volume[:, None])    # [B, hid_dim]

        # ---- fuse & score ----
        x     = graph_feats + volume_feats                        # [B, hid_dim]
        score = self.head(x).squeeze(-1)                          # [B, n_balora_layers]

        return self.alpha_head(score)