from multimodal_base import (
    nn,
    torch,
    PretrainedBackbones,
    CONFIG,
    setup_data_and_train,
)

# ==========================================
# 1. NEW: GATED ATTENTION UNIT
# ==========================================
class GatedAttentionFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Tanh(),
            nn.Linear(dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x1, x2):
        combined = torch.cat((x1, x2), dim=1)
        gate = self.attn(combined) 
        return x1 + (gate * x2)

# ==========================================
# 2. HIERARCHICAL FUSION MODEL
# ==========================================
class HierarchicalFusionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbones = PretrainedBackbones()
        
        self.common_dim = CONFIG["common_dim"] 
        
        self.txt_proj = nn.Linear(self.backbones.text_dim, self.common_dim)
        self.aud_proj = nn.Linear(self.backbones.audio_dim, self.common_dim)
        self.vid_proj = nn.Linear(self.backbones.video_dim, self.common_dim)
        
        self.dropout = nn.Dropout(0.3)
        self.layernorm = nn.LayerNorm(self.common_dim)

        self.audio_gate = GatedAttentionFusion(self.common_dim)
        self.video_gate = GatedAttentionFusion(self.common_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(self.common_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids, mask, audio, video):
        # 1. Features
        t = self.dropout(self.txt_proj(self.backbones.get_text_features(input_ids, mask)))
        a = self.dropout(self.aud_proj(self.backbones.get_audio_features(audio)))
        v = self.dropout(self.vid_proj(self.backbones.get_video_features(video)))
        
        # 2. Hierarchical Attention Fusion
        # Fuse Text + Audio (Text is anchor)
        l1 = self.layernorm(self.audio_gate(t, a))
        
        # Fuse (Text+Audio) + Video
        l2 = self.layernorm(self.video_gate(l1, v))
        
        return self.classifier(l2)

if __name__ == "__main__":
    # ---------------------------------------------------------
    # OPTION A: START FRESH (DEFAULT)
    # ---------------------------------------------------------
    setup_data_and_train(
        HierarchicalFusionModel, 
        "Hierarchical Fusion (Improved)", 
        "./data/improved_runs/hier_model.pth"
    )

    # ---------------------------------------------------------
    # OPTION B: RESUME TRAINING (Uncomment below to use)
    # ---------------------------------------------------------

    # checkpoint_to_load = "./data/improved_runs/hier_model_epoch_5.pth" (this is using epoch 5 as an example, you can adjust)
    
    # setup_data_and_train(
    #     HierarchicalFusionModel, 
    #     "Hierarchical Fusion (Resumed)", 
    #     "./data/improved_runs/hier_model.pth", # Keep this same to overwrite/continue
    #     resume_from="./data/improved_runs/hier_model_epoch_3.pth", 
    #     start_epoch=3 # don't forget to change this, too
    # )