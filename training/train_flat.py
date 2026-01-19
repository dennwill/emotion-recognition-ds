from multimodal_base import (
    nn,
    torch,
    PretrainedBackbones,
    CONFIG,
    setup_data_and_train,
)

# ==========================================
# FLAT FUSION MODEL (The Baseline)
# ==========================================
class FlatFusionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbones = PretrainedBackbones()
        
        self.common_dim = CONFIG["common_dim"] # 512
        
        self.txt_proj = nn.Linear(self.backbones.text_dim, self.common_dim)   # 768 -> 512
        self.aud_proj = nn.Linear(self.backbones.audio_dim, self.common_dim) # 768 -> 512
        self.vid_proj = nn.Linear(self.backbones.video_dim, self.common_dim) # 512 -> 512
        
        self.dropout = nn.Dropout(0.3)
        self.layernorm = nn.LayerNorm(self.common_dim * 3)

        self.classifier = nn.Sequential(
            nn.Linear(self.common_dim * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids, mask, audio, video):
        t_raw = self.backbones.get_text_features(input_ids, mask)
        a_raw = self.backbones.get_audio_features(audio)
        v_raw = self.backbones.get_video_features(video)

        t = self.dropout(self.txt_proj(t_raw))
        a = self.dropout(self.aud_proj(a_raw))
        v = self.dropout(self.vid_proj(v_raw))
        
        fused = torch.cat((t, a, v), dim=1)

        fused = self.layernorm(fused)
        return self.classifier(fused)

if __name__ == "__main__":
    # ---------------------------------------------------------
    # OPTION A: START FRESH (DEFAULT)
    # ---------------------------------------------------------
    setup_data_and_train(
        FlatFusionModel, 
        "Flat Fusion (Baseline)", 
        "./data/improved_runs/flat_model.pth" # Saves to the improved folder
    )

    # ---------------------------------------------------------
    # OPTION B: RESUME TRAINING (Uncomment below to use)
    # ---------------------------------------------------------
    # checkpoint_to_load = "./data/improved_runs/flat_model_epoch_5.pth" (this is using epoch 5 as an example, you can adjust)
    
    # setup_data_and_train(
    #     FlatFusionModel, 
    #     "Flat Fusion (Resumed)", 
    #     "./data/improved_runs/flat_model.pth",
    #     resume_from=checkpoint_to_load, 
    #     start_epoch=5 # don't forget to change this, too
    # )
    # 