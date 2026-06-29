import torch
import torch.nn as nn

class GeometryHyperNetwork(nn.Module):
    def __init__(self, num_prompts, dim, use_gate=True):
        super(GeometryHyperNetwork, self).__init__()
        self.num_prompts = num_prompts
        self.dim = dim
        self.use_gate = use_gate

        # Shared MLP encoder
        # Input: smpl_params of shape (Batch, 82) (72 pose + 10 shape)
        self.encoder = nn.Sequential(
            nn.Linear(82, 256),
            nn.ReLU(),
            nn.Linear(256, 512)
        )

        # Branch 1: Prompt Generation
        # Output shape (B, num_prompts, dim)
        self.prompt_gen = nn.Linear(512, num_prompts * dim)

        # Branch 2: Gate Generation (Uncertainty score alpha)
        # Output shape (B, num_prompts, 1)
        if self.use_gate:
            self.gate_gen = nn.Sequential(
                nn.Linear(512, num_prompts),
                nn.Sigmoid()
            )

        # Learnable static prompts
        # Shape (1, num_prompts, dim)
        self.static_prompts = nn.Parameter(torch.randn(1, num_prompts, dim))
        # Initialize static prompts
        nn.init.xavier_uniform_(self.static_prompts)

    def forward(self, smpl_params):
        """
        Args:
            smpl_params: (Batch, 82) tensor containing 72 pose + 10 shape parameters
        Returns:
            final_prompts: (Batch, num_prompts, dim)
        """
        batch_size = smpl_params.size(0)
        
        # Encode SMPL parameters
        features = self.encoder(smpl_params) # (Batch, 512)

        # Generate dynamic prompts
        dynamic_prompts_flat = self.prompt_gen(features) # (Batch, num_prompts * dim)
        dynamic_prompts = dynamic_prompts_flat.view(batch_size, self.num_prompts, self.dim) # (Batch, num_prompts, dim)

        if self.use_gate:
            # Generate gates
            gates_flat = self.gate_gen(features) # (Batch, num_prompts)
            gates = gates_flat.view(batch_size, self.num_prompts, 1) # (Batch, num_prompts, 1)

            # Fusion: Gate * Dynamic + (1 - Gate) * Static
            final_prompts = gates * dynamic_prompts + (1 - gates) * self.static_prompts
        else:
            # No gating: Just use dynamic prompts (Innovation 1 only)
            # Or should it be Dynamic + Static?
            # "Geometry-Injected Hyper-Prompting" usually implies the dynamic part is the key.
            # If we don't use the gate, we might just use the dynamic prompts directly.
            # But to keep the capacity similar, maybe we should just return dynamic_prompts.
            final_prompts = dynamic_prompts

        return final_prompts
