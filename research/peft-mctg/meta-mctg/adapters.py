import torch
import torch.nn as nn
from transformers.activations import ACT2FN

import math


class Adapter(nn.Module):
    def __init__(self, hidden_size, reduction_factor, adapter_activation='relu', dropout=0.1,adapter_ln=False):
        super(Adapter, self).__init__()
        # Calculate bottleneck size based on the reduction factor
        bottleneck_size = hidden_size // reduction_factor
        
        # Define the adapter layers
        self.down_proj = nn.Linear(hidden_size, bottleneck_size)
        self.activation = ACT2FN[adapter_activation]
        self.up_proj = nn.Linear(bottleneck_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hidden_size) if adapter_ln else None

    def forward(self, x):
        adapter_output = self.down_proj(x)
        adapter_output = self.activation(adapter_output)
        adapter_output = self.dropout(adapter_output)
        adapter_output = self.up_proj(adapter_output)
        # scale adapter output addition (maybe better to just give weight 0.1,0.5 or something to regularize)
        if self.ln is not None:
            adapter_output = self.ln(adapter_output)
            
        output = x + adapter_output
        
             
        return output
class LoRA(nn.Module):
    def __init__(self, input_dim, output_dim, rank=4, alpha=1.0, dropout_a=0.0,dropout_b=0.0):
        super(LoRA, self).__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = self.alpha / self.rank
        self.dropout_a = nn.Dropout(dropout_a)
        self.dropout_b = nn.Dropout(dropout_b)

        # LoRA parameters
        self.A = nn.Parameter(torch.zeros(input_dim, rank))
        self.B = nn.Parameter(torch.zeros(rank, output_dim))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        # Apply LoRA update
        return self.scaling * (x @ self.dropout_a(self.A) @ self.dropout_b(self.B))

class SSFModule(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.bias = nn.Parameter(torch.zeros(size))

        # init params like in paper repo
        nn.init.normal_(self.weight, mean=1.0, std=0.02)
        nn.init.normal_(self.bias, mean=0.0, std=0.02)

    def forward(self, x):
        return self.weight * x + self.bias
    
    
# hypernetwork adapter?

# Feature-wise Linear Modulation?
"""class FilmAdapter(nn.Module):
    def __init__(self, hidden_size, adapter_size, adapter_activation='relu'):
        super(Adapter, self).__init__()
        self.down_proj = nn.Linear(hidden_size, adapter_size)
        self.activation = ACT2FN[adapter_activation]
        self.up_proj = nn.Linear(adapter_size, hidden_size)
        self.dropout = nn.Dropout(0.1)
        # Modulation layers
        self.modulation_layer = nn.Linear(hidden_size, adapter_size * 2)  # For gamma and beta

    def forward(self, x, attr_embed):
        # x: [batch_size, seq_length, hidden_size]
        # attr_embed: [batch_size, hidden_size]

        adapter_output = self.down_proj(x)  # [batch_size, seq_length, adapter_size]

        # Compute gamma and beta from attr_embed
        modulation_params = self.modulation_layer(attr_embed)  # [batch_size, adapter_size * 2]
        gamma, beta = modulation_params.chunk(2, dim=-1)  # Each is [batch_size, adapter_size]
        gamma = gamma.unsqueeze(1)  # [batch_size, 1, adapter_size]
        beta = beta.unsqueeze(1)    # [batch_size, 1, adapter_size]

        # Apply modulation
        adapter_output = gamma * adapter_output + beta  # Element-wise multiplication and addition

        adapter_output = self.activation(adapter_output)
        adapter_output = self.dropout(adapter_output)
        adapter_output = self.up_proj(adapter_output)
        return x + adapter_output  # Residual connection"""

"""
class Adapter(nn.Module):
    def __init__(self, hidden_size, adapter_size, adapter_activation='relu',dropout=0.1):
        super(Adapter, self).__init__()
        self.down_proj = nn.Linear(hidden_size, adapter_size)
        self.activation = ACT2FN[adapter_activation]
        self.up_proj = nn.Linear(adapter_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        adapter_output = self.down_proj(x)
        adapter_output = self.activation(adapter_output)
        adapter_output = self.dropout(adapter_output)
        adapter_output = self.up_proj(adapter_output)
        return x + adapter_output  # Residual connection
"""