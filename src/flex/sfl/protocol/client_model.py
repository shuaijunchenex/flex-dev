"""Assemble the model deployed for a particular split-learning client."""
from __future__ import annotations

import copy

from torch import nn


class SplitClientModel:
    """Provide an evaluation copy of the live front and the client's current rear."""

    def __init__(self, clients, server_vars, rear_state):
        if rear_state is None:
            raise ValueError("SplitClientModel requires the server's rear state")
        self.clients = clients
        self.server_vars = server_vars
        self.rear_state = rear_state

    def __call__(self, client_id) -> nn.Module:
        # Evaluation can move modules between devices or merge LoRA factors.
        front = copy.deepcopy(self.clients[client_id].node_var.model)
        rear = copy.deepcopy(self.server_vars.model)
        rear.load_state_dict(self.rear_state.state_for_eval(client_id))
        return nn.Sequential(front, rear)
