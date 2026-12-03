import torch
from torch import nn
from collections import defaultdict
from typing import NamedTuple


class MemoryState(NamedTuple):

    memory: torch.Tensor
    last_update: torch.Tensor
    initialized: torch.Tensor
    messages: dict


class Memory(nn.Module):
    def __init__(self, n_nodes, memory_dimension, input_dimension,
                 message_dimension=None, device="cpu", combination_method='sum',
                 use_window=False):
        super(Memory, self).__init__()
        self.n_nodes = n_nodes
        self.memory_dimension = memory_dimension
        self.input_dimension = input_dimension
        self.message_dimension = message_dimension
        self.device = device
        self.combination_method = combination_method
        self.use_window = bool(use_window)
        self.initial_memory = nn.Parameter(
            torch.empty(self.n_nodes, self.memory_dimension, device=self.device)
        )
        nn.init.normal_(self.initial_memory, std=0.01)
        with torch.no_grad():
            self.initial_memory[0].zero_()
        self.register_buffer(
            "memory", torch.zeros(self.n_nodes, self.memory_dimension, device=self.device)
        )
        self.register_buffer(
            "last_update", torch.zeros(self.n_nodes, device=self.device)
        )
        self.register_buffer(
            "initialized", torch.zeros(self.n_nodes, dtype=torch.bool, device=self.device)
        )
        self.__init_memory__()

    def __init_memory__(self):
        # self.memory = nn.Parameter(torch.zeros((self.n_nodes, self.memory_dimension)).to(self.device),
        #                        requires_grad=False)
        # self.last_update = nn.Parameter(torch.zeros(self.n_nodes).to(self.device),
        #                                 requires_grad=False)
        with torch.no_grad():
            if self.use_window:
                self.memory = torch.zeros_like(self.memory)
            else:
                self.memory.zero_()
            self.last_update.zero_()
            self.initialized.zero_()

        self.messages = defaultdict(list)

    def _node_indices(self, node_idxs):
        return torch.as_tensor(
            node_idxs, dtype=torch.long, device=self.memory.device
        )

    def initialize_state(self):
        # Clone keeps the path to initial_memory and owns the boundary storage.
        return MemoryState(
            self.initial_memory.clone(), torch.zeros_like(self.last_update),
            torch.zeros_like(self.initialized), {},
        )

    def install_evaluation_state(self, state):
        self.memory = state.memory.detach().clone()
        self.last_update = state.last_update.detach().clone()
        self.initialized = state.initialized.clone()
        self.messages = defaultdict(list, {
            node: [(message.detach().clone(), timestamp.detach().clone())
                   for message, timestamp in messages]
            for node, messages in state.messages.items()
        })

    def store_raw_messages(self, nodes, node_id_to_messages):
        for node in nodes:
            self.messages[node].extend(node_id_to_messages[node])

    def get_memory(self, node_idxs):
        node_idxs = self._node_indices(node_idxs)
        # return self.memory[node_idxs, :]
        return torch.where(
            self.initialized[node_idxs, None].clone(),
            self.memory[node_idxs, :],
            self.initial_memory[node_idxs, :]
        )

    def get_all_memory(self):
        # return self.memory
        return torch.where(
            self.initialized[:, None].clone(), self.memory, self.initial_memory
        )

    def set_memory(self, node_idxs, values):
        node_idxs = self._node_indices(node_idxs)
        if self.use_window and torch.is_grad_enabled():
            # self.memory[node_idxs, :] = values.detach()
            self.memory = self.memory.index_copy(0, node_idxs, values)
            with torch.no_grad():
                self.initialized[node_idxs] = True
            return
        with torch.no_grad():
            # self.memory[node_idxs, :] = values.detach()
            self.memory[node_idxs, :] = values.detach()
            self.initialized[node_idxs] = True

    def get_last_update(self, node_idxs):
        return self.last_update[node_idxs]

    def backup_memory(self):
        messages_clone = {}
        for k, v in self.messages.items():
            messages_clone[k] = [(x[0].clone(), x[1].clone()) for x in v]

        return (
            self.memory.detach().clone(),
            self.last_update.detach().clone(),
            messages_clone,
            self.initialized.clone()
        )

    def restore_memory(self, memory_backup):
        if self.use_window:
            self.memory = self.memory.detach()
        with torch.no_grad():
            self.memory.copy_(memory_backup[0])
            self.last_update.copy_(memory_backup[1])
            self.initialized.copy_(memory_backup[3])

        self.messages = defaultdict(list)
        for k, v in memory_backup[2].items():
            self.messages[k] = [(x[0].clone(), x[1].clone()) for x in v]

    def detach_memory(self):
        if self.use_window:
            self.memory = self.memory.detach()
        for k, v in self.messages.items():
            new_node_messages = []
            for message in v:
                new_node_messages.append((message[0].detach(), message[1]))
            self.messages[k] = new_node_messages

    def clear_messages(self, nodes):
        for node in nodes:
            self.messages[node] = []



class TrainableMemory(nn.Module):
    def __init__(self, n_nodes, memory_dimension, device="cpu"):
        super().__init__()
        self.n_nodes = n_nodes
        self.memory_dimension = memory_dimension
        self.device = device
        self.memory = nn.Parameter(
            torch.empty(n_nodes, memory_dimension, device=device)
        )
        nn.init.xavier_uniform_(self.memory)
        with torch.no_grad():
            self.memory[0].zero_()

        self.last_update = torch.nn.Parameter(
            torch.zeros(n_nodes, dtype=torch.long, device=device),
            requires_grad=False
        )
        # self.messages = defaultdict(list)

    def __init__memory(self):
        with torch.no_grad():
            self.last_update.zero_()
        # self.messages = defaultdict(list)

    def _node_indices(self, node_idxs):
        return torch.as_tensor(
            node_idxs, dtype=torch.long, device=self.memory.device
        )

    def get_memory(self, node_idxs):
        node_idxs = self._node_indices(node_idxs)
        return self.memory[node_idxs, :]

    def get_all_memory(self):
        return self.memory

    def get_last_update(self, node_idxs):
        node_idxs = self._node_indices(node_idxs)
        return self.last_update[node_idxs]

    def set_memory(self, node_idxs, values):
        pass

    def store_raw_messages(self, nodes, node_id_to_messages):
        pass

    def backup_memory(self):
        return self.last_update.detach().clone()

    def restore_memory(self, memory_backup):
        if memory_backup is not None:
            with torch.no_grad():
                self.last_update.copy_(memory_backup)

    def detach_memory(self):
        pass

    def clear_messages(self, nodes):
        pass
