import torch
from torch import nn


class MemoryUpdater(nn.Module):
    def update_memory(self, unique_node_ids, unique_messages, timestamps):
        pass


class SequenceMemoryUpdater(MemoryUpdater):
    def __init__(self, memory, message_dimension, memory_dimension, device):
        super(SequenceMemoryUpdater, self).__init__()
        self.memory = memory
        self.layer_norm = torch.nn.LayerNorm(memory_dimension)
        self.message_dimension = message_dimension
        self.device = device

    def get_message_input(self, unique_node_ids, unique_messages):
        return unique_messages

    def update_state(self, state, unique_node_ids, unique_messages, timestamps):
        if len(unique_node_ids) == 0:
            return state
        indices = torch.as_tensor(
            unique_node_ids, dtype=torch.long, device=state.memory.device
        )
        timestamps = timestamps.to(state.last_update)
        assert (state.last_update[indices] <= timestamps).all().item(), \
            "Trying to update memory to time in the past"
        values = self.memory_updater(
            self.get_message_input(unique_node_ids, unique_messages),
            state.memory[indices],
        )
        return state._replace(
            memory=state.memory.index_copy(0, indices, values),
            last_update=state.last_update.index_copy(0, indices, timestamps),
            initialized=state.initialized.index_fill(0, indices, True),
        )

    def update_memory(self, unique_node_ids, unique_messages, timestamps):
        if len(unique_node_ids) <= 0:
            return
        last_updates = self.memory.get_last_update(unique_node_ids)
        assert (last_updates <= timestamps).all().item(), \
            "Trying to update memory to time in the past"

        memory = self.memory.get_memory(unique_node_ids)
        with torch.no_grad():
            self.memory.last_update[unique_node_ids] = timestamps

        # updated_memory = self.memory_updater(unique_messages, memory)
        updated_memory = self.memory_updater(
            self.get_message_input(unique_node_ids, unique_messages), memory
        )
        self.memory.set_memory(unique_node_ids, updated_memory)

    def get_updated_memory(self, unique_node_ids, unique_messages, timestamps):
        if len(unique_node_ids) <= 0:
            return (
                self.memory.get_all_memory(),
                self.memory.last_update.detach().clone()
            )

        last_updates = self.memory.get_last_update(unique_node_ids)
        assert (last_updates <= timestamps).all().item(), \
            "Trying to update memory to time in the past"

        updated_memory = self.memory.get_all_memory().clone()
        current_mem = updated_memory[unique_node_ids]
        updated_memory[unique_node_ids] = self.memory_updater(
            # unique_messages, current_mem
            self.get_message_input(unique_node_ids, unique_messages), current_mem
        )

        updated_last_update = self.memory.last_update.detach().clone()
        updated_last_update[unique_node_ids] = timestamps

        return updated_memory, updated_last_update


class GRUMemoryUpdater(SequenceMemoryUpdater):
    def __init__(self, memory, message_dimension, memory_dimension, device):
        super(GRUMemoryUpdater, self).__init__(
            memory, message_dimension, memory_dimension, device
        )
        if self.memory.use_window:
            self.memory_updater = nn.GRUCell(
                input_size=message_dimension,
                hidden_size=memory_dimension
            )
        else:
            self.memory_updater = nn.GRUCell(
                # input_size=message_dimension,
                input_size=message_dimension + memory_dimension,
                hidden_size=memory_dimension
            )

    def get_message_input(self, unique_node_ids, unique_messages):
        if self.memory.use_window:
            return unique_messages
        node_idxs = self.memory._node_indices(unique_node_ids)
        return torch.cat(
            [unique_messages, self.memory.initial_memory[node_idxs]], dim=-1
        )


class RNNMemoryUpdater(SequenceMemoryUpdater):
    def __init__(self, memory, message_dimension, memory_dimension, device):
        super(RNNMemoryUpdater, self).__init__(
            memory, message_dimension, memory_dimension, device
        )
        self.memory_updater = nn.RNNCell(
            input_size=message_dimension,
            hidden_size=memory_dimension
        )


class LSTMMemoryUpdater(SequenceMemoryUpdater):
    def __init__(self, memory, message_dimension, memory_dimension, device):
        super(LSTMMemoryUpdater, self).__init__(
            memory, message_dimension, memory_dimension, device
        )
        self.memory_updater = nn.LSTMCell(
            input_size=message_dimension,
            hidden_size=memory_dimension
        )


class TransformerMemoryUpdater(SequenceMemoryUpdater):
    def __init__(self, memory, message_dimension, memory_dimension, device):
        super(TransformerMemoryUpdater, self).__init__(
            memory, message_dimension, memory_dimension, device
        )
        self.memory_updater = nn.TransformerEncoderLayer(
            d_model=message_dimension,
            nhead=4
        )


def get_memory_updater(
    module_type, memory, message_dimension, memory_dimension, device
):
    if module_type == "gru":
        return GRUMemoryUpdater(
            memory, message_dimension, memory_dimension, device
        )
    elif module_type == "rnn":
        return RNNMemoryUpdater(
            memory, message_dimension, memory_dimension, device
        )
    elif module_type == "lstm":
        return LSTMMemoryUpdater(
            memory, message_dimension, memory_dimension, device
        )
    elif module_type == "transformer":
        return TransformerMemoryUpdater(
            memory, message_dimension, memory_dimension, device
        )
    else:
        raise ValueError(f"Memory updater {module_type} not implemented")
