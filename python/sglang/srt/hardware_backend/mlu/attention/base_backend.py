"""Shared decode and linear-chain speculative graph metadata for MLU attention."""

from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.mlu.attention.metadata import ForwardMetadata
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class MLUAttentionBackend(AttentionBackend):
    metadata_cls: type[ForwardMetadata] = ForwardMetadata

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        # Include the request pool's reserved speculative slots past model context.
        self.graph_context_len = self.req_to_token.shape[1]
        max_pages = (self.graph_context_len + self.page_size - 1) // self.page_size
        self.graph_tokens_per_req = max_num_tokens // max_bs
        # Graphs run serially and share buffers across captured batch sizes.
        # Verify/extend expand each request into one cached-attention row per token.
        self.decode_cuda_graph_metadata = {
            "block_tables": torch.empty(
                (max_num_tokens, max_pages),
                dtype=self.req_to_token.dtype,
                device=self.device,
            ),
            "request_block_tables": torch.empty(
                (max_bs, max_pages),
                dtype=self.req_to_token.dtype,
                device=self.device,
            ),
            "seq_lens": torch.empty(
                max_num_tokens, dtype=torch.int32, device=self.device
            ),
            "token_offsets": torch.arange(
                1, self.graph_tokens_per_req + 1, dtype=torch.int32, device=self.device
            ),
        }

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        # Eager DP attention also uses this value when padding requests.
        # Draft extend subtracts the full query width from these synthetic lengths.
        return getattr(self, "graph_tokens_per_req", 1)

    @staticmethod
    def _graph_query_width(forward_batch: "ForwardBatch") -> int:
        mode = forward_batch.forward_mode
        if mode.is_decode():
            return 1
        if mode.is_target_verify():
            return forward_batch.spec_info.draft_token_num
        if mode.is_draft_extend_v2():
            return forward_batch.spec_info.num_tokens_per_req
        raise NotImplementedError(f"Unsupported MLU graph attention mode: {mode}")

    def init_forward_metadata_out_graph(
        self,
        forward_batch: "ForwardBatch",
        in_capture: bool = False,
    ) -> None:
        """Bind persistent metadata without replacing captured tensor addresses."""
        mode = forward_batch.forward_mode
        if mode.is_idle():
            return
        bs = forward_batch.batch_size
        width = self._graph_query_width(forward_batch)
        key = (mode, bs, width)
        if in_capture:
            rows = bs * width
            self.decode_cuda_graph_metadata[key] = self.metadata_cls(
                block_tables=self.decode_cuda_graph_metadata["block_tables"][:rows],
                seq_lens=self.decode_cuda_graph_metadata["seq_lens"][:rows],
                max_seq_len_kv=self.graph_context_len,
                is_speculative=not mode.is_decode(),
            )
        self.forward_metadata = self.decode_cuda_graph_metadata[key]

    def init_forward_metadata_in_graph(self, forward_batch: "ForwardBatch") -> None:
        """Record fixed-shape metadata updates before attention."""
        if forward_batch.forward_mode.is_idle():
            return

        meta = self.forward_metadata
        bs = forward_batch.batch_size
        width = self._graph_query_width(forward_batch)
        request_tables = (
            self.decode_cuda_graph_metadata["request_block_tables"][:bs]
            if meta.is_speculative
            else meta.block_tables
        )
        torch.index_select(
            self.req_to_token[:, : self.graph_context_len : self.page_size],
            0,
            forward_batch.req_pool_indices,
            out=request_tables,
        )
        request_tables.div_(self.page_size, rounding_mode="floor")
        if meta.is_speculative:
            meta.block_tables.view(bs, width, -1).copy_(request_tables[:, None, :])
            torch.add(
                forward_batch.seq_lens[:, None],
                self.decode_cuda_graph_metadata["token_offsets"][:width],
                out=meta.seq_lens.view(bs, width),
            )
            if forward_batch.forward_mode.is_draft_extend_v2():
                meta.seq_lens.sub_(width)
        else:
            meta.seq_lens.copy_(forward_batch.seq_lens)
