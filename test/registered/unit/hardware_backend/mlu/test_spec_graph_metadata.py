"""Speculative graph metadata matches eager planning without changing addresses."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.mlu.attention.base_backend import MLUAttentionBackend
from sglang.srt.hardware_backend.mlu.attention.metadata import build_forward_metadata
from sglang.srt.hardware_backend.mlu.attention.multi_step_backend import (
    MLUMultiStepDraftBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def make_backend():
    backend = MLUAttentionBackend()
    backend.device = "cpu"
    backend.page_size = 16
    backend.max_context_len = 32
    # The request pool reserves slots beyond model context for speculative rounds.
    backend.req_to_token = torch.arange(4 * 64, dtype=torch.int32).reshape(4, 64)
    backend.req_to_token[0].zero_()
    return backend


def make_batch(mode, bs, width):
    return SimpleNamespace(
        forward_mode=mode,
        batch_size=bs,
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
        seq_lens=torch.tensor([width, 27, 43, 59][:bs], dtype=torch.int64),
        spec_info=SimpleNamespace(
            tree_topk=1, draft_token_num=width, num_tokens_per_req=width
        ),
    )


class TestMLUSpecGraphMetadata(CustomTestCase):
    def test_graph_plans_match_eager_across_modes_and_replays(self):
        backend = make_backend()
        backend.init_cuda_graph_state(max_bs=4, max_num_tokens=16)
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            for bs in (1, 2, 4):
                with self.subTest(mode=mode, bs=bs):
                    batch = make_batch(mode, bs, 4)
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                    meta = backend.forward_metadata
                    addresses = (meta.block_tables.data_ptr(), meta.seq_lens.data_ptr())
                    for replay in range(3):
                        original_lengths = batch.seq_lens.clone()
                        backend.init_forward_metadata_out_graph(batch)
                        backend.init_forward_metadata_in_graph(batch)
                        expected = build_forward_metadata(
                            batch,
                            backend.req_to_token,
                            backend.page_size,
                            backend.max_context_len,
                        )
                        torch.testing.assert_close(
                            meta.block_tables, expected.block_tables
                        )
                        torch.testing.assert_close(meta.seq_lens, expected.seq_lens)
                        torch.testing.assert_close(batch.seq_lens, original_lengths)
                        self.assertEqual(meta.is_speculative, expected.is_speculative)
                        self.assertEqual(meta.max_seq_len_kv, expected.max_seq_len_kv)
                        self.assertIs(backend.forward_metadata, meta)
                        self.assertEqual(
                            addresses,
                            (meta.block_tables.data_ptr(), meta.seq_lens.data_ptr()),
                        )
                        # A new request slot and a new page map must be read on replay.
                        batch.req_pool_indices.add_(1).remainder_(4)
                        batch.seq_lens.add_(1)
                        backend.req_to_token[1:].add_(16)

    def test_draft_extend_padding_has_positive_context_lengths(self):
        backend = make_backend()
        backend.init_cuda_graph_state(max_bs=4, max_num_tokens=16)
        fill = backend.get_cuda_graph_seq_len_fill_value()
        self.assertEqual(fill, 4)
        batch = make_batch(ForwardMode.DRAFT_EXTEND_V2, 4, 4)
        batch.seq_lens.fill_(fill)
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        backend.init_forward_metadata_in_graph(batch)
        torch.testing.assert_close(
            backend.forward_metadata.seq_lens,
            torch.tensor([1, 2, 3, 4] * 4, dtype=torch.int32),
        )

    def test_decode_retains_reserved_context_and_one_token_padding(self):
        backend = make_backend()
        backend.init_cuda_graph_state(max_bs=4, max_num_tokens=4)
        self.assertEqual(backend.get_cuda_graph_seq_len_fill_value(), 1)
        batch = make_batch(ForwardMode.DECODE, 2, 1)
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        backend.init_forward_metadata_in_graph(batch)
        self.assertEqual(backend.forward_metadata.block_tables.shape, (2, 4))
        self.assertEqual(backend.forward_metadata.max_seq_len_kv, 64)

    def test_multi_step_replay_offsets_do_not_accumulate(self):
        wrapper = MLUMultiStepDraftBackend.__new__(MLUMultiStepDraftBackend)
        wrapper.topk = 1
        wrapper.speculative_num_steps = 4
        wrapper.attn_backends = [make_backend() for _ in range(3)]
        wrapper.init_cuda_graph_state(max_bs=2, max_num_tokens=2)
        batch = make_batch(ForwardMode.DECODE, 2, 1)
        wrapper.init_forward_metadata_out_graph(batch, in_capture=True)
        addresses = [
            b.forward_metadata.seq_lens.data_ptr() for b in wrapper.attn_backends
        ]
        self.assertEqual(len(set(addresses)), 3)
        for lengths in ([4, 27], [19, 38], [1, 59], [4, 27]):
            batch.seq_lens.copy_(torch.tensor(lengths))
            wrapper.init_forward_metadata_out_graph(batch)
            wrapper.init_forward_metadata_in_graph(batch)
            for i, backend in enumerate(wrapper.attn_backends):
                torch.testing.assert_close(
                    backend.forward_metadata.seq_lens,
                    torch.tensor(lengths, dtype=torch.int32) + i + 1,
                )
                self.assertEqual(
                    backend.forward_metadata.seq_lens.data_ptr(), addresses[i]
                )
            self.assertEqual(batch.seq_lens.tolist(), lengths)


if __name__ == "__main__":
    unittest.main()
