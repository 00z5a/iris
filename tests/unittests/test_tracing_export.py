# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from iris.host.tracing.core import Tracing

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

# Three recorded events and one stale slot past the counter that must not be exported.
RECORDED = {
    "event_id": [1, 999, 0, 3],
    "pid": [7, 8, 9, 1],
    "pid_m": [2, 0, 1, 1],
    "pid_n": [3, 0, 2, 1],
    "cur_rank": [1, 1, 1, 1],
    "target_rank": [0, 1, 0, 1],
    "xcc_id": [5, 0, 7, 1],
    "cu_id": [37, 1, 2, 1],
    "timestamp": [1000, 2000, 2**40 + 5, 1],
    "address": [0x7F0012345678, 0, 0x1000, 1],
    "duration_cycles": [1250, 0, 2**40 + 9, 1],
    "op_index": [4, 5, 6, 1],
    "payload_size": [256, 0, 4, 1],
}


def _tracing(device):
    def noop(*args, **kwargs):
        pass

    tracing = Tracing(
        SimpleNamespace(device=device, cur_rank=1, info=noop, warning=noop, debug=noop, _build_device_context=noop)
    )
    tracing.enable(max_events=4)
    for name, values in RECORDED.items():
        buffer = tracing.trace_buffers[name]
        buffer.copy_(torch.tensor(values, dtype=buffer.dtype))
    return tracing


def _args(i):
    return {
        "program_id": RECORDED["pid"][i],
        "pid_m": RECORDED["pid_m"][i],
        "pid_n": RECORDED["pid_n"][i],
        "target_rank": RECORDED["target_rank"][i],
        "address": hex(RECORDED["address"][i]),
        "xcc_id": RECORDED["xcc_id"][i],
        "cu_id": RECORDED["cu_id"][i],
        "op_index": RECORDED["op_index"][i],
        "payload_size": RECORDED["payload_size"][i],
    }


@pytest.mark.parametrize("device", DEVICES)
def test_trace_events_hold_the_recorded_fields(device):
    events = _tracing(device)._build_trace_events(3)

    assert events == [
        {
            "name": "store",
            "cat": "iris",
            "ts": 1000,
            "pid": 1,
            "tid": "XCC5_CU37",
            "args": _args(0),
            "ph": "X",
            "dur": 250,
        },
        {
            "name": "unknown_999",
            "cat": "iris",
            "ts": 2000,
            "pid": 1,
            "tid": "XCC0_CU1",
            "args": _args(1),
            "ph": "i",
            "s": "t",
        },
        {
            "name": "load",
            "cat": "iris",
            "ts": 2**40 + 5,
            "pid": 1,
            "tid": "XCC7_CU2",
            "args": _args(2),
            "ph": "X",
            "dur": 4,
        },
        {"name": "process_name", "ph": "M", "pid": 1, "args": {"name": "Rank 1"}},
    ]


@pytest.mark.parametrize("device", DEVICES)
def test_trace_events_read_each_buffer_once_not_once_per_event(device, monkeypatch):
    # Each read of a GPU tensor waits for the device; one per field per event made a full export take minutes.
    tracing = _tracing(device)
    tolist = torch.Tensor.tolist
    reads = []

    def counted_tolist(self):
        reads.append(self.numel())
        return tolist(self)

    def read_one_value(self, *args):
        pytest.fail("trace export read one event field at a time")

    monkeypatch.setattr(torch.Tensor, "tolist", counted_tolist)
    for name in ("item", "__int__", "__index__"):
        monkeypatch.setattr(torch.Tensor, name, read_one_value)

    assert len(tracing._build_trace_events(3)) == 4
    assert reads == [3] * len(tracing.trace_buffers)
