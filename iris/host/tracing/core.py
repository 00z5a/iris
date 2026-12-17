# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Device-side tracing core: buffer allocation, capture, and export.
"""

import torch
import json
import pickle
import sys
import os
import socket

from iris.host.platform import hip
from .events import EVENT_NAMES


class Tracing:
    """
    Manages device-side event tracing for an Iris instance.

    Handles trace buffer allocation, event capture, and export to Perfetto format.
    """

    def __init__(self, iris_instance):
        """
        Initialize tracing manager.

        Args:
            iris_instance: Parent Iris instance
        """
        self.iris = iris_instance
        self.enabled = False
        self.max_events = 0
        self.trace_buffers = {}
        self.trace_counter = None

    def enable(self, max_events=1_000_000):
        """
        Enable device-side event tracing.

        Allocates trace buffers to store events recorded by DeviceContext.

        Args:
            max_events (int): Maximum number of events to record. Default: 1,000,000
        """
        self.enabled = True
        self.max_events = max_events

        device = self.iris.device

        # Allocate trace buffers (Structure of Arrays for better memory access)
        self.trace_buffers = {
            "event_id": torch.zeros(max_events, dtype=torch.int32, device=device),
            "pid": torch.zeros(max_events, dtype=torch.int32, device=device),
            "pid_m": torch.zeros(max_events, dtype=torch.int32, device=device),
            "pid_n": torch.zeros(max_events, dtype=torch.int32, device=device),
            "cur_rank": torch.zeros(max_events, dtype=torch.int32, device=device),
            "target_rank": torch.zeros(max_events, dtype=torch.int32, device=device),
            "xcc_id": torch.zeros(max_events, dtype=torch.int32, device=device),
            "cu_id": torch.zeros(max_events, dtype=torch.int32, device=device),
            "timestamp": torch.zeros(max_events, dtype=torch.int64, device=device),
            "address": torch.zeros(max_events, dtype=torch.int64, device=device),
            "duration_cycles": torch.zeros(max_events, dtype=torch.int64, device=device),
            "op_index": torch.zeros(max_events, dtype=torch.int32, device=device),
            "payload_size": torch.zeros(max_events, dtype=torch.int32, device=device),
        }

        # Atomic counter for event indexing
        self.trace_counter = torch.zeros(1, dtype=torch.int32, device=device)
        # Atomic counter for operation indexing (tracks operation order)
        self.op_index_counter = torch.zeros(1, dtype=torch.int32, device=device)

        self.iris.info(f"Device tracing enabled with max {max_events} events")

        # Rebuild the cached device context to include tracing fields
        self.iris._build_device_context()

    def reset(self):
        """
        Reset trace counter to start a new trace capture.

        Clears the event counter and operation index counter but keeps buffers allocated.
        """
        if not self.enabled:
            self.iris.warning("Tracing not enabled. Call tracing.enable() first.")
            return

        self.trace_counter.zero_()
        self.op_index_counter.zero_()
        self.iris.debug("Trace buffers reset")

    def _collect_system_metadata(self):
        """Collect system and GPU metadata."""
        # The rank is not a device index: a rank on a second host, or one given an explicit device, uses another GPU.
        gpu_id = self.iris.gpu_id
        try:
            device_name = torch.cuda.get_device_name(gpu_id)
        except Exception:
            device_name = "Unknown GPU"

        try:
            total_memory = torch.cuda.get_device_properties(gpu_id).total_memory
            total_memory_gb = total_memory / (1024**3)
        except Exception:
            total_memory_gb = 0

        return {
            "process_name": os.path.basename(sys.argv[0]) if sys.argv else "unknown",
            "command_line": " ".join(sys.argv),
            "hostname": socket.gethostname(),
            "gpu_device_name": device_name,
            "gpu_total_memory_gb": f"{total_memory_gb:.2f}",
            "gpu_arch": hip.get_arch_string(gpu_id),
            "gpu_cu_count": hip.get_cu_count(gpu_id),
            "gpu_num_xcc": hip.get_num_xcc(gpu_id),
            "rocm_version": hip.get_rocm_version(),
        }

    def _build_trace_events(self, num_events):
        """Build Perfetto trace events from captured data."""
        trace_events = []

        # Copy each buffer to the host once: .item() synchronizes with the GPU for every field of every event.
        columns = {name: buffer[:num_events].tolist() for name, buffer in self.trace_buffers.items()}

        for i in range(num_events):
            event_id = columns["event_id"][i]
            event_name = EVENT_NAMES.get(event_id, f"unknown_{event_id}")

            pid = columns["pid"][i]
            cur_rank = columns["cur_rank"][i]
            target_rank = columns["target_rank"][i]
            xcc_id = columns["xcc_id"][i]
            cu_id = columns["cu_id"][i]
            begin_ts = columns["timestamp"][i]
            end_ts = columns["duration_cycles"][i]

            # Compute duration (0 = instant event)
            duration_cycles = (end_ts - begin_ts) if end_ts > 0 else 0

            # Perfetto event structure
            perfetto_event = {
                "name": event_name,
                "cat": "iris",
                "ts": begin_ts,
                "pid": cur_rank,
                "tid": f"XCC{xcc_id}_CU{cu_id}",
                "args": {
                    "program_id": pid,
                    "pid_m": columns["pid_m"][i],
                    "pid_n": columns["pid_n"][i],
                    "target_rank": target_rank,
                    "address": hex(columns["address"][i]),
                    "xcc_id": xcc_id,
                    "cu_id": cu_id,
                    "op_index": columns["op_index"][i],
                    "payload_size": columns["payload_size"][i],
                },
            }

            # Duration event or instant event?
            if duration_cycles > 0:
                perfetto_event["ph"] = "X"  # Complete event
                perfetto_event["dur"] = duration_cycles
            else:
                perfetto_event["ph"] = "i"  # Instant event
                perfetto_event["s"] = "t"

            trace_events.append(perfetto_event)

        # Add metadata event for this rank
        metadata = {
            "name": "process_name",
            "ph": "M",
            "pid": self.iris.cur_rank,
            "args": {"name": f"Rank {self.iris.cur_rank}"},
        }
        trace_events.append(metadata)

        return trace_events

    def export(self, filename="trace.json", merge=False):
        """
        Export collected trace events to Perfetto/Chrome Trace Event Format.

        All timestamps are in raw cycles from s_memrealtime (100MHz constant clock).
        View the output at: https://ui.perfetto.dev

        Args:
            filename (str): Output JSON filename. Default: "trace.json"
            merge (bool): If True, rank 0 collects and merges traces from all ranks
                         with timestamp alignment. If False, each rank exports its own file.

        Returns:
            dict: Trace data (merged on rank 0 if merge=True, per-rank otherwise)
        """
        import torch.distributed as dist

        if not self.enabled:
            self.iris.warning("Tracing not enabled. Call tracing.enable() first.")
            return {}

        # Get actual event count
        num_events = min(self.trace_counter.item(), self.max_events)

        # Collect metadata
        system_metadata = self._collect_system_metadata()

        # Build trace events
        trace_events = self._build_trace_events(num_events)

        # Write per-rank file
        per_rank_data = {
            "traceEvents": trace_events,
            "displayTimeUnit": "ns",
            "metadata": {
                "schema_version": "1.2",
                "num_events": num_events,
                "rank": self.iris.cur_rank,
                "world_size": self.iris.num_ranks,
                "time_unit": "raw cycles (s_memrealtime @ 100MHz)",
                "fields": {
                    "name": "Event type name (e.g., 'put', 'get', 'load', 'store')",
                    "cat": "Event category (always 'iris')",
                    "ts": "Start timestamp in raw cycles",
                    "pid": "Process ID (current rank)",
                    "tid": "Thread ID (XCC{id}_CU{id})",
                    "ph": "Phase: 'X' for complete events, 'i' for instant events",
                    "dur": "Duration in cycles (only for complete events)",
                    "args": {
                        "program_id": "Triton program ID (block ID)",
                        "pid_m": "Program ID in M dimension",
                        "pid_n": "Program ID in N dimension",
                        "target_rank": "Target rank for the operation",
                        "address": "Memory address (hex) - min of address block",
                        "xcc_id": "XCC (chiplet) ID where event occurred",
                        "cu_id": "Compute Unit ID where event occurred",
                        "op_index": "Operation index (0, 1, 2, ...) - automatically tracked",
                        "payload_size": "Payload size in bytes - automatically calculated from mask and datatype",
                    },
                },
                **system_metadata,
            },
        }
        per_rank_filename = filename.replace(".json", f"_rank{self.iris.cur_rank}.json")
        with open(per_rank_filename, "w") as f:
            json.dump(per_rank_data, f, indent=2)
        self.iris.info(f"Exported rank {self.iris.cur_rank} trace to {per_rank_filename}")

        # If not merging, return per-rank data
        if not merge:
            return per_rank_data

        # Merging logic: serialize and gather events from all ranks
        events_bytes = pickle.dumps(trace_events)
        events_tensor = torch.ByteTensor(list(events_bytes)).cuda()

        # Gather event counts to rank 0
        event_counts = torch.tensor([len(events_bytes)], dtype=torch.int64, device="cuda")
        all_event_counts = [torch.zeros(1, dtype=torch.int64, device="cuda") for _ in range(self.iris.num_ranks)]
        dist.all_gather(all_event_counts, event_counts)

        # Synchronize before point-to-point communication to ensure proper ordering
        dist.barrier()

        # Rank 0: gather and merge all events
        if self.iris.cur_rank == 0:
            all_events = []

            for rank_id in range(self.iris.num_ranks):
                if rank_id == 0:
                    all_events.extend(trace_events)
                else:
                    recv_size = all_event_counts[rank_id].item()
                    recv_tensor = torch.zeros(recv_size, dtype=torch.uint8, device="cuda")
                    dist.recv(recv_tensor, src=rank_id)
                    recv_bytes = bytes(recv_tensor.cpu().numpy())
                    rank_events = pickle.loads(recv_bytes)
                    all_events.extend(rank_events)

            # Align timestamps: find minimum timestamp across all events
            all_timestamps = [e["ts"] for e in all_events if e.get("ph") != "M"]
            if all_timestamps:
                min_ts = min(all_timestamps)
                # Shift all timestamps to start from 0
                for event in all_events:
                    if event.get("ph") != "M":
                        event["ts"] = event["ts"] - min_ts

            merged_data = {
                "traceEvents": all_events,
                "displayTimeUnit": "ns",
                "metadata": {
                    "schema_version": "1.2",
                    "total_events": len(all_events),
                    "max_events": self.max_events,
                    "time_unit": "cycles (s_memrealtime @ 100MHz)",
                    "world_size": self.iris.num_ranks,
                    "timestamp_offset": min_ts if all_timestamps else 0,
                    "aligned": "minimum timestamp across all ranks",
                    "fields": {
                        "name": "Event type name (e.g., 'put', 'get', 'load', 'store')",
                        "cat": "Event category (always 'iris')",
                        "ts": "Start timestamp in raw cycles",
                        "pid": "Process ID (current rank)",
                        "tid": "Thread ID (XCC{id}_CU{id})",
                        "ph": "Phase: 'X' for complete events, 'i' for instant events",
                        "dur": "Duration in cycles (only for complete events)",
                        "args": {
                            "program_id": "Triton program ID (block ID)",
                            "pid_m": "Program ID in M dimension",
                            "pid_n": "Program ID in N dimension",
                            "target_rank": "Target rank for the operation",
                            "address": "Memory address (hex) - min of address block",
                            "xcc_id": "XCC (chiplet) ID where event occurred",
                            "cu_id": "Compute Unit ID where event occurred",
                            "op_index": "Operation index (0, 1, 2, ...) - automatically tracked",
                            "payload_size": "Payload size in bytes - automatically calculated from mask and datatype",
                        },
                    },
                    **system_metadata,
                },
            }

            # Write merged file
            with open(filename, "w") as f:
                json.dump(merged_data, f, indent=2)

            self.iris.info(f"Exported {len(all_events)} merged trace events to {filename} (aligned)")
            self.iris.info("View at: https://ui.perfetto.dev")

            return merged_data
        else:
            # Other ranks: send events to rank 0
            dist.send(events_tensor, dst=0)
            return {}
