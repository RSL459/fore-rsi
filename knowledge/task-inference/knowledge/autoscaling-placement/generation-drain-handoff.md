<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Preserve Active Generations Through Draining and State Handoff

Terminating an inference replica immediately during scale-down aborts in-flight multi-minute reasoning streams and discards warm key-value (KV) caches, whereas uncoordinated Kubernetes grace periods continue admitting new routed requests onto retiring GPUs. Sequencing admission closure, acknowledged frontend route withdrawal, bounded generation draining, and explicit migration or replay contracts retires capacity cleanly without dropping active user streams. Analytical migration bounds, Token-service-share Rebalancing Engine (TRE) hot-switch evaluations, and upstream source analysis of NVIDIA Dynamo, AIBrix, and vLLM Production Stack clarify safe retirement semantics.

## Motivation

Long-output workloads (such as chain-of-thought reasoning, multi-file code synthesis, and agentic tool loops) routinely keep individual decode streams active on a GPU replica for one to five minutes. When traffic subsides or a multi-model controller rebalances GPUs toward a hotter model, naively killing a pod mid-stream severs active HTTP/SSE connections, wastes all compute already spent on partial generations, and forces clients into expensive cold retries.

Simply setting a static `terminationGracePeriodSeconds` timer in Kubernetes does not solve the race: if gateway routers poll endpoint lists asynchronously every few seconds, frontends keep dispatching brand-new requests to the dying worker after shutdown has already started. Furthermore, offloading prefix blocks to a shared cache store does not create a resumable active-request checkpoint because an active stream also depends on exact generated token positions, pseudorandom sampling state, speculative-draft buffers, and live client connection ownership.

## Principles and Analysis

Race-free worker retirement requires enforcing a strict causal order: close local worker admission first, publish route withdrawal second, wait until every live gateway frontend acknowledges the updated endpoint generation third, and only then wait for already-accepted requests to drain toward zero. Attaching an upper-bound drain deadline prevents a single stuck stream from pinning a costly GPU forever, though reaching that deadline represents a forced timeout rather than lossless completion.

Retiring an active decode worker faces an explicit retention-versus-transfer trade-off:

- Natural in-place draining introduces zero stream pause or network traffic, at the cost of holding the entire source GPU allocation until the longest accepted generation finishes.
- Live KV state migration frees the source GPU early only when a surviving replica has spare HBM capacity, an identical runtime layout, and enough interconnect bandwidth to copy live state within a single inter-token pause budget. Moving `4 GiB` (`4.295 GB`) of active KV state over an effective `25 GB/s` link imposes a `172 ms` raw payload lower bound before counting pause synchronization and dirty pages appended during pre-copy (an analytical lower bound rather than a measured benchmark).

Live KV continuation requires strict structural parity across checkpoint revision, KV precision, tensor/data parallelism (`TP/DP`), and layer state, grouped-query attention (GQA), multi-head latent attention (MLA), and hybrid Mamba/recurrent states cannot cross-load merely because model weights match, and bulk migration traffic competes directly with active inference on the destination worker. Re-sending the prompt concatenated with already-emitted token IDs to another replica is token-replay recovery (paying fresh prefill compute), not zero-compute KV handoff.

## Method

Establish admission closure plus acknowledged route withdrawal as the non-negotiable retirement barrier across both monolithic deployments and multi-stage prefill-decode (P/D) or encoder-prefill-decode (E/P/D) pipelines. Keep ownership explicit: the cluster controller orchestrates retirement and termination finalizers, gateway frontends publish snapshot acknowledgements and manage client retries/cleanup, and backend engines own active sequence continuation state. Shared tiered prefix caches retain their own independent storage lifecycle and never substitute for live sequence handoff.

For natural in-place generation draining (the standard zero-corruption path), execute four ordered steps:

1. Flip the retiring worker's admission state to closed (rejecting any late-arriving new requests with a retryable status) and publish endpoint withdrawal to discovery.
2. Block retirement progression until all active frontend router instances confirm they have installed an endpoint snapshot generation that excludes the retiring worker.
3. Monitor the engine's in-flight running and waiting batch counters until active sequences reach zero or the bounded drain deadline expires, preserving cross-stage P/D transfer completion for requests already past prefill.
4. Log clean quiescence versus deadline-expired truncation as distinct operational metrics, release the pod termination finalizer, and tear down GPU allocations.

When an engine explicitly supports live active-generation migration instead of waiting out long tails, reserve HBM slots on a layout-compatible peer, pre-copy historical KV pages while generation continues, pause the sequence at a clean token-step boundary, copy dirty trailing KV blocks alongside exact token offset, sampling RNG state, and speculative/recurrent buffers, confirm destination ownership acknowledgement, and finally release the source replica.

Upstream frameworks currently implement partial subsets of this contract: NVIDIA Dynamo's `graceful_shutdown.py` unregisters discovery endpoints and runs timed user callbacks (leaving engine quiescence verification to those callbacks), AIBrix's drain controller (`drain.go`) marks pod annotations and deletes after a fixed timeout without confirming zero active engine sequences, and vLLM Production Stack (`routing_logic.py`) refreshes active worker lists periodically without migrating in-flight streams.

## Results and Boundaries

- Measured outcome: Source verification across Dynamo, AIBrix, and Production Stack shows that acknowledged two-phase withdrawal eliminates the stale-router dispatch window that otherwise causes HTTP 502/503 drops during routine scale-down. In TRE's multi-model GPU rebalancing prototype on 40 GB NVIDIA A100 GPUs (`7B`, `8B`, and `14B` models), sleep/wake hot-switching completes in seconds while recovering un-drained requests via prompt/token reissue rather than live KV migration, demonstrating fast capacity switching without claiming transparent zero-pause stream handoff.
- Trade-offs and boundaries: Natural draining guarantees zero generation hiccups whenever streams finish inside the grace window, at the cost of idle-tail GPU underutilization while waiting on the single longest request in a batch plus cold local-cache loss afterward. Live KV migration reclaims the GPU sooner at the cost of network/HBM contention spikes on surviving replicas and strict engine-state serialization complexity.

## References

- [NVIDIA Dynamo graceful shutdown utility (commit b2078c31)](https://github.com/ai-dynamo/dynamo/blob/b2078c3127bd2ad3a70a6d39beeb06ff2d0a67fd/components/src/dynamo/common/utils/graceful_shutdown.py)
- [AIBrix pod drain controller helper (commit d0500b03)](https://github.com/vllm-project/aibrix/blob/d0500b0399cf35ad0bf95d073faa83c23308f463/pkg/controller/drain/drain.go)
- [vLLM Production Stack routing logic (commit 4e076e8d)](https://github.com/vllm-project/production-stack/blob/4e076e8de3698a3729b575e3a5ade65ffbb929cf/src/vllm_router/routers/routing_logic.py)
- [Token-service-share Rebalancing Engine (TRE) hot-switch evaluation (arXiv:2609.29160v1)](https://arxiv.org/html/2609.29160v1)
