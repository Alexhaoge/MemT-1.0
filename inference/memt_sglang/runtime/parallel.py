"""SGLang 1.0 parallel-context helpers.

SGLang 1.0 removed the ``Scheduler.ps`` namespace and split the old
``--dp-size``/``--enable-dp-attention`` model into model replicas
(``--dp-size``) and attention data parallel groups inside the TP group
(``--attn-dp-size``).  MemT's scheduler-side control hooks need the current
rank/size and the attention-TP collective group; read them from the published
``ParallelContext`` instead of the removed ``Scheduler.ps`` attribute.
"""

from __future__ import annotations


def parallel_context():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel()


def dp_rank() -> int:
    value = parallel_context().dp_rank
    return 0 if value is None else int(value)


def attn_tp_rank() -> int:
    return int(parallel_context().attn_tp_rank)


def attn_tp_size() -> int:
    return int(parallel_context().attn_tp_size)


def attn_dp_size() -> int:
    return int(parallel_context().attn_dp_size)


def num_dp_ranks() -> int:
    return int(parallel_context().num_dp_ranks)


def attn_tp_cpu_group(scheduler=None):
    """Collective CPU group used by scheduler-side all-gathers."""
    if scheduler is not None:
        group = getattr(scheduler, "attn_tp_cpu_group", None)
        if group is not None:
            return group
    parallel = parallel_context()
    try:
        return parallel.attn_tp_group.cpu_group
    except AttributeError:
        return parallel.attn_tp_group
