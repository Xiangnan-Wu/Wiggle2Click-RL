"""Bind LIBERO renderers to devices actually reserved by TP=1 rollout actors."""


def device_map(nodes, placements, trainer_gpus, sessions_per_replica):
    if trainer_gpus not in (4, 8) or sessions_per_replica < 1:
        raise ValueError("Expected 4 or 8 training GPUs and positive rollout concurrency")
    resources = {n["NodeID"]: n["Resources"] for n in nodes if n["Alive"]}
    if len(resources) != 2:
        raise RuntimeError("Expected exactly two live Ray nodes")
    role_counts = sorted((r.get("trainer", 0), r.get("rollout", 0)) for r in resources.values())
    if role_counts != [(0, 8), (trainer_gpus, 8 - trainer_gpus)]:
        raise RuntimeError(f"Incorrect trainer/rollout resources: {role_counts}")
    devices = {node: set() for node in resources}
    for node, ids in placements:
        if node not in devices or len(ids) != 1:
            raise RuntimeError(f"Expected one TP=1 device per rollout actor: {node=} {ids=}")
        gpu = int(ids[0])
        if gpu not in range(8) or gpu in devices[node]:
            raise RuntimeError(f"Invalid or duplicate rollout assignment: {node=} {gpu=}")
        devices[node].add(gpu)
    for node, r in resources.items():
        count = len(devices[node])
        if (r.get("GPU") != 8 or count != r.get("rollout", 0)
                or r.get("wiggle_libero", 0) != count * sessions_per_replica):
            raise RuntimeError(f"Inconsistent GPU or simulator placement: {node=} {count=}")
    return {node: ",".join(map(str, sorted(ids))) for node, ids in devices.items() if ids}


def _worker_location(_worker):
    import ray

    ctx = ray.get_runtime_context()
    return ctx.get_node_id(), ctx.get_accelerator_ids()["GPU"]


def rollout_devices(trainer):
    import ray

    cfg = trainer.config
    rollout = cfg.actor_rollout_ref.rollout
    if cfg.actor_rollout_ref.hybrid_engine or rollout.tensor_model_parallel_size != 1:
        raise RuntimeError("V2 dual-node jobs require dedicated TP=1 rollout actors")
    replicas = trainer.standalone_server_manager.get_replicas()
    if len(replicas) != 16 - cfg.trainer.n_gpus_per_node or any(len(r.workers) != 1 for r in replicas):
        raise RuntimeError("Unexpected number or size of standalone rollout replicas")
    refs = [r.workers[0].__ray_call__.remote(_worker_location) for r in replicas]
    result = device_map(ray.nodes(), ray.get(refs, timeout=120), cfg.trainer.n_gpus_per_node,
                        cfg.run_sizes.sessions_per_replica)
    print(f"V2_ROLLOUT_DEVICES replicas={len(replicas)} sam2={result}", flush=True)
    return result
