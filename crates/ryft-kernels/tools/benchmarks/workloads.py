"""Define the CUDA fixtures, their invocation order and the evidence required for each case."""

import re

import matrix
import pages

SWITCHES = {"Triton": "RYFT_PJRT_RUN_TRITON_KERNELS", "CuTile": "RYFT_PJRT_RUN_CUTILE_KERNELS",
            "Mosaic": "RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS"}
TESTS = {
    "pages": ("kernels::pages::test_pages_on_cuda", "RYFT_KERNEL_PAGES"),
    "transfers": ("kernels::pages::test_transfers_on_cuda", "RYFT_KERNEL_TRANSFERS"),
    "matrix": ("kernels::matrix::test_scaling_on_cuda", "RYFT_KERNEL_MATRIX_SCALE"),
    "tensor_memory": ("kernels::tensor_memory::test_tensor_memory_on_cuda", "RYFT_KERNEL_TENSOR_MEMORY"),
}
DEFAULTS = ["pages", "transfers", "matrix"]
MOSAIC_ONLY = {"matrix", "tensor_memory"}
FLAGS = "--xla_gpu_enable_command_buffer="
MASKS = [1, 3, 3, 3, 1, 3, 3, 3, 1, 3, 1, 3, 3] * 3

# Cross build order with fixture order. Keep both members of a pair in the same direction.
PAIRS = [("AB", "forward"), ("BA", "reverse"), ("AA", "forward"),
         ("BA", "forward"), ("AB", "reverse"), ("AA", "reverse")]


def features(names, *, check=False):
    """Enable tensor memory on request and omit the platform plugin for portable checks."""
    enabled = [] if check else ["benchmark-cuda"]
    if "tensor_memory" in names:
        enabled.append("benchmark-tensor-memory")
    return ",".join(enabled)


def protocol(workloads, adapters, profile):
    """Describe every requested test, policy, shape and process before starting the first trial."""
    for names, choices in ((workloads, TESTS), (adapters, SWITCHES)):
        if not names or len(names) != len(set(names)) or not set(names) <= choices.keys():
            raise ValueError(f"empty, repeated or unknown selection {names}")
    if (MOSAIC_ONLY.intersection(workloads) and "Mosaic" not in adapters
            or set(workloads) <= MOSAIC_ONLY and len(adapters) != 1):
        raise ValueError("matrix and tensor_memory require Mosaic and run on that adapter only")
    if type(profile) is not bool:
        raise ValueError("invalid profile selection")

    cases = {}
    for name in workloads:
        if name == "matrix":
            cases[name] = dict(adapters=["Mosaic"], variants={str(t): matrix.schedules(t) for t in matrix.TILES},
                               batches=1024, product="[8, 16*tiles] x [16*tiles, 16]", inputs="BF16",
                               reference="exact F32, original and padded tail, unchanged inputs",
                               warmup=matrix.WARMUP, samples=matrix.SAMPLES, poll_ns=None)
        elif name == "tensor_memory":
            variants = {"1": ["tmem", "xla"], "2": ["tmem", "default", "shared", "specialized", "xla"]}
            cases[name] = dict(adapters=["Mosaic"], variants=variants, products=[1, 2],
                               rows=128, contraction=16, columns=32, inputs="BF16",
                               reference="exact F32 from integer products, two input sets, unchanged inputs",
                               warmup=matrix.WARMUP, samples=matrix.SAMPLES)
        else:
            cases[name] = dict(adapters=[a for a in SWITCHES if a in adapters], masks=MASKS,
                               modes=list(pages.UPLOADS if name == "pages" else pages.PAGE_MODES),
                               output="BF16[2,32,128]", reference="exact KV and zeros, attention rtol 1/128",
                               warmup="each executable and one full validation trace", samples=len(MASKS))

    jobs = []
    for i, (pair, order) in enumerate([("AB", "forward")] if profile else PAIRS):
        for name in workloads:
            test, switch = TESTS[name]
            env = {SWITCHES[a]: "1" for a in cases[name]["adapters"]}
            env.update({switch: order, "XLA_FLAGS": FLAGS})
            for j, build in enumerate(pair):
                jobs.append(dict(id=f"{i}-{name}-{j}-{build}", workload=name, build=build, pair=pair, order=order,
                                 test=test, env=env))
    return dict(cases=cases, jobs=jobs)


def validate(job, case, capability, text, db=None, uuid=None):
    """Require a successful native test and exactly the requested adapter and schedule sequence."""
    name = job["workload"]
    reverse = job["order"] == "reverse"
    launches = re.findall(r"adapter (\w+), CUDA 13, compute capability ([\d.]+)", text)
    if launches != [(adapter, capability) for adapter in case["adapters"]]:
        raise ValueError("missing, repeated or unexpected CUDA adapter or capability")
    if text.count(f"test {job['test']} ...") != 1 or "panicked at" in text or "FAILED" in text:
        raise ValueError("wrong test or failed validation")
    if any((line.startswith(("matrix_scale ", "matrix_limit ")) and name != "matrix")
           or (line.startswith("tensor_memory ") and name != "tensor_memory")
           or (line.startswith("pages {") and name in MOSAIC_ONLY)
           for line in text.splitlines()):
        raise ValueError("unexpected workload records")

    if text.count("test result:") != 1 or "test result: ok. 1 passed; 0 failed; 0 ignored;" not in text:
        raise ValueError("expected one completed native test")

    rows = []
    if name == "matrix":
        groups, limits = matrix.trials(text, reverse)
        if db is not None:
            matrix.attach(db, groups)
        for group in groups:
            for row in group:
                rows.append(dict(adapter="Mosaic", variant=row["variant"], tiles=row["tiles"], status="passed",
                                 samples_sha256=row.pop("samples_sha256"), metrics=row))

        for limit in limits:
            rows.append(dict(adapter="Mosaic", variant=limit["variant"], tiles=limit["tiles"],
                             status="unsupported", required=limit["required"], maximum=limit["maximum"]))
    elif name == "tensor_memory":
        records = matrix.tensor_memory_trials(text, case, reverse)
        if db is not None:
            matrix.attach_tensor_memory(db, records, uuid)
        for row in records:
            product = "product" if row["products"] == 1 else "sum_of_products"
            rows.append(dict(adapter="Mosaic", variant=f"{product}/{row['variant']}", tiles=None, status="passed",
                             samples_sha256=row.pop("samples_sha256"), metrics=row))
    else:
        records = pages.trials(text, case, reverse)

        metrics, _ = pages.analyze(records, db)
        for record, row in zip(records, metrics, strict=True):
            rows.append(dict(adapter=row["backend"], variant=row["mode"], tiles=None, status="passed",
                             samples_sha256=record["samples_sha256"], metrics=row))
    for row in rows:
        if row["status"] == "passed" and not re.fullmatch("[0-9a-f]{64}", row["samples_sha256"]):
            raise ValueError("missing input and oracle digest")
    return rows
