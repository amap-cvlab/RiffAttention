"""Terminal output for one measured LongLive generation."""


def _table(title, column, rows, denominator, percent_label):
    rows = list(rows)
    if not rows:
        return
    width = max(len(column), *(len(label) for label, _ in rows))
    print(f"\n{title}")
    print(f"  {column:<{width}}  {'Total ms':>11}  {'Self ms':>11}"
          f"  {percent_label:>14}  {'Calls':>7}  {'ms/call':>10}")
    for label, metric in rows:
        elapsed = metric["total_ms"]
        percent = f"{elapsed / denominator:.1%}" if denominator else "n/a"
        print(f"  {label:<{width}}  {elapsed:>11,.2f}  {metric['exclusive_ms']:>11,.2f}"
              f"  {percent:>14}  {metric['calls']:>7,d}  {metric['mean_ms']:>10,.3f}")


def _indexed_rows(groups, component, labels):
    for key in sorted(groups, key=int):
        yield labels(int(key)), groups[key][component]


def print_profile(mode, report):
    """Print wall-clock time or the nested CUDA-event breakdown for one prompt."""
    wall_ms = report["seconds"] * 1000
    if mode == "diffusion":
        print(f"Diffusion loop time   {wall_ms:,.2f} ms")
        return
    if mode == "e2e":
        print(f"End-to-end inference time   {wall_ms:,.2f} ms")
        return
    if mode != "detailed":
        raise ValueError(f"Unknown profile mode {mode!r}")

    components = report["components"]
    inference_ms = components["inference"]["total_ms"]
    diffusion_ms = components["temporal_loop"]["total_ms"]
    print("Detailed profile")
    print(f"  Profiled inference wall time   {wall_ms:,.2f} ms")
    print(f"  Inference CUDA event span      {inference_ms:,.2f} ms")
    print(f"  Diffusion loop CUDA event span {diffusion_ms:,.2f} ms")

    _table("Temporal blocks", "Block",
           _indexed_rows(report["blocks"], "temporal_block", str),
           diffusion_ms, "% of diffusion")
    _table("Generator phases across all blocks", "Phase",
           _indexed_rows(report["phases"], "generator",
                         lambda index: "Cache update" if index == 4 else f"Denoise {index}"),
           diffusion_ms, "% of diffusion")
    _table("Transformer layers across all generator forwards", "Layer",
           _indexed_rows(report["layers"], "transformer_layer", str),
           diffusion_ms, "% of diffusion")
    print("\nTotal ms includes child operations. Self ms excludes timed children.")
    _table("Components across the full inference", "Component",
           components.items(), inference_ms, "% of inference")
