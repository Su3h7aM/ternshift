"""Generate an Odin overlay that stops tests on real Vulkan wait failures.

Run `python3 tools/guard_vk_fences.py build/vk-guard` and pass the printed
path to Odin as `-overlay:<path>`.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for the overlay")
    args = parser.parse_args()
    command = Path(__file__).resolve().parents[1] / "src/vk/command.odin"
    source = command.read_text()
    imports = 'import "vendor:vulkan"'
    waits = (
        "wait_fences(ctx, fence, timeout)",
        "vulkan.WaitSemaphores(ctx.device, &info, timeout)",
    )
    if source.count(imports) != 1 or any(source.count(wait) != 1 for wait in waits):
        raise SystemExit(f"Vulkan submission code changed in {command}")

    source = source.replace(imports, 'import "core:fmt"\nimport "core:os"\nimport "core:time"\n' + imports)
    for wait in waits:
        guarded_wait = wait.replace(", timeout)", ", guard_timeout)")
        source = source.replace(
            f"\tresult := {wait}",
            f"""	real_device := ctx.device != nil
	guard_timeout := min(timeout, 2_000_000_000) if real_device else timeout
	started := time.tick_now()
	result := {guarded_wait}
	elapsed := time.tick_since(started)
	if real_device && (elapsed >= 2*time.Second || result == .TIMEOUT || result == .ERROR_DEVICE_LOST) {{
		fmt.eprintfln("GPU STOP %v after %.3f ms", result, time.duration_milliseconds(elapsed))
		os.exit(125 if result == .ERROR_DEVICE_LOST else 124)
	}}""",
        )
    args.output.mkdir(parents=True, exist_ok=True)
    replacement = args.output.resolve() / "guarded_command.txt"
    replacement.write_text(source)
    overlay = args.output.resolve() / "overlay.json"
    overlay.write_text(json.dumps({"Replace": {str(command): str(replacement)}}) + "\n")
    print(overlay)


if __name__ == "__main__":
    main()
