# Odin project standards

- Keep Odin code idiomatic, formatted with tabs, and free of unnecessary semicolons.
- Keep package files together by directory; document multi-file packages in `doc.odin`.
- Prefer explicit types, ownership, and error handling. Keep bounds checks enabled outside measured release builds.
- Keep imports and package dependencies small and acyclic.

## Strict gates

Run these before submitting Odin changes:

- `mise run check`
- `mise run test`
- `mise run test-asan`

Build and shader tasks are available as `mise run build-debug`, `mise run build-release`, and `mise run shaders`.

## Package map

- `src/gguf`: GGUF model file parsing
- `src/quant`: quantized tensor formats and operations
- `src/tokenizer`: text tokenization
- `src/tensor`: tensor storage and operations
- `src/cpu`: CPU execution backends
- `src/vk`: Vulkan integration
- `src/model`: model loading and execution

## Testing requirements

- Add focused `@(test)` procedures for observable behavior and regressions.
- Keep tests deterministic and run them with `ODIN_TEST_THREADS=1`.
- Use `mise run test-asan` when changing pointer, allocator, container, or foreign-memory code.
