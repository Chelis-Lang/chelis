# Chelis Manual Gates

`AGENTS.md` / `CLAUDE.md` requires every manual acceptance gate to have a documented command,
expected success condition, and owning phase, and that ignored tests "clearly mirror a
documented manual gate." This file is the canonical inventory.

If a test is `#[ignore]`'d, it must appear here with its full command and prerequisite.
If a manual gate is named in a spec doc but not yet wired as an `#[ignore]`'d test, it
appears in the **Not yet wired** section at the bottom.

Expected outcome for every row below: the named test (or script) exits 0 with no
assertion failures unless an explicit different success condition is given.

## Ignored tests (wired manual gates)

| Test | Crate | Manual command | Prerequisite | Owning phase |
|---|---|---|---|---|
| `ordered_scan_prefix_suffix_bits_on_device` | `chelis-backend-hip` | `.venv/bin/python scripts/hip_test.py -p chelis-backend-hip --test gpu_correctness ordered_scan_prefix_suffix_bits_on_device -- --ignored --test-threads=1` | HIP device and `hipcc`; default CI does not run it. Expected: increasing prefixes and decreasing suffixes preserve f32 signed-zero and cancellation bits. | Ordered scans ([05-OP-53], chelis#3414) |
| `ordered_scan_prefix_suffix_bits_on_device`, `ordered_scan_dtype_bits_and_integer_overflow_on_device` | `chelis-backend-metal` | `cargo nextest run -p chelis-backend-metal --test gpu_correctness --run-ignored only -E 'test(ordered_scan)'` | Apple Silicon Metal device and Command Line Tools; default CI does not run them. Expected: empty/singleton/odd f32 scans on leading/trailing axes and f16/bf16/f32 default-accumulator scans match stored bits, including non-finite values and signed-zero suffixes; signed integer widths match forward scans, i32/i64 intermediate overflow traps, and active/inactive i32 overflow controls. | Ordered scans ([05-OP-53], chelis#3414) |
| `metal_native_library_executes_tensor_kernel` | `chelis-cli` | `cargo test -p chelis-cli --test native_build -- --ignored --test-threads=1` | macOS with Command Line Tools and a real Metal device. Builds a native tensor library, links a driver against the carried runtime, and executes a vector-add kernel. CPU acceptance is `cargo test -p chelis-cli --test native_build`; HIP runtime testing is deferred to the user and is not a readiness gate. | chelis#2828 |
| `every_binary32_input_is_correctly_rounded` | `chelis-crmath` | `cargo test -p chelis-crmath --test crmath_exhaustive_binary32 -- --ignored --nocapture` | Default toolchain and `gmpy2` (MPFR) in the checkout's `.venv` (`uv pip install --python .venv/bin/python gmpy2`). Expected: zero mismatches over 2^32 inputs for each of `exp`, `log`, `sin`, `cos`, `tan`, `atan`, `tanh`, `erf`, and `erfc` through the `chelis-crmath` API, with the inputs the binary64 kernel cannot decide resolved against MPFR. Run it when the vendored CORE-MATH kernels or the amalgamation change. Expected result: zero misrounded inputs per function. The built-executable lane of this gate is listed under Not yet wired. | chelis#2957 |
| `half_dtype_phi_and_gelu_error_bounds_hold_on_every_input` | `chelis-numeric-core` | `cargo nextest run -p chelis-numeric-core --lib --run-ignored only -E 'test(half_dtype_phi_and_gelu_error_bounds_hold_on_every_input)'` | Use the default toolchain to check every finite f16 and bf16 input. `standard_normal_cdf` must be monotone and approximate the f64 reference `0.5 * erfc(-x/sqrt(2))`. Its error must not exceed half an ulp plus `1.5 * 2^-13` for f16 or `1.5 * 2^-16` for bf16. `gelu` error must not exceed half a result ulp plus `\|x\|` times that `Phi` error (`spec/design/correctly_rounded_math.md` §12.3). Run after changes to the spec/05 §3.3 `Phi` graph, its constants, or the `erfc` kernel. | chelis#2957 |
| `every_f32_narrows_once_to_f16_and_bf16_storage` | `chelis-runtime` | `cargo nextest run -p chelis-runtime --test runtime_storage_narrowing --run-ignored only` | Default C toolchain (`cc`). Expected: zero mismatches over 2^32 f32 inputs between the runtime header's `chelis_f32_to_f16`/`chelis_f32_to_bf16` (compiled with the product profile), the evaluator's `{f16,bf16}_from_f64_rne` on each input's exact f64 widening, and the integer reference `chelis_crmath::profile::storage_reference`. `CHELIS_NARROWING_THREADS` sets the workers. Run it when any f16 or bf16 conversion changes. | chelis#2957 |
| `every_f32_finalizes_once_to_f16_and_bf16_storage` | `chelis-runtime` | `cargo nextest run -p chelis-runtime --lib --run-ignored only -E 'test(every_f32_finalizes_once_to_f16_and_bf16_storage)'` | Default toolchain. Expected: zero mismatches over 2^32 f32 inputs between the runtime's f32 and f64 accumulator finalization to f16 and bf16 storage and `storage_reference`. Run it when any f16 or bf16 conversion changes. | chelis#2957 |
| `every_f32_widening_narrows_once_to_f16_and_bf16_storage` | `chelis-backend-c` | `cargo nextest run -p chelis-backend-c --lib --run-ignored only -E 'test(every_f32_widening_narrows_once_to_f16_and_bf16_storage)'` | Default C toolchain. Expected: zero mismatches over 2^32 f32 inputs between generated C's `chelis_host_f64_to_f16`/`chelis_host_f64_to_bf16` on each input's exact f64 widening and `storage_reference`. Run it when any f16 or bf16 conversion changes. | chelis#2957 |
| `chelis_std_self_test_corpus` | `chelis-cli` | `cargo test -p chelis-cli --test chelis_std_self_test_corpus -- --ignored --nocapture` | Default toolchain. Expected: the harness passes with zero failed package tests and at least 295 passing tests. This manual corpus gate uses a 60-second per-test cap; ordinary `chelis test` uses 30 seconds. Run it directly when this target changes because the corpus exceeds the default integration-test budget. | chelis#1824 |
| `device_entry_execution` CPU-fixture suite | `chelis-backend-hip` | `cargo nextest run -p chelis-backend-hip --test device_entry_execution --run-ignored only` | C/C++ toolchain; expected: all six generated-entry execution and mutation rows pass against the runtime their build carries, staged into each test directory | Runtime representation Phase 2 |
| `device_owner_contract` carried-runtime rows | `chelis-backend-hip` | `cargo nextest run -p chelis-backend-hip --test device_owner_contract --run-ignored only` | C/C++ toolchain; expected: both owner execution/rejection rows pass against the runtime their build carries, staged into each test directory; the unignored public-header row remains in the ordinary suite | Runtime representation Phase 2 |
| `g1_add_consts_gpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g1_add_consts_gpu -- --ignored --test-threads=1` | HIP-capable GPU + `hipcc` / `hiprtc` (Fedora/ROCm available locally; see [`local_hip_environment.md`](local_hip_environment.md)) | 1a |
| `g2_neg_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g2_neg_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a |
| `g3_add_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g3_add_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a |
| `g3_mul_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g3_mul_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a |
| `g3_max_elem_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g3_max_elem_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a |
| `g3_cmplt_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g3_cmplt_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a |
| `real_hip_direct_nonnumeric_matrix_is_bit_exact` | `chelis-backend-hip` | `scripts/hip_test.py -p chelis-backend-hip --test logical_comparison_where_gpu real_hip_direct_nonnumeric_matrix_is_bit_exact -- --ignored --test-threads=1` | HIP GPU + `hipcc`; expected: every ordered comparison over f16/bf16/f32/f64/i8/i16/i32/i64 returns canonical Bool8 for NaN, signed zero, infinities, and stored-width integers, while `where` preserves selected raw bits including NaN payloads | chelis#1284 |
| `real_hip_bool_logic_equality_and_where_matrix_is_exact` | `chelis-backend-hip` | `scripts/hip_test.py -p chelis-backend-hip --test logical_comparison_where_gpu real_hip_bool_logic_equality_and_where_matrix_is_exact -- --ignored --test-threads=1` | HIP GPU + `hipcc`; expected: bool `eq`/`neq`/`and`/`or`/`not` and bool `where` return exact canonical Bool8 truth-table results | chelis#1284 |
| `real_hip_bitwise_signed_width_matrix_is_bit_exact` | `chelis-backend-hip` | `scripts/hip_test.py -p chelis-backend-hip --test logical_comparison_where_gpu real_hip_bitwise_signed_width_matrix_is_bit_exact -- --ignored --test-threads=1` | HIP GPU + `hipcc`; expected: all five bitwise operations preserve exact i8/i16/i32/i64 result bits at boundary counts | chelis#2702 |
| `real_hip_bitwise_first_negative_shift_has_exact_diagnostic` | `chelis-backend-hip` | `scripts/hip_test.py -p chelis-backend-hip --test logical_comparison_where_gpu real_hip_bitwise_first_negative_shift_has_exact_diagnostic -- --ignored --test-threads=1` | HIP GPU + `hipcc`; expected: each shift and width reports the first negative count exactly | chelis#2702 |
| `g4_sum_reduction_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g4_sum_reduction_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a / 1d |
| `g4_max_reduce_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g4_max_reduce_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a / 1d |
| `g4_symbolic_row_sum_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g4_symbolic_row_sum_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1d |
| `g4_symbolic_matmul_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g4_symbolic_matmul_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1d |
| `g4_symbolic_matmul_gpu_reuses_one_artifact_for_multiple_batch_sizes` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g4_symbolic_matmul_gpu_reuses_one_artifact_for_multiple_batch_sizes -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1d |
| `g5_expand_add_stride_zero` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g5_expand_add_stride_zero -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a |
| `g6_permute_then_add` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g6_permute_then_add -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a |
| `g7_host_device_roundtrip` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g7_host_device_roundtrip -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1c |
| `g8_multi_kernel_chain` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g8_multi_kernel_chain -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a / 1b |
| `g9_load_mapping` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g9_load_mapping -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1a |
| `g10_realize_materializes_view_on_gpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g10_realize_materializes_view_on_gpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1c |
| `g11_repeated_load_alias_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g11_repeated_load_alias_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1c |
| `g12_reused_slot_respects_logical_size` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g12_reused_slot_respects_logical_size -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1c |
| `gf1_fused_add_neg_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness gf1_fused_add_neg_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1b |
| `gf2_fused_three_way_chain_gpu_matches_cpu` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness gf2_fused_three_way_chain_gpu_matches_cpu -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1b |
| `g13_tiny_segmented_sum_matches_eval` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g13_tiny_segmented_sum_matches_eval -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1d |
| `g13_small_segmented_max_matches_eval` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g13_small_segmented_max_matches_eval -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1d |
| `g13_large_segmented_sum_matches_eval` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g13_large_segmented_sum_matches_eval -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1d |
| `g14_staged_scalar_sum_matches_eval` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g14_staged_scalar_sum_matches_eval -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1d |
| `g15_hipblas_matmul_matches_eval` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g15_hipblas_matmul_matches_eval -- --ignored --test-threads=1` | HIP GPU + `hipcc` + hipBLAS | 1d |
| `g15_hipblas_batched_matmul_matches_eval` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g15_hipblas_batched_matmul_matches_eval -- --ignored --test-threads=1` | HIP GPU + `hipcc` + hipBLAS | 1d |
| `g15_hipblas_strided_batched_symbolic_batch_matches_eval` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g15_hipblas_strided_batched_symbolic_batch_matches_eval -- --ignored --test-threads=1` | HIP GPU + `hipcc` + hipBLAS | 1d |
| `g15_noncontiguous_matmul_fallback_matches_eval` | `chelis-backend-hip` | `cargo test -p chelis-backend-hip --test gpu_correctness g15_noncontiguous_matmul_fallback_matches_eval -- --ignored --test-threads=1` | HIP GPU + `hipcc` | 1d |
| `g16_sparse_scatter_add_i32_matches_eval_with_duplicate_indices` | `chelis-backend-hip` | `scripts/hip_test.py -p chelis-backend-hip --test gpu_correctness g16_sparse_scatter_add_i32_matches_eval_with_duplicate_indices -- --ignored --test-threads=1` | HIP GPU + `hipcc`; default CI does not run it. Expected: the scatter-add launch, with its host-side update-shape check, compiles and matches eval with duplicate indices | chelis#3045 |
| `g16_sparse_scatter_replace_i64_duplicate_indices_are_last_write_wins` | `chelis-backend-hip` | `scripts/hip_test.py -p chelis-backend-hip --test gpu_correctness g16_sparse_scatter_replace_i64_duplicate_indices_are_last_write_wins -- --ignored --test-threads=1` | HIP GPU + `hipcc`; default CI does not run it. Expected: the replace-scatter launch, with its host-side update-shape check, compiles and keeps the last write per cell | chelis#3045 |
| `mnist_subset_full_pipeline` | `chelis-e2e` | `cargo test -p chelis-e2e --test mnist mnist_subset_full_pipeline -- --ignored` | MNIST data on disk; default `data/mnist/` or set `MNIST_DIR`; expected `final_acc > 0.50` on subset | 0h |
| `mnist_real_over_90_percent` | `chelis-e2e` | `cargo test -p chelis-e2e --test mnist mnist_real_over_90_percent -- --ignored` | MNIST data on disk; default `data/mnist/` or set `MNIST_DIR`; expected `final_acc > 0.90` on full data | 0h |
| `mnist_surf_pipeline_builds_trainable_program` | `chelis-e2e` | `cargo test -p chelis-e2e --test mnist mnist_surf_pipeline_builds_trainable_program -- --ignored --exact --nocapture` | None beyond default toolchain. Expected: the MNIST Surf training fixture parses, checks, and lowers to a trainable workload. Runtime is over the default inner-loop budget. | 0h |
| `mnist_synthetic_loss_decreases` | `chelis-e2e` | `cargo test -p chelis-e2e --test mnist mnist_synthetic_loss_decreases -- --ignored --exact --nocapture` | None beyond default toolchain. Expected: the synthetic MNIST workload reports decreasing loss. Runtime is over the default inner-loop budget. | 0h |
| `mnist regression suite` | `chelis-e2e` | `cargo test -p chelis-e2e --test mnist -- --ignored --test-threads=1` | MNIST data in `MNIST_DIR` or `data/mnist/`. All four ignored cases must pass. Default PR CI only lists this suite. | chelis#4003 |
| `pipeline_transformer_model_lowers` | `chelis-e2e` | `cargo test -p chelis-e2e --test pipeline pipeline_transformer_model_lowers -- --ignored` | None beyond default toolchain (gated as long-running transformer compile) | 1f / 2d |
| `phase3b_python_manual_acceptance_oracle` | `chelis-python` | `cargo test -p chelis-python --test manual_phase3b -- --ignored` | `py/.venv` populated with PyTorch; `bindings/python` installed via `uv pip install` (the test installs it) | 3b |
| `phase3bii_python_manual_acceptance_oracle` | `chelis-python` | `cargo test -p chelis-python --test manual_phase3bii -- --ignored` | `py/.venv` with torch/numpy; `bindings/python` installed via `uv pip install` (the test installs it) | 3b-ii |
| `reef_context_manual_acceptance_oracle` | `chelis-python` | `cargo test -p chelis-python --test manual_reef_context -- --ignored` | A populated local reef registry (`~/.chelis/reef`) containing `chelis-std 0.4.0` (no installed toolchain or `CHELIS_TOOLCHAIN` involved; the bindings embed the dev compiler in-process), `uv`, `py/.venv`, `DYLD_LIBRARY_PATH` set to the libpython dir, a C toolchain, and `CHELIS_RUNTIME_DIR` unset (the extension carries its runtime); `bindings/python` installed via `uv pip install` (the test installs it). Builds a temp reef project (bundled `chelis-std` + a sibling library module; first context compile is tens of seconds) whose compiler pin is derived from the workspace version — the cargo driver exports `CHELIS_ORACLE_COMPILER_PIN`; export it manually only when running the `.py` directly. Expected: the child Python process prints `All reef-context acceptance checks passed.` and exits 0. NOTE: the original Shoals leg is blocked by chelis#825 (published Shoals 0.23.1 vs HEAD's seed rule), so the gate uses `chelis-std` + a sibling module, which exercises the identical resolution machinery. | 3b-ii (chelis#816) |
| `eval_interrupt_latency_manual_acceptance_oracle` | `chelis-python` | `cargo nextest run -p chelis-python --test manual_eval_interrupt -- --ignored` | Repo-root `.venv` (`uv venv --python 3.11`) and `uv` on PATH; `bindings/python` installed via `uv pip install` (the test installs it). Expected: probe prints `ALL PASS: 4/4`, with SIGINT-to-`KeyboardInterrupt` under 250 ms during evaluation and under 1 s during a front-end-dominated compile (measured 11.5 ms and 9.8 ms). Takes several minutes (installs the extension, then interrupts a running eval and a running compile, the latter after timing an uncancelled baseline). Skips with a message if `.venv` or `uv` is missing. | chelis#914, chelis#930 |
| `build_hip_runs_scalar_string_foundation_and_matches_eval_output` | `chelis-cli` | `cargo test -p chelis-cli --test cli build_hip_runs_scalar_string_foundation_and_matches_eval_output -- --ignored` | HIP-capable GPU + `hipcc`; expected: compiled HIP binary stdout matches `chelis eval --file` stdout | 3c |
| `phase3m_rust_runtime_hip_manual_gate` | `chelis-cli` | `cargo test -p chelis-cli --test cli phase3m_rust_runtime_hip_manual_gate -- --ignored` | HIP-capable GPU + `hipcc`; expected: build emits `libchelis_runtime.a` + `chelis_runtime.h` + `chelis_hip_runtime.h`, no `chelis_runtime.c`, compiled binary matches eval stdout | 3m |
| `cross_library_semantic_gap_hip_gpu` suite | `chelis-cli` | `scripts/hip_test.py -p chelis-cli --test cross_library_semantic_gap_hip_gpu -- --ignored --test-threads=1` | HIP-capable GPU + `hipcc` + hipBLAS; use the wrapper to set the ROCm environment. Expected: both ignored user-`def` matmul tests execute on HIP and match the CPU reference | Wave 3 W3-A / M5(a) |
| `phase3h_numeric_acceptance_oracle` | `chelis-cli` | `cargo test -p chelis-cli --test cli phase3h_numeric_acceptance_oracle -- --ignored --exact --nocapture` | Default C toolchain and OpenBLAS. Expected: generated C builds, links, and matches eval output for the numeric Phase 3h surface. Runtime is over the default inner-loop budget. | 3h |
| `reef_std_embedding_module_checks_and_builds` | `chelis-cli` | `cargo test -p chelis-cli --test cli reef_std_embedding_module_checks_and_builds -- --ignored --exact --nocapture` | Default C toolchain. Expected: Std.Embedding publishes, checks, builds to C, and emits valid C artifacts. Runtime is over the default inner-loop budget. | 3h |
| Phase G compiled-context microbench | `chelis-compiler-api` | `cargo test -p chelis-compiler-api --test compiled_context microbench_in_context_is_at_least_10x_faster_than_prepare_eval_for_50_snippets -- --ignored --exact --nocapture` | None beyond default toolchain. Expected: 50-snippet compiled-context eval is at least 10x faster than independent `prepare_eval` calls. Runtime is over the default inner-loop budget and the assertion is performance-sensitive. | Phase G |
| Front-end cancellation latency gates | `chelis-compiler-api` | `cargo nextest run -p chelis-compiler-api --test issue_930_frontend_cancellation -- --ignored --no-capture` | A quiet machine; host contention invalidates relative wall-clock assertions. Expected: both 400-declaration interruption rows report structured cancellation and unwind in the asserted fraction of their baselines; the 1500-declaration (~70 KB) sweep cancels at ten points and every point unwinds in a small fraction of the compile still ahead. Measured sweep worst case 14.5 ms on a ~19 s debug compile. | chelis#930 |
| `g5_cold_path_overhead_at_most_2x_monolithic` | `chelis-compiler-api` | `cargo test -p chelis-compiler-api --test compiled_context_compose_adversarial g5_cold_path_overhead_at_most_2x_monolithic -- --ignored --exact --nocapture` | None beyond default toolchain. Expected: cold-path `compile_reef_context` + `eval_in_context` wall-clock overhead stays under 3x the monolithic `prepare_eval` baseline. The assertion is a performance ratio and is sensitive to host noise, so it is separated from the correctness pass per CLAUDE.md. | Phase G |
| `io_pipeline_acceptance_oracle` | `chelis-cli` | `cargo test -p chelis-cli --test std_io_pipeline io_pipeline_acceptance_oracle -- --ignored --exact --nocapture` | Default C toolchain. Expected: the CSV and JSON example checks, evaluates, builds to C, links, runs, and produces compiled stdout matching evaluator stdout. Runtime is over the default inner-loop budget. | 3g |
| `std_io_pipeline` std IO suite | `chelis-cli` | `cargo test -p chelis-cli --test std_io_pipeline -- --ignored --nocapture` | None beyond default toolchain. Expected: every ignored Std.Io/Csv/Json/Parquet check/eval/build acceptance test passes. Runtime is over the default inner-loop budget. | 3g |
| `std_package_acceptance` std package suite | `chelis-cli` | `cargo test -p chelis-cli --test std_package_acceptance -- --ignored --nocapture` | Default C toolchain for build-path cases. Expected: package-mode typing passes and the Std.Decimal module checks and then evaluates; the default-enabled tests evaluate every Std.Decimal callable exactly, and the Std.Datetime tests check and evaluate a program and compare its compiled output with eval's. Runtime is over the default inner-loop budget. | 3i |
| `std_json_ctor_cross_module` cross-module constructor suite | `chelis-cli` | `cargo test -p chelis-cli --test std_json_ctor_cross_module -- --ignored --nocapture` | None beyond default toolchain. Exercises the chelis-std bundle the compiler embeds: a downstream package imports `Std.Io.Json`'s `JsonInt` constructor and pattern-matches it. Expected: `reef_std_json_ctor_cross_module_checks` type-checks clean (`"score": 1`) and `reef_std_json_ctor_cross_module_evaluates` extracts `42`. Against the pre-#311 bundle the checks test fails with `module Std.Io.Json does not export 'JsonInt'`. Runtime is over the default inner-loop budget. | 311 (follow-up to 157 / PR 307) |
| `std_tensor_construct_reduce_acceptance` suite | `chelis-cli` | `cargo test -p chelis-cli --test std_tensor_construct_reduce_acceptance -- --ignored --nocapture` | None beyond default toolchain. Expected: all Phase 3j-pre Batch 2 std tensor construct/reduce acceptance tests pass. Runtime is over the default inner-loop budget. | 3j-pre |
| `coral_prerequisites` | `chelis-cli` | `cargo test -p chelis-cli --test coral_prerequisites coral_prerequisites -- --ignored --exact --nocapture` | None beyond default toolchain. Expected: the bundled Coral prerequisite scenario checks, builds, and evals successfully. Runtime is over the default inner-loop budget. | 3k |
| `coral_prerequisites` regression suite | `chelis-cli` | `cargo test -p chelis-cli --test coral_prerequisites -- --ignored --nocapture` | None beyond default toolchain. Expected: every ignored Coral prerequisite/regression check/eval/build test passes. Runtime is over the default inner-loop budget. | 3k |
| `phase3l_shoals_oracle` | `chelis-cli` | `cargo test -p chelis-cli --test shoals_oracle phase3l_shoals_oracle -- --ignored --exact --nocapture` | Shoals checkout. Expected: the Shoals finance oracle checks `src/pricing.ch`, prices Black-Scholes and Monte Carlo cases, verifies same-seed reproducibility, and checks MC convergence. Runtime is about 5 minutes locally, outside the default inner-loop budget. | 3l |
| `phase3l_shoals_oracle_grad_greeks_match_analytic` | `chelis-cli` | `cargo test -p chelis-cli --test shoals_oracle phase3l_shoals_oracle_grad_greeks_match_analytic -- --ignored --exact --nocapture` | Shoals checkout. Expected: `properties/greeks.ch` checks cleanly, proving the grad-derived Greek property bodies are lower/type-check clean; the test then runtime-skips with a warning because the full pricing body is not yet executable by host-runtime `grad`. Kept separate from the MC oracle so it can run without the long pricing gate. | 3l |
| `shoals_oracle` suite | `chelis-cli` | `cargo test -p chelis-cli --test shoals_oracle -- --ignored --nocapture` | Shoals checkout. Expected: every ignored test in `shoals_oracle.rs` passes, including the two rows above with the expectations they state. Runtime is about 5 minutes locally, outside the default inner-loop budget. | 3l |
| `defsig_dimension_enforcement` suite | `chelis-cli` | `cargo test -p chelis-cli --test defsig_dimension_enforcement -- --ignored --nocapture` | None beyond default toolchain. Expected: defsig dimension enforcement regressions fail with `DimensionMismatch` diagnostics. Runtime is over the default inner-loop budget. | 3t |
| `prepare_reef_graph_amortizes_work_across_multiple_files` | `chelis-reef` | `cargo test -p chelis-reef --lib prepare_reef_graph_amortizes_work_across_multiple_files -- --ignored --exact --nocapture` | None beyond default toolchain. Expected: the split reef-graph path stays within 3x the single-shot wall-clock baseline. The assertion is a wall-clock performance ratio on a sub-millisecond fixture and is sensitive to host CPU contention, so it is separated from the default workspace pass per CLAUDE.md; run it serially on an unloaded machine. The contention-independent correctness guarantee lives in `prepare_reef_graph_split_matches_single_shot_semantics` (default pass). | Phase H |
| chelis#924 Shoals prove latency | release `chelis` | Run the issue #924 `AuditShoals` reproducer twice against the published Shoals 0.24.1 archive with isolated `CHELIS_REEF_HOME` and `XDG_CACHE_HOME`, timing each `chelis prove src/main.ch --json --tier smt-only --package .` invocation. | Published release binary and Shoals 0.24.1 registry artifacts. Expected: cold run ≤20 s, warm run ≤5 s, exit 0, identical property/summary NDJSON, and process exit immediately after the summary. | chelis#924 |
| `check_in_reef_context` suite | `chelis-cli` | `cargo test -p chelis-cli --test check_in_reef_context -- --ignored --nocapture` | None beyond default toolchain. Expected: Reef-context `chelis check` success, type-error, effect-error, legacy, and missing-export cases preserve JSON/stderr shape. Runtime is over the default inner-loop budget. | Phase H |
| `std_test_module` suite | `chelis-cli` | `cargo test -p chelis-cli --test std_test_module -- --ignored --nocapture` | None beyond default toolchain. Expected: the exhaustive Std.Test assertion matrix passes positive and negative coverage. Runtime is over the default inner-loop budget. | 3t |
| `pseudo_nautilus_fixture` suite | `chelis-cli` | `cargo test -p chelis-cli --test pseudo_nautilus_fixture -- --ignored --nocapture` | `python3` with scipy installed for the parity test. Expected: pseudo-Nautilus Chelis-native tests pass, JSON shape checks pass, parity script imports cleanly, and scipy parity exits 0. Runtime and scipy dependency place it outside the default inner loop. | 3t |
| `pseudo_nautilus_parity_script_runs_with_scipy` | `chelis-cli` | `cargo test -p chelis-cli --test pseudo_nautilus_fixture pseudo_nautilus_parity_script_runs_with_scipy -- --ignored` | `python3` with scipy installed; expected: parity script exits 0, prints parity table with max `\|diff\|` below 1e-5 | 3t |
| `worker_stack_overflow_in_one_file_does_not_kill_sibling_file` | `chelis-cli` | `cargo test -p chelis-cli --test subprocess_isolation worker_stack_overflow_in_one_file_does_not_kill_sibling_file -- --ignored` | None beyond default toolchain; gated because the recursion depth needed to overflow the 32 MB worker stack is implementation-dependent. Expected: `tests/crash.ch` reports `FAIL (worker exited ...)` or `FAIL (worker killed by signal ...)`; sibling `tests/fine.ch::test_ok` reports `PASS`; parent exits 1. The sibling regression in default CI is `worker_crash_in_one_file_does_not_kill_sibling_file` (no `--ignored`), which uses the `CHELIS_TEST_FORCE_ABORT` env-var hatch on `cmd_internal_test_file` — included by `cargo test --workspace`. | 3t |
| `phaseA_real_github_manual_gate` | `chelis-cli` | `GITHUB_TOKEN=$(gh auth token) cargo test -p chelis-cli --test reef_install_from_github phaseA_real_github_manual_gate -- --ignored --exact` | Working `gh auth token` (or `GITHUB_TOKEN` already exported); expected: a single `--from-github` install of nautilus@v0.5.0 succeeds end-to-end against the real GitHub API. | A (Item 6) |
| `phaseA_item7_real_bootstrap_manual_gate` | `chelis-cli` | `cargo nextest run -p chelis-cli --test reef_install_bootstrap --run-ignored only -E 'test(=phaseA_item7_real_bootstrap_manual_gate)'` | Network access and a compatible published nautilus/coral/shoals dependency graph for the running compiler within the shared discovery bounds. Public releases work anonymously; optional `GITHUB_TOKEN` or `gh auth login` avoids the anonymous API rate limit. Expected: default bootstrap installs the complete graph in dependency order, every pair/hash/compiler pin verifies, and an independent offline project resolution accepts the installed roots. Missing compatible publication is an ecosystem availability failure; the offline same-binary absent→published fixture owns recurrence acceptance. Not run by default CI. | A (Item 7) |
| `phaseA_item8_real_github_manual_gate` | `chelis-cli` | `GITHUB_TOKEN=$(gh auth token) cargo test -p chelis-cli --test reef_build_autofetch phaseA_item8_real_github_manual_gate -- --ignored --exact` | `GITHUB_TOKEN` available; expected: `chelis reef build` against a project that depends on a published shell succeeds end-to-end against an empty `$CHELIS_REEF_HOME`, with auto-fetch supplying the bytes. | A (Item 8) |
| `phaseA_item9_real_github_manual_gate` | `chelis-cli` | `GITHUB_TOKEN=$(gh auth token) cargo test -p chelis-cli --test reef_lockfile_remote_origin phaseA_item9_real_github_manual_gate -- --ignored --exact` | `GITHUB_TOKEN` available; expected: a `--from-github` install records `remote_origin`, then `chelis reef install --from-lockfile` against a fresh registry replays that install and validates pinned hashes. | A (Item 9) |
| Phase M Metal correctness suite (per-test names registered when wired in M6) | `chelis-backend-metal` | `cargo test -p chelis-backend-metal --test gpu_correctness -- --ignored --test-threads=1` | Apple Silicon Mac (M1+) with a usable Metal device (verified locally on M3 + Command Line Tools `clang++ -framework Metal -framework Foundation`); Xcode not required. Expected: every `#[ignore]`'d test in `gpu_correctness.rs` exits 0 with output within the documented Metal f32 tolerance of the `chelis-ir` evaluator. Wider tolerance than HIP for kernels using MSL fast-math `exp`/`log`/`sqrt` is allowed and recorded per-kernel in the test report. | M6 |
| Integer unary and Grad device execution | `chelis-backend-metal` | `cargo nextest run -p chelis-backend-metal --test integer_abs_guard --run-ignored all` | Apple Silicon Metal device and Command Line Tools. Expected: exact bytes for all four signed integer abs widths, exact MIN traps, literal and parameter-weight gradients, direct integer-to-f16/bf16/f32 rounding, and empty Abs/Cast/Expand outputs with shape preservation and nonempty/trap controls. Default CI runs the emission controls; the five device execution tests are manual. | Numeric Phase 3 |
| Integer unary and Grad HIP execution | `chelis-backend-hip` | `.venv/bin/python scripts/hip_test.py -p chelis-backend-hip --test integer_abs -- --ignored --test-threads=1` | HIP device and `hipcc`. Expected: all four signed integer abs widths preserve exact bytes, all minimum-value cases trap, and the lowered integer-weight gradient returns its analytic weights or the minimum-value trap. Default CI executes the kernel bodies with CPU intrinsic shims and checks emission; this device launch test is manual. | Numeric Phase 3 |
| `bitwise_exact_signed_width_gpu_matches_reference` | `chelis-backend-metal` | `cargo test -p chelis-backend-metal --test gpu_correctness bitwise_exact_signed_width_gpu_matches_reference -- --ignored --test-threads=1` | Apple Silicon Metal GPU; expected: all five bitwise operations return the exact reference signed-width result at i8/i16/i32/i64, including counts at and beyond width | chelis#2702 |
| `bitwise_first_negative_shift_gpu_reports_exact_count` | `chelis-backend-metal` | `cargo test -p chelis-backend-metal --test gpu_correctness bitwise_first_negative_shift_gpu_reports_exact_count -- --ignored --test-threads=1` | Apple Silicon Metal GPU; expected: first negative shift count is reported with the exact [05-OP-47] diagnostic at every signed width | chelis#2702 |
| `build_c_list_combinator_program_has_zero_definitely_lost_under_valgrind` | `chelis-cli` | `cargo test -p chelis-cli --test cli build_c_list_combinator_program_has_zero_definitely_lost_under_valgrind -- --ignored --nocapture` | `valgrind` and `gcc` on the PATH (Linux; unavailable on macOS arm64, and installed in no CI job). Expected: valgrind reports **0 bytes definitely lost** for a compiled `map`/`filter` pipeline, with no suppression file. This is the standing leak oracle for chelis#943's in-place accumulation claim; the default `build_c_runs_iter_foundation_and_matches_eval_output` test separately locks all five `map`/`filter`/`scan`/`partition`/`flat_map` emit paths to the in-place helpers. The valgrind gate runs in no continuous job, so it must be run by hand when the combinator emit paths or `chelis_list_*` change. | chelis#2333 |
| `cooperative_unwind_precedes_the_backstop_on_an_idle_box` | `chelis-cli` | `cargo nextest run -p chelis-cli --test issue_914_eval_timeout cooperative_unwind_precedes_the_backstop_on_an_idle_box -- --ignored` | An otherwise idle box: one-minute load average below the core count. Expected: `chelis eval --timeout 2` on a slow program unwinds cooperatively, so stderr carries the documented timeout message and NOT the watchdog's `forced exit` suffix. This is a quality-of-implementation property with a load precondition the default suite cannot hold, which is why it is ignored rather than asserted in CI (chelis#1607). | chelis#1607 |
| `a_starved_box_falls_back_to_the_forced_exit` | `chelis-cli` | `cargo nextest run -p chelis-cli --test issue_914_eval_timeout a_starved_box_falls_back_to_the_forced_exit --test-threads=1 -- --ignored` | An otherwise idle box to start with. The row oversubscribes every core tenfold for a few seconds and will make the machine briefly unresponsive, so run it alone. Expected: the watchdog's hard-exit backstop fires and stderr carries both the documented prefix and the `forced exit` suffix. The negative twin of the row above: without it, deleting every cancellation poll would leave that row green on a fast box. | chelis#1607 |
| `timeout_trips_cooperatively_during_the_front_end` | `chelis-cli` | `cargo test -p chelis-cli --test issue_930_frontend_timeout timeout_trips_cooperatively_during_the_front_end -- --ignored --nocapture` | A quiet machine (the assertion is a wall-clock bound: the 1500-declaration compile must be interrupted with `elapsed + 1s < 7s`; contention voids it — 2,434s vs 24s measured on this repo's suites under load). Expected: exit nonzero from the subprocess, `timed out` on stderr, within the bound. Owning issue chelis#930; runs in no continuous job by design. | chelis#930 |
| `std_datetime_every_day_of_the_range_in_compiled_c` | `chelis-cli` | `cargo nextest run -p chelis-cli --test std_datetime_oracle --run-ignored only` | Native C toolchain and the checkout's `.venv`. Expected: `STD DATETIME ORACLE: PASS (... on lanes eval+c; 7304484 days in day rows, ...)`, meaning every day of the range in compiled C and every day from 1900 through 2100 on `chelis eval` match `scripts/datetime_reference.py`. | Std.Datetime S1 (chelis#2859) |
| `std_decimal_large_corpus_agrees_with_the_reference_on_eval_and_c` | `chelis-cli` | `cargo nextest run -p chelis-cli --test std_decimal_oracle --run-ignored only` | A native C toolchain and the checkout's uv Python 3.11 (`.venv`). Expected: the harness's final line is `STD DECIMAL ORACLE: PASS (... on lanes eval+c; large corpus)`, meaning every case on `chelis eval` and in compiled C equals `scripts/decimal_reference.py` exactly: decimals as canonical text, floats as bit patterns, failures as function and kind with the detail matched against the pinned message shape and spelled identically on both lanes. The large corpus multiplies the default corpus's seeded random values, arithmetic, division, parse spellings, float conversions and f32 midpoint witnesses by 25, crosses every rounding and float-conversion input with every scale and mode, observes every twin of a `try_` form on every accepted input (the default corpus rotates modes for seeded inputs and observes every fourth), and samples 12 failure programs per category, function, kind and reason; `.venv/bin/python scripts/decimal_differential.py --list --large` prints its composition. The unignored `std_decimal_agrees_with_the_reference_on_eval_and_c` runs the default (edge) corpus on both lanes in the weekly `heavy-e2e.yml` `module-oracles` job; pull-request CI runs `std_decimal_canary_agrees_with_the_reference_on_eval_and_c`, a few hand-picked edge inputs with no failure programs. The Std.Decimal row under Compiler feature acceptance gates runs the default corpus on demand. Against any other binary, run `.venv/bin/python scripts/decimal_differential.py --large --chelis <binary>`; its C lane then compiles the emitted source with the command `chelis build --target c --emit-c` prints unless `--toolchain-json` supplies one. On failure the problems are listed by class (`value`, `program`, `stray-output`, `failure-missing`, `failure-kind`, `failure-detail`, `lane-message`). | Std.Decimal (chelis#2778) |

## Runtime bundle device acceptance

For runtime bundle identity (#1354), the full
`.venv/bin/python scripts/runtime_bundle_oracle.py` acceptance runner records
the HIP and Metal commands above as **unrun** while verifying their host staging.
Its `PASS` does not claim device execution; run the two device gates on their
respective hardware and record those results separately.

## Portable core prerequisites

The portable core commands use the Rust toolchain and components declared in
`rust-toolchain.toml`, including the Thumb target and `llvm-tools`.
Run `rustc --version` from the checkout with no `RUSTUP_TOOLCHAIN` override to
let rustup install that declaration. The shared consumer helper queries the
selected compiler's host library directory and prepends its sibling tool
directory to `PATH`; a missing or non-executable `llvm-ar` fails acceptance.
An explicit `RUSTUP_TOOLCHAIN` or `RUSTC` override must provide the matching
LLVM tools too. No ambient archiver substitutes for that component.

Consumers whose dependency graph reaches CORE-MATH also need Clang with
128-bit `_BitInt` support on the bare target and the repository's native C
build prerequisites. Clang compiles the freestanding C objects with the
CORE-MATH build's strict arithmetic flags; the selected LLVM tools archive them.

## Version core portability

Run `.venv/bin/python scripts/version_core_oracle.py` from the repository root.
It needs the pinned Rust toolchain, `thumbv7em-none-eabi`, `cargo-nextest`,
and the checkout's uv-managed Python environment.
`python3` must execute from `PATH` for the shim fixtures.
The target appears in the toolchain file.

Success means exit zero and the final line `version core oracle: PASS`.
The command compiles an independent target consumer, checks its dependency graph,
and executes a host consumer with zero allocations during predicate calls.
It also checks installer and conformance decisions, shim resolution, and failure controls.

Linux integration support runs this command in its domain slice.
macOS nightly validation runs it on workspace shard one.
Default PR CI does not execute this complete command.
Target compilation does not prove device execution.
Owner: chelis#3977.

## Syntax core portability

Run `.venv/bin/python scripts/syntax_predicate_core_oracle.py` from the repository root.
It needs the pinned Rust toolchain, `thumbv7em-none-eabi`, `cargo-nextest`, Git, and the checkout's uv-managed Python environment.
The [shared prerequisites](#portable-core-prerequisites) include Clang and the
matching LLVM tools for the syntax graph's CORE-MATH dependency.
Native consumers use `chelis-syntax-host::NativeStack`.
Embedded consumers must supply their allocator and `StackServices` implementation.

A shallow checkout needs access to the canonical repository to fetch the pinned baseline.
A complete local clone uses its existing history.

Success means exit zero and the final line `syntax core oracle: PASS`.
The command checks:

- Isolated target builds with default features enabled and disabled, plus the explicit pipe-migration feature.
- Dependency rejection for host services and compilation failure when a caller omits its stack service.
- Fixed-revision syntax, diagnostics, spans, JSON, bincode, formatter, and macro parity.
- Allocation counts and requested bytes for four source cases across parser, formatter, macro, and resugar operations.
- Native syntax suites, parser stack limits, request-state isolation, compiler integration, and real CLI rejection behavior.

Linux integration support runs this command in its domain slice.
macOS nightly validation runs it on workspace shard one.
Default PR CI does not execute this complete command.
The native measurements do not prove device execution or device memory capacity.
Owner: chelis#3979.

## Reef bootstrap core portability

Run `.venv/bin/python scripts/reef_bootstrap_core_oracle.py` from the repository root.
It needs the pinned Rust toolchain, `thumbv7em-none-eabi`, `cargo-nextest`, and the checkout's uv-managed Python environment.
`python3` must execute from `PATH` for the CLI fixtures.

Success means exit zero and the final line `reef bootstrap core oracle: PASS`.
The command checks:

- Independent target consumers with default features enabled and disabled, without package dependencies.
- A host consumer with an explicit allocator, exact graph orders, and typed errors.
- Conflict precedence, missing-edge order, cycle paths, repeated occurrences, and a long iterative chain.
- Real Reef and CLI fixtures for requirements, diagnostics, artifact failure, fetch counts, and retry state.
- Test identities, complete execution results, public API rejection, and negative dependency controls.

The existing real-release manual gate remains separate because it needs a compatible published shell graph.
Linux integration support executes this command in its domain slice.
macOS nightly validation executes it on workspace shard one.
Default PR CI does not execute the complete command.
Target compilation does not prove device execution, and host execution does not prove firmware acceptance.
Owner: chelis#3984.

## Shell metadata core portability

Run `.venv/bin/python scripts/shell_metadata_core_oracle.py` from the repository root.
It needs the pinned Rust toolchain, `thumbv7em-none-eabi`, `cargo-nextest`, Git, and the checkout's uv-managed Python environment.
Native build prerequisites remain necessary for the Reef and CLI checks.

The oracle uses the original implementation at commit `7ab8af85c193cd2a29979adb5b003c9a6d19ded7` without source changes.
A shallow checkout needs access to the canonical repository to fetch that commit.
Missing baseline evidence fails acceptance.

Success means exit zero and the final line `shell metadata core oracle: PASS`.
The command checks:

- Independent target consumers with default features enabled and disabled, without host dependencies or target `std` features.
- Real host consumers with an explicit allocator, `NativeStack`, and typed validation failures.
- All current metadata fields, type-variable restrictions, collection contracts, canonical identities, and first-error order.
- Fixed-revision CHB 8 bytes, decoded values, malformed-byte diagnostics, and embedded bundle digests.
- Both revisions' actual embedded shell/archive pairs, frozen with their declared package and compiler identities and independently checked digests; both implementations read each identical pair and their complete snapshots must match without version or hash normalization.
- Host codec and filesystem behavior, real Reef and CLI artifact rejection, and unchanged registry state after rejection.
- Mandatory test execution, obsolete public API rejection, host dependency rejection, and acceptance failure controls.
- Matching snapshots with missing metadata fields or invalid collection and scalar evidence fail acceptance.

The core validates metadata, not archive integrity or publisher identity.
Reef retains the complete artifact and package identity checks.

Linux integration support executes this command in its domain slice.
macOS nightly validation executes it on workspace shard one.
Default PR CI does not execute the complete command.
Target compilation does not prove device execution or allocator capacity.
Owner: chelis#3986.

## Certificate arithmetic core portability

Run `.venv/bin/python scripts/certificate_core_oracle.py` from the repository root.
It needs the pinned Rust toolchain, `thumbv7em-none-eabi`, `cargo-nextest`, Git, and the checkout's uv-managed Python environment.
Native host checks need the platform's Clarabel BLAS provider.
Linux uses the configured system OpenBLAS provider.
macOS uses Accelerate.

The oracle compares against the unchanged implementation at commit `724e30db000c106633031c9d5b02cf3cbd39337d`.
A shallow checkout needs access to the canonical repository to fetch that commit.
Missing baseline source or evidence fails acceptance.

Success means exit zero and the marker `certificate core oracle: PASS`.
The command checks:

- Both independent target feature modes without target `std` features, host crates, or native solver dependencies.
- An independent executable with an explicit allocator and exact public API results.
- Polynomial normalization, large coefficients, singular PSD matrices, tiny negative pivots, error precedence, and affine repair.
- Fixed-revision arithmetic, canonical host outcomes, exact evidence, and native Clarabel production parity.
- Goal and interval binding, strict-goal rejection, and noncanonical block counts, matrix dimensions, and multipliers.
- Mandatory core and host test execution, both Python control suites, obsolete API rejection, and acceptance failure controls.
- Named Python control results reject an incomplete or skipped certificate suite before the PASS marker.

The six specified noncanonical certificate cases intentionally differ from the baseline.
The baseline admits these arithmetically valid certificates.
The candidate rejects them as `Unknown@Untrusted` with no qualifiers.
Arithmetic success alone does not authorize a proof.

Linux integration support executes this command in its domain slice.
macOS nightly validation executes it on workspace shard one.
Default PR CI does not execute the complete command.
Target compilation does not prove device execution, allocator capacity, or whole-pipeline portability.
Owner: chelis#3989.

## Numeric core portability

Run `.venv/bin/python scripts/numeric_core_oracle.py` from the repository root.
Use the pinned Rust toolchain, `thumbv7em-none-eabi`, `cargo-nextest`, Git, Clang, and the checkout's uv-managed Python.
The toolchain also needs `clippy` and `rustc-dev` for compiled authority checks.
Clang must support 128-bit `_BitInt` on the bare target.
The [shared prerequisites](#portable-core-prerequisites) supply the matching `llvm-ar`.
Native consumers also need the repository's normal C build prerequisites.

The oracle compares against immutable commit `8ff50b201c02ec0297a89b344805ddf7aab50fef`.
The baseline uses its own Cargo target directory.
The command removes baseline Cargo build artifacts before candidate authority and numeric tests.
A shallow checkout needs repository access to fetch that commit.
Missing source, failed commands, incomplete evidence, or skipped mandatory tests fail acceptance.
Success means exit zero and the final line `Numeric core oracle: PASS`.

The command checks:

- Default, no-default, `alloc`, `serde`, and combined target consumers without target `std` or host dependencies.
- Public scalar and tensor behavior, current random keys, named casts, activation graphs, traps, and error precedence.
- Exact wire bytes, host schema projections, observation, runtime conversions, runtime header bytes, and generated-C stdout.
- Each generated source/header pair under [01-CID-1], using the backend artifact validator. The validated program identity and complete source-name, symbol, and declaration map compare exactly across revisions. Source and definition commitments bind each artifact pair's implementation bytes.
- Zero scalar allocations and baseline-equivalent tensor allocation counts and requested bytes.
- Private construction, removed imports, numeric authority, and named shared and numeric Python failure controls.

Linux integration support executes the command in its domain slice.
macOS nightly validation executes it on workspace shard one.
Default PR CI does not execute the complete command.
Existing ignored numeric phase work remains outside this extraction claim.
Target compilation does not prove device execution, allocator capacity, or whole-pipeline portability.
Owner: chelis#3993.


## Type unification core portability

Run `uv run --managed-python --python 3.11 --no-project python scripts/type_unification_core_oracle.py` from the repository root.
Use the pinned Rust toolchain, `thumbv7em-none-eabi`, `cargo-nextest`, Git, and the managed Python environment.
Native consumers also need the normal compiler build prerequisites.

The oracle compares actual checked products against immutable pre-cutover commit `3ca99faa7a46158eb6a0d90c2c812a7e3a5f44c1`.
It creates a separate baseline checkout and target directory below the assigned root.
A shallow checkout needs repository access to fetch that commit.
Missing source, incomplete records, failed commands, unexpected compile success, or skipped mandatory tests fail acceptance.

The command checks:

- Isolated normal and serde graphs, with empty defaults and no target `std`, host inference, or DAG dependency.
- An allocator-backed target consumer and actual `Infallible` solver calls.
- Named shapes, precision, anchored spreads, occurs failures, and long-chain cache compression.
- Quantified boundaries, independent schemes, recursion exclusions, and current nominal and dtype forms.
- All deferred ledgers, correlated expand and reshape choices, cache transport, and shared-context isolation.
- Private witness fields, foreign evidence rejection, sink and checkpoint authority, and obsolete import rejection.
- Exact checked bytes, trees, metadata, statistics, and ordered diagnostic fields against the immutable source.
- Protected-operation interruption, callback-safe serialization, concrete `Send + Sync`, and independent mutable clones.
- Current host suites, downstream caller compilation, and Python failure controls.

Linux integration support executes this command in its domain slice.
macOS nightly validation executes it on workspace shard one.
Record these platform results separately.
Default PR CI does not execute the complete command.

Target compilation proves neither device execution nor device allocation capacity.
The extraction does not make the hosted checker or compiler pipeline portable.
The external approved `extract-type-unification-no-std-core` package remains design input, not a local planning tree.

## Effect analysis core portability

Run `uv run --managed-python --python 3.11 --no-project python scripts/effect_analysis_core_oracle.py` from the repository root.
Use managed Python 3.11, `PyYAML==6.0.3`, the repository Rust toolchain, `thumbv7em-none-eabi`, `cargo-nextest`, `llvm-tools`, and the native compiler prerequisites.
Run from a clean source commit.
Linux and macOS must execute the same complete command at that exact head.

The oracle compares actual host results against immutable source `949d8606bca101b825ea49b0df4719da99458e09`.
The baseline retains rows, annotations, checked bytes, owners, contexts, ordered diagnostics, supplied severities, and compiler outcomes.
Missing source, missing evidence, failed commands, unexpected compile success, and skipped mandatory tests fail acceptance.
A shallow checkout needs access to the source repository for the immutable baseline.

The command checks:

- Isolated default, no-default, and serde Thumb graphs without target `std`, hosted inference, native stack, or DAG dependencies.
- Independent analysis consumers and an explicit allocator-backed target consumer.
- Imported and recursive calls, builtin values, aliases, callbacks, shadowed definitions, handlers, declared bounds, and malformed metadata.
- Checked occurrence identity, checked reconstruction, type-totality rejection, target rejection before artifact production, prepared reuse, and optional row reporting.
- Full-host memory at 256 and 512 bindings, a 2.5 growth limit, and the retained environment-copy negative control.
- Nested and flat clone work at 20, 40, 80, and 160 operations, a 2.2 growth limit, and zero descendant clone work.
- Moved test identities, unchanged timing values, dependency controls, source ownership, and policy failure controls.

Evidence resides under `target/agents/effect-analysis-core/{linux,darwin}/run-*/`.
It includes inventories, unique execution identities, raw logs, command exits, consumer locks, artifact sizes, and SHA-256 hashes.
The source-wording carrier assertion retires explicitly, while all behavior and cost tests remain mandatory.

The vocabulary control first checks numeric dtype admission for rejection of its added variant.
A temporary control arm then exposes independent effect and runtime matches.
The control restores both source owners and retains the compiler output.

Linux integration support owns the command in its domain slice.
macOS nightly validation owns it on workspace shard one.
Default PR CI does not execute the complete command.

The embedding supplies allocation and stack policy.
Target compilation proves neither device execution nor stack or allocator capacity.
The extraction does not make host inference, target policy, or the complete compiler pipeline portable.
Existing metadata-admission and diagnostic-report limits remain unchanged.


## Checker core portability

Run `uv run --managed-python --python 3.11 --no-project python scripts/checker_core_oracle.py` from a clean source commit.
Use managed Python 3.11, `PyYAML==6.0.3`, Rust 1.98.0, matching LLVM tools, `thumbv7em-none-eabi`, `cargo-nextest`, and native compiler prerequisites.
Both hosted Linux and macOS must execute the same complete command at the exact implementation head.

The immutable comparison source is `7e6c0aa438c635889fd78c819ea7efffa86a9409`.
The corpus retains both checker ingresses, complete checked bytes, signatures, local ascriptions, owner evidence, contexts, ordered diagnostics, and supplied severities.
Missing source, incomplete evidence, failed commands, unexpected compile success, and skipped mandatory tests fail acceptance.

The command checks:

- Isolated default, no-default, and serde graphs without target `std`, host inference, native stacks, or DAG dependencies.
- Independent inference, checked IR, typed input, declared-surface, context, linearity, and descriptor consumers.
- Private witnesses, checkpoints, completion tokens, native checked products, proof pairs, effect-only reconstruction, and pipeline artifacts.
- Nested and concurrent isolation, cancellation, recursive abort restoration, opacity policy, and native stack failures.
- Full-host allocation and work fixtures, original stack resources, retained negative controls, and cache rerun counters.
- Canonical ABI validation order, descriptor layouts, generated headers, and native metadata behavior.
- Existing numeric, type-unification, DAG, effect-analysis, generalization, and checkpoint obligations.
- Actual moved execution identities, unchanged measured timing values, exact CI ownership, and compiler failure controls.

Evidence resides under `target/agents/checker-core/{linux,darwin}/run-*/`.
Retain source digests, compiler identities, consumer locks, raw output, exact exits, inventories, execution identities, artifact sizes, and SHA-256 hashes.
Obsolete implementation-spelling assertions retire explicitly without replacement wording tests.

Linux integration support owns the complete command in its domain slice.
macOS nightly validation owns it on workspace shard one.
Default PR CI does not execute the complete command.
Dedicated exact-source acceptance must pass on both platforms before source merge.

The embedding supplies allocation and enough stack capacity.
Target compilation does not prove device execution or resource capacity.
The native checker facade and complete compiler pipeline still need `std`.
Existing metadata-admission, cache-trust, and diagnostic-report limits remain unchanged.
Owner: chelis#4054.

## Compiler feature acceptance gates

The incremental [eval-performance suite](eval_performance.md) runs its sparse
index allocation oracle in default PR CI. Its full convolution caller is manual:
`cargo nextest run -p chelis-ir --test eval_performance --run-ignored only -E 'test(=eval_performance_convolution_index_witness)' --no-capture`.
Expected success: every output bit matches the direct canonical-tree reference
and evaluation finishes within 90 seconds with peak live heap increase below
32 MiB on an idle runner. Owner: chelis#828, streamed convolution (chelis#3592).

The full pointwise contraction pair is manual:
`cargo nextest run --release -p chelis-ir --test eval_performance --run-ignored only -E 'test(=eval_performance_pointwise_pair_witness)' --no-capture`.
Expected success: every output bit agrees with the canonical-tree/scalar-GELU
reference, evaluation finishes within 90 seconds, and peak live heap increase
stays below 96 MiB on an idle runner. Default PR CI runs smaller bit and heap
controls. Owner: chelis#828, private exact contractions (chelis#3588).

The ordered-scan gradient row runs in default PR CI:
`cargo nextest run -p chelis-ir --test eval_performance -E 'test(=eval_performance_ordered_scan_gradient_linear_storage)' --no-capture`.
It checks every suffix at lengths 4,096 and 65,536, bounds the graph at twelve
nodes and measured peak heap at `128 * numel + 1 MiB`, and prints allocation
and wall-time receipts. The C emission row is
`cargo nextest run -p chelis-backend-c --test issue_3414_compact_cumsum --no-capture`;
it compares source size at 16, 64 and 4,096 elements. Owner: ordered scans
([05-OP-33], chelis#3414). These bounds cover the named rows, not full models.

The suite's full-size movement/reduction witnesses are also manual:
`cargo nextest run -p chelis-ir --test eval_performance --run-ignored only -E 'test(/large_window_movement_coordinates|large_axis_reduction_coordinates/)' --no-capture`.
Expected success: exact element/reduction values and the documented heap budgets
at 19,668,992 elements. Default PR CI runs the smaller allocation controls.
Owner: chelis#828, movement/reduction scratch (chelis#3589 and chelis#3590).

| Gate | Command | Expected success | Owner |
|---|---|---|---|
| Keyed randomness corpus | `.venv/bin/python scripts/keyed_randomness_oracle.py` | `KEYED RANDOMNESS ORACLE: PASS` and a fresh exact-SHA receipt with all 91 selected identities passing, none failed/skipped/unrun, and the retired-dispatch tripwire passing. Requires a clean committed task worktree, its uv Python 3.11, Cargo/nextest and a native C toolchain. Manual: not dispatched by default CI. [Corpus and limits](keyed_randomness_oracle.md); `par` is a typed refusal, and shell release is separate. | chelis#2413 |
| Core-fragment eval/C parity receipt | `.venv/bin/python scripts/core_fragment_parity_receipt.py --chelis <sealed chelis binary> --corpus <corpus>=<checkout> --out target/parity-receipt` | Exit 0 with a final `RECEIPT: PASS` line. Requires one `--corpus` argument per corpus that `tests/corpus/core_fragment_parity/manifest.json` pins, each a checkout at the manifest's exact revision, a native C toolchain, and a **sealed-runtime** `chelis` build (`cargo build -p chelis-cli --bin chelis --features sealed-runtime`) — a development-mode build fails the pin check by design. A generated corpus is passed the same way; the receipt consumes its captures and does not generate them. Exit 3 means every failure is a tracked known divergence, 1 means at least one is not, and 2 means the run could not start. Build the compiler to a target directory a default-feature `cargo` invocation will not overwrite, or the pin check will fail on the next run. Manual: not dispatched by default CI. [Contract](../spec/design/core_fragment_parity_corpus.md); the fast default-run logic oracle is `scripts/test_core_fragment_parity_receipt.py`. | chelis#2102 |
| Metal backend has no Apple-SDK Rust dependencies | `cargo tree -p chelis-backend-metal --prefix none --no-dedupe` | No output line starts with `metal v`, `objc v`, `objc-foundation v`, `objc_id v`, `objc_exception v`, `cocoa v`, `core-graphics v`, `core-foundation v`, or `block v`. Checks the property `spec/08-backends.md` §4 states; run it when the crate's dependencies change. Manual: not dispatched by default CI. | `spec/08-backends.md` §4 |
| Exact evaluator/C gate (native Nix check) | `nix build .#checks.x86_64-linux.lane-check` | A configured native Linux x86-64 builder with sandboxing; exit 0 and `result/report.ndjson` containing one passing record for every exact-safe corpus program plus a passing, non-vacuous summary. The output carries locked provenance and measured compiler/runtime identities. Run `chelis lane-check tests/corpus/lane_check --json` only for unpinned local diagnosis, not acceptance. This check is enrolled in `nix flake check` on Linux; Darwin does not produce a verdict. | chelis#763 |
| Std.Decimal complete corpus and sweep | `cargo nextest run -p chelis-cli --test std_decimal_oracle --test std_decimal_failures` | A native C toolchain and the checkout's uv Python 3.11 (`.venv`). Expected: every non-ignored test of both targets passes, including `std_decimal_agrees_with_the_reference_on_eval_and_c`, whose harness ends with `STD DECIMAL ORACLE: PASS (... on lanes eval+c; default corpus)`, and `std_decimal_extreme_arguments_raise_no_primitive_trap`; the ignored large seeded corpus has its own row. Pull-request CI does not run these two tests; it runs their canaries, `std_decimal_canary_agrees_with_the_reference_on_eval_and_c` and `std_decimal_extreme_argument_canary_raises_no_primitive_trap`, and the weekly `heavy-e2e.yml` `module-oracles` job and a macOS nightly dispatch run the complete tests. A passing canary covers only the inputs it names. Run it when a change touches `packages/chelis-std/src/decimal.ch`, `scripts/decimal_reference.py` or `scripts/decimal_differential.py`. | Std.Decimal (chelis#2794) |
| Std.Decimal prove properties | `cargo nextest run -p chelis-cli --test std_decimal_properties` | The default toolchain. Expected: both tests pass. `std_decimal_properties_pass_at_the_default_samples_and_their_false_variants_fail` runs `chelis prove --tier fuzz-only` over `packages/chelis-std/properties/decimal.ch` in a staged copy of the package, requires every property to pass on fuzz evidence with 100 accepted samples, then negates each property's law and requires every negation to be refuted with a counterexample. Pull-request CI runs only `std_decimal_property_canary_passes_and_its_false_variants_fail`, which takes two samples of every property and refutes the negations of `decimal_round_is_idempotent` and `decimal_from_i64_round_trips`; the weekly `heavy-e2e.yml` `module-oracles` job runs the complete test. Run it when a change touches `packages/chelis-std/properties/decimal.ch`, `packages/chelis-std/src/decimal.ch` or the fuzz tier of `chelis prove`. | Std.Decimal (chelis#2946) |
| Std.Datetime differentials and extreme-argument sweep | `cargo nextest run -p chelis-cli --test std_datetime_oracle --test std_datetime_business_oracle --test std_datetime_zone --test std_datetime_failures` | A native C toolchain and the checkout's uv Python 3.11 (`.venv`). Expected: every non-ignored test of the four targets passes, including `std_datetime_agrees_with_the_reference_on_eval_and_c`, whose harness ends with `STD DATETIME ORACLE: PASS (... on lanes eval+c; ...)`; `std_datetime_business_agrees_with_the_reference_on_eval_and_c`, ending `STD DATETIME BUSINESS ORACLE: PASS (... on lanes eval+c; ...)`; `std_datetime_zone_agrees_with_zoneinfo_on_eval` and `std_datetime_zone_agrees_with_zoneinfo_on_c`, each ending `STD DATETIME ZONE ORACLE: PASS (9 zones, ...)`; and `std_datetime_extreme_arguments_raise_no_primitive_trap`. The ignored every-day test has its own row. Pull-request CI runs only each test's canary; the weekly `heavy-e2e.yml` `module-oracles` job and a macOS nightly dispatch run these five tests. Run it when a change touches `packages/chelis-std/src/datetime.ch`, `packages/chelis-std/src/datetime/*.ch`, or the datetime reference and differential scripts (`scripts/datetime_reference.py`, `scripts/datetime_differential.py`, `scripts/datetime_business_reference.py`, `scripts/datetime_business_differential.py`, `scripts/datetime_zone_differential.py`). | Std.Datetime (chelis#2970) |
| linspace large-count element oracle | `cargo nextest run -p chelis-cli --test issue_2992_linspace` | A native C toolchain. Expected: every non-ignored test passes, including the sixteen `linspace_<dtype>_<count>_matches_every_exact_rational_element` cases at counts 2049, 2050, 2051 and 4097 for `f16`, `bf16`, `f32` and `f64`, each of which compares every `chelis eval` element with the compiled C output and with the exact rational reference. Pull-request CI runs the 257, 258 and 300 cases of every dtype; the weekly `heavy-e2e.yml` `module-oracles` job runs the larger counts. Run it when a change touches `packages/chelis-std/src/tensor/construct.ch` or the evaluation or C lowering that `linspace` reaches. | linspace (chelis#3209) |

A cached/substituted Nix check is a prior builder's receipt. For fresh native
execution on the same hardware tuple, first build the check, then run
`nix build --rebuild --no-substitute .#checks.x86_64-linux.lane-check`;
the rebuild compares its new output with the cached result. Neither operation
turns a Darwin run into a Linux verdict.

The same gate exists as `.#checks.aarch64-linux.lane-check`. Run it on a native
arm64 Linux builder with sandboxing. The expected result and the rebuild
procedure are the same. Each verdict applies only to its own system.

## Developer-environment acceptance gates

These executable/manual gates are not ignored Rust tests. Run them from one
active Devenv shell unless the command itself tests shell entry.

| Gate | Command | Expected success | Owner |
|---|---|---|---|
| Concurrent Devenv entry | `.devenv/state/venv/bin/python scripts/devenv_entry_regression.py --workers 8` | The temporary checkout warms successfully; all eight entries either complete their entry graph and print their unique payload with exit 0 or fail nonzero without a payload; no `load-exports` race appears. Run from a committed head because the probe clones that head. | chelis#1431 |
| Warm Devenv startup | `.devenv/state/venv/bin/python scripts/devenv_startup_benchmark.py --samples 5` | JSON reports wall/user/system medians for ordinary, no-reload, task-skipped, and persistent payload modes plus the four-part decomposition. The persistent-session per-command median is materially below repeated ordinary entry. Run on a quiet, already-warm macOS worktree and record the output in the PR. | chelis#1432 and chelis#1433 |
| Kache executable cache | `devenv --profile kache-regression shell -- python scripts/kache_executable_cache_regression.py` | Compiler-API and CLI nextest suites pass in two clean checkouts, each with its own target beneath its checkout, while sharing one fresh probe-local Kache store; exact local-hit cache-entry metadata classifies restored test executables, the second reports restored bytes and no `cache_executables=false` bypass, no first-checkout path remains in a classified binary or dSYM file, and every restored Darwin binary/dSYM pair has matching nonempty Mach-O UUID sets. The separate `chelis:kache-test` smoke task supplies the no-Kache correctness control. | chelis#1426 and chelis#1427 |
| macOS domain-oracle child contract | Run `.devenv/state/venv/bin/python scripts/unrepresentable_domain_oracle.py` twice, then `.devenv/state/venv/bin/python scripts/test_unrepresentable_domain_oracle.py TestBoundedChild` | Both direct oracle runs end `ORACLE: PASS`; the planted hung child is killed within its unit-test bound and the diagnostic names its obligation, PID, state, timeout, and termination. `chelis-exec-preflight` and `python3 scripts/reap_orphans.py` remain green controls. | chelis#1429 |
| VS Code/Pylance analysis scope | Open the repository as a clean VS Code workspace, wait for initial Pylance indexing, and introduce then revert an intentional type error in a tracked Python positive-control file under `py/`, `bindings/python/`, `scripts/`, or `tests/`. | No large-source warning appears; the intentional error is reported; verbose Pyright and `.devenv/state/venv/bin/python scripts/check_pyright_scope.py` keep generated environments, Cargo targets, sibling worktrees, and Nix-store symlink targets outside the source set. | chelis#1430 |

## Not yet wired (named in spec, no `#[ignore]`'d test)

| Manual gate | Documented command | Prerequisite | Owner |
|---|---|---|---|
| Exhaustive binary32 gate, built-executable lane | Every binary32 input of `exp`, `log`, `sin`, `cos`, `tan`, `atan`, `tanh`, `erf`, and `erfc` through a `chelis build --target c` executable, compared bitwise with MPFR (`spec/design/correctly_rounded_math.md` §8 test 3); no test drives it yet | Default C toolchain and `gmpy2` in the checkout's `.venv`. Expected: zero misrounded inputs per function | chelis#2957 |
| Cross-host correctly rounded agreement | Build one transcendental corpus with GCC on x86_64-linux and with Clang on macOS arm64 and compare the observation bytes (`spec/design/correctly_rounded_math.md` §8 test 11); no workflow runs it yet | An x86_64-linux host with GCC and a macOS arm64 host with Clang. Expected: identical observation bytes | chelis#2957 |
| Keyed-draw effect check | `cargo run -q -p chelis-cli -- check $tmpdir/keyless_draw.ch` then `... keyed_draw.ch`, where the first holds `y = dropout(to_tensor([1.0f32, 1.0f32]), 0.5f32)` and the second `y = dropout(key_from_seed(42i64), to_tensor([1.0f32, 1.0f32]), 0.5f32)` | None beyond default toolchain; expected: first check reports `ArityMismatch` for the keyless draw, second reports score 1 with no errors and no effect | `spec/04-type-system.md` §7.1 |
| Linearity buffer-reuse check | A hand-written program allocates two large tensors and consumes one to produce another; the compiler accepts it and the runtime does not double-free | None beyond the default toolchain | `spec/04-type-system.md` §8 |
| Custom macro expansion check | Define a custom `attention(q, k, v)` macro in Surf, expand it, and verify the Deep matches the documented expansion | None beyond the default toolchain | `spec/02-surf-syntax.md` P5b |
| MCP agent check | Connect an MCP-capable agent to `chelis tide mcp`; have the agent perform documented compiler tasks | MCP-capable agent client | `spec/09-tide.md` §8 |
| Editor host check | Open a `.ch` file in VS Code with the Chelis extension; observe live diagnostics, hover, Deep toggle, fitness score | VS Code (or Cursor / Windsurf) + Chelis extension installed | `spec/09-tide.md` §9 |
| `chelis cove` user check | A user (not the developer) runs `cargo run -p chelis-cli -- cove --file examples/mnist.ch`; sees Deep, edits Surf, observes live fitness/diagnostics, triggers compile/eval inside the TUI | None beyond default toolchain | `spec/09-tide.md` §10 |

## Also See

- [`phase_oracles.md`](phase_oracles.md) — every numbered phase with its acceptance oracle command
- [`/AGENTS.md`](../AGENTS.md) / [`/CLAUDE.md`](../CLAUDE.md) — the agent contract that makes this index mandatory; see the manual-gates rule under "Change Hygiene"
- [`local_hip_environment.md`](local_hip_environment.md) — local ROCm/HIP runbook for HIP manual gates
- [`local_macos_environment.md`](local_macos_environment.md) — macOS first-exec (syspolicyd) wedge runbook; preflight probe `scripts/preflight_exec_probe.py`
- [`spec/design/phase1a_kernel_codegen.md`](../spec/design/phase1a_kernel_codegen.md) — owning HIP gate spec
- [`spec/design/chelis_phase2_plan.md`](../spec/design/chelis_phase2_plan.md) — Phase 2 manual gate descriptions
- [`spec/design/chelis_phase3_plan.md`](../spec/design/chelis_phase3_plan.md) — Phase 3 manual gate descriptions

## DAG-core portability

Command:

```sh
uv run --managed-python --python 3.11 --no-project python scripts/dag_core_oracle.py
```

The DAG extraction owns this gate.
Run the same command on hosted Linux and macOS after the edit phase.
Success means that every acceptance lane exits zero.
Missing prerequisites or missing evidence fail the command.

Prerequisites include managed Python 3.11, the repository Rust toolchain, `thumbv7em-none-eabi`, native C tools, and the numeric-core target toolchain.
The immutable source base is `3ca99faa7a46158eb6a0d90c2c812a7e3a5f44c1`.
Use isolated target directories under this worktree.
The oracle creates separate baseline and standalone consumer graphs.

Evidence includes default and no-default Thumb builds, standalone `alloc`, an explicit allocator, dependency features, and negative dependency controls.
Real host graphs test AD against `2*x`, fusion, ownership, symbolic shape edges, declaration owners, roots, remaps, spans, reuse, copies, and drops.
Malformed graph and checked-name fixtures test rejection before execution.
JSON, bincode, numeric payloads, diagnostics, transform outputs, graph scale, and per-pass allocation costs retain fixed-base comparison.
Public binding maps retain `chelis_unord`.
Hash-based graph lookups use fixed hashes.

The production lanes compare native C execution and C/HIP/Metal source, headers, span comments, and admission diagnostics.
Native output, toolchain, admission, and complete Metal artifacts compare against `137ba12e2cf9bcdcac4b4d3ed3662832a93e44a4`.
Complete C/HIP generated artifacts compare against `ec322a9568c09cf73a4855860227aa9d86fc2d32`, which owns private tensor-helper sharing.
The earlier graph, wire, transform, allocation, and historical behavior reference stays fixed.
Both generated-artifact comparisons include support headers, source spans, and source/header seals without text normalization.
Build lanes use `--emit-c` and compare native compiler flags.
Raw logs retain build paths and archive hashes.
Host suite commands use the Cargo feature requirements from each source manifest.
HIP and Metal source evidence does not establish GPU device execution.
Thumb compilation does not establish microcontroller execution, stack capacity, or allocator capacity.
Source lowering, evaluation, host diagnostics, ABI layout admission, and production stage order remain host responsibilities.


## Portable IR extraction

Run the complete command from a clean source commit:

```sh
uv run --managed-python --python 3.11 --no-project python scripts/ir_core_oracle.py
```

The `ir-core` integration support phase runs the same command.
Independent Linux and macOS jobs retain complete evidence under `target/agents/ir-core/`.
The command retains the immutable baseline, exact case identities, semantic corpus, and full evaluation cost witnesses.
Six other ignored cases retain their historical or manual obligations.
The complete command has no reduced-selection mode.
Baseline-only capture does not establish implementation acceptance.

The caller supplies allocation, stack services, cancellation access, and operation-local caches.
Native authority remains in `chelis-ir`.
Thumb compile and link checks do not establish device execution or whole-pipeline portability.
