# WarpDRF-Faial llama.cpp Finding Inventory

This file is generated from `classifications.json` and the analyzer reports.
Counts in different families are incidence counts: an instance may occur in more than one family.

| Family | Component | Instances | Solver findings | Classification | Root cause |
| --- | --- | ---: | ---: | --- | --- |
| Vector-attention indexing | Memory | 1 | 10 | False positive | Missing shared-slice and output-index injectivity facts. |
| Tiled-attention ownership | Memory | 1 | 2 | False positive | Missing warp-index and output-tile injectivity facts. |
| ID output indexing | Memory | 1 | 3 | False positive | The checker does not know that a full-warp reduction returns the same value to every lane. |
| Duplicate-ID collision | Memory | 1 | 1 | Input-conditional | Duplicate input IDs can make two lanes write different values to the same shared entry. |
| ID shared-memory handoff | Memory | 1 | 1 | Confirmed | A shuffle coordinates register values but does not order the shared-memory write before the read. |
| MMVF shared-slot writes | Memory | 4 | 6 | Confirmed | All lanes write one per-warp shared slot. |
| Shared reduction-buffer reuse | Memory | 1 | 1 | Confirmed | A second block reduction reuses the shared partial-sum buffer before every warp has finished reading it from the first reduction. |
| MXFP4 scatter ownership | Memory | 2 | 2 | Caller-discharged | The analyzer lacks lane-group ownership and inverse-map uniqueness. |
| Q8 scatter ownership | Memory | 6 | 27 | Caller-discharged | The analyzer lacks packed-field ownership and inverse-map uniqueness. |
| SSM output layout | Memory | 2 | 2 | Caller-discharged | The analyzer does not know that result and state regions are disjoint. |
| MoE post-bias NaN | Memory | 12 | 12 | Input-conditional | NaN-sensitive lane disagreement after bias addition. |
| Vector-attention participation | Participation | 1 | 3 | False positive | The checker loses block-uniform bounds and warp-aligned tid ranges. |

## Vector-attention indexing

- **Component:** Memory
- **Classification:** False positive
- **Root cause:** Missing shared-slice and output-index injectivity facts.
- **Validation:** Manual index checks show that KQ slices are disjoint or barrier ordered and that tid and block coordinates make the output stores injective.
- **Repair/contract:** Teach the analyzer the template geometry and pointer-slice separation.
- **Governing control:** Template bounds and block-uniform loop bounds in fattn-vec.cuh.
- **Representative:** `ggml/src/ggml-cuda/fattn-vec.cuh#flash_attn_ext_vec`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-1f59c58dd1`, `memo-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-2aa257ce47`, `memo-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-3386b8eceb`, `memo-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-5840e4e09e`, `memo-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-78f1e39291`, `memo-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-871b74089a`, `memo-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-8f1d32a3e8`, `memo-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-91b3b18a8b`, `memo-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-91d550812e`, `memo-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-f6f0d94c61`
- **Affected instances:**
  - `ggml/src/ggml-cuda/fattn-vec.cuh#flash_attn_ext_vec`

## Tiled-attention ownership

- **Component:** Memory
- **Classification:** False positive
- **Root cause:** Missing warp-index and output-tile injectivity facts.
- **Validation:** The Q_tmp write is performed by one lane for each distinct threadIdx.y slice; dst_meta is indexed by the block's output tile.
- **Repair/contract:** Expose the compile-time tile ownership relations to the solver.
- **Governing control:** threadIdx.x == 0 and threadIdx.y % np != 0.
- **Representative:** `ggml/src/ggml-cuda/fattn-tile.cuh#flash_attn_tile`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-fattn-tile-cuh-flash-at-397e4b4d6b`, `memo-ggml-src-ggml-cuda-fattn-tile-cuh-flash-at-5775991a69`
- **Affected instances:**
  - `ggml/src/ggml-cuda/fattn-tile.cuh#flash_attn_tile`

## ID output indexing

- **Component:** Memory
- **Classification:** False positive
- **Root cause:** The checker does not know that a full-warp reduction returns the same value to every lane.
- **Validation:** Equating the reduction result across lanes makes the three output indices disjoint.
- **Repair/contract:** Model uniform full-warp reduction results.
- **Governing control:** The write_inverse output branches.
- **Representative:** `ggml/src/ggml-cuda/mmid.cu#mm_ids_helper@mmid_139`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-mmid-cu-mm-ids-helper-i-8e6c990545`, `memo-ggml-src-ggml-cuda-mmid-cu-mm-ids-helper-i-9e3b740324`, `memo-ggml-src-ggml-cuda-mmid-cu-mm-ids-helper-i-bb2c39629c`
- **Affected instances:**
  - `ggml/src/ggml-cuda/mmid.cu#mm_ids_helper@mmid_139`

## Duplicate-ID collision

- **Component:** Memory
- **Classification:** Input-conditional
- **Root cause:** Duplicate input IDs can make two lanes write different values to the same shared entry.
- **Validation:** A duplicate-ID witness confirms the shared write collision; randomized unique-ID inputs do not reproduce it.
- **Repair/contract:** Require unique IDs or serialize colliding updates.
- **Governing control:** iex_used != -1.
- **Representative:** `ggml/src/ggml-cuda/mmid.cu#mm_ids_helper@mmid_139`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-mmid-cu-mm-ids-helper-d-c61c02e87f`
- **Affected instances:**
  - `ggml/src/ggml-cuda/mmid.cu#mm_ids_helper@mmid_139`

## ID shared-memory handoff

- **Component:** Memory
- **Classification:** Confirmed
- **Root cause:** A shuffle coordinates register values but does not order the shared-memory write before the read.
- **Validation:** The write/read handoff remains unordered even when input IDs are unique.
- **Repair/contract:** Add a warp memory barrier before the shared read or prove that the accesses cannot conflict.
- **Governing control:** iex_used != -1.
- **Representative:** `ggml/src/ggml-cuda/mmid.cu#mm_ids_helper@mmid_139`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-mmid-cu-mm-ids-helper-d-fae40668f1`
- **Affected instances:**
  - `ggml/src/ggml-cuda/mmid.cu#mm_ids_helper@mmid_139`

## MMVF shared-slot writes

- **Component:** Memory
- **Classification:** Confirmed
- **Root cause:** All lanes write one per-warp shared slot.
- **Validation:** For block_size greater than the warp width, all lanes execute buf_iw[tid/warp_size] = sumf after the warp reduction. One warp therefore performs 32 unordered writes to one location.
- **Repair/contract:** Guard each per-warp shared write with tid % warp_size == 0.
- **Governing control:** block_size > warp_size at mmvf.cu:316-323.
- **Representative:** `ggml/src/ggml-cuda/mmvf.cu#mul_mat_vec_f@mmvf_395_2`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-mmvf-cu-mul-mat-vec-f-d-4109c2c05c`, `memo-ggml-src-ggml-cuda-mmvf-cu-mul-mat-vec-f-d-9eb9a57a66`, `memo-ggml-src-ggml-cuda-mmvf-cu-mul-mat-vec-f-d-c0aed00c58`
- **Affected instances:**
  - `ggml/src/ggml-cuda/mmvf.cu#mul_mat_vec_f@mmvf_395_2`
  - `ggml/src/ggml-cuda/mmvf.cu#mul_mat_vec_f@mmvf_395_3`
  - `ggml/src/ggml-cuda/mmvf.cu#mul_mat_vec_f@mmvf_405_2`
  - `ggml/src/ggml-cuda/mmvf.cu#mul_mat_vec_f@mmvf_405_3`

## Shared reduction-buffer reuse

- **Component:** Memory
- **Classification:** Confirmed
- **Root cause:** A second block reduction reuses the shared partial-sum buffer before every warp has finished reading it from the first reduction.
- **Validation:** With the 1024-thread launch, one warp can enter the next block_reduce call and overwrite s_sum while another warp still reads that buffer in the previous call.
- **Repair/contract:** Use separate shared buffers for the two reductions or add synchronization that orders the first read phase before the next write phase.
- **Governing control:** The consecutive block_reduce calls in group_norm_f32.
- **Representative:** `ggml/src/ggml-cuda/norm.cu#group_norm_f32@norm_300`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-norm-cu-group-norm-f32--a3c5426a3f`
- **Affected instances:**
  - `ggml/src/ggml-cuda/norm.cu#group_norm_f32@norm_300`

## MXFP4 scatter ownership

- **Component:** Memory
- **Classification:** Caller-discharged
- **Root cause:** The analyzer lacks lane-group ownership and inverse-map uniqueness.
- **Validation:** Within a row, lane_in_group and lane_id_32 guards select unique metadata and packed-value writers. Scatter destinations are distinct under the caller's compact-row inverse-map invariant.
- **Repair/contract:** Import inverse-map uniqueness and model the lane-group guards.
- **Governing control:** lane_in_group == 0 or lane_id_32 == 0 inside the scatter loop.
- **Representative:** `ggml/src/ggml-cuda/quantize.cu#quantize_mmq_mxfp4@quantize_660`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-quantize-cu-quantize-mm-4ccb56e65a`, `memo-ggml-src-ggml-cuda-quantize-cu-quantize-mm-932dae10d1`
- **Affected instances:**
  - `ggml/src/ggml-cuda/quantize.cu#quantize_mmq_mxfp4@quantize_660`
  - `ggml/src/ggml-cuda/quantize.cu#quantize_mmq_mxfp4@quantize_695`

## Q8 scatter ownership

- **Component:** Memory
- **Classification:** Caller-discharged
- **Root cause:** The analyzer lacks packed-field ownership and inverse-map uniqueness.
- **Validation:** iqs assigns a distinct packed byte group to each lane and the metadata predicates select one lane. Across token blocks, the compact-row inverse map gives distinct ib values.
- **Repair/contract:** Import inverse-map uniqueness and lower packed fields to disjoint byte ranges.
- **Governing control:** iqs modulo guards inside the per-slot output loop.
- **Representative:** `ggml/src/ggml-cuda/quantize.cu#quantize_mmq_q8_1@quantize_588`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-quantize-cu-quantize-mm-29f5de4aef`, `memo-ggml-src-ggml-cuda-quantize-cu-quantize-mm-6bbfe60217`, `memo-ggml-src-ggml-cuda-quantize-cu-quantize-mm-7016b084b3`, `memo-ggml-src-ggml-cuda-quantize-cu-quantize-mm-a140707bd0`, `memo-ggml-src-ggml-cuda-quantize-cu-quantize-mm-d22c74f86e`
- **Affected instances:**
  - `ggml/src/ggml-cuda/quantize.cu#quantize_mmq_q8_1@quantize_588`
  - `ggml/src/ggml-cuda/quantize.cu#quantize_mmq_q8_1@quantize_592`
  - `ggml/src/ggml-cuda/quantize.cu#quantize_mmq_q8_1@quantize_596`
  - `ggml/src/ggml-cuda/quantize.cu#quantize_mmq_q8_1@quantize_618`
  - `ggml/src/ggml-cuda/quantize.cu#quantize_mmq_q8_1@quantize_622`
  - `ggml/src/ggml-cuda/quantize.cu#quantize_mmq_q8_1@quantize_626`

## SSM output layout

- **Component:** Memory
- **Classification:** Caller-discharged
- **Root cause:** The analyzer does not know that result and state regions are disjoint.
- **Validation:** The two sites use y_warp below the state offset and s_warp at dst + s_off. The tensor layout supplied by the caller places the state region after the result region.
- **Repair/contract:** Carry the s_off region-separation contract into the kernel analysis.
- **Governing control:** lane-zero result store and lane-indexed state store.
- **Representative:** `ggml/src/ggml-cuda/ssm-scan.cu#ssm_scan_f32_group@ssm_scan_230`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-ssm-scan-cu-ssm-scan-f3-a3112bcc5d`
- **Affected instances:**
  - `ggml/src/ggml-cuda/ssm-scan.cu#ssm_scan_f32_group@ssm_scan_230`
  - `ggml/src/ggml-cuda/ssm-scan.cu#ssm_scan_f32_group@ssm_scan_240`

## MoE post-bias NaN

- **Component:** Memory
- **Classification:** Input-conditional
- **Root cause:** NaN-sensitive lane disagreement after bias addition.
- **Validation:** A lane-level witness with one post-bias NaN makes two lanes retain different winning experts and write ids[k]. Random non-NaN trials converge to one writer.
- **Repair/contract:** Sanitize after bias addition or require non-NaN post-bias scores.
- **Governing control:** max_expert modulo warp width selects the writer.
- **Representative:** `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_293`
- **Mechanical clusters:** `memo-ggml-src-ggml-cuda-topk-moe-cu-topk-moe-cu-fae9f8d348`
- **Affected instances:**
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_293`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_297`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_301`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_305`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_309`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_313`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_317`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_321`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_325`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_329`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_333`
  - `ggml/src/ggml-cuda/topk-moe.cu#topk_moe_cuda@topk_moe_337`

## Vector-attention participation

- **Component:** Participation
- **Classification:** False positive
- **Root cause:** The checker loses block-uniform bounds and warp-aligned tid ranges.
- **Validation:** Loop exits depend on block-uniform dimensions, while tid < D activates whole warps because supported D values are multiples of 32. Scalar feature conditions are also lane-uniform.
- **Repair/contract:** Propagate block-uniform scalar facts and prove warp alignment of tid bounds.
- **Governing control:** Block-uniform loops plus tid < D and feature-flag branches.
- **Representative:** `ggml/src/ggml-cuda/fattn-vec.cuh#flash_attn_ext_vec`
- **Mechanical clusters:** `part-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-30301fc054`, `part-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-abcb8b0c3a`, `part-ggml-src-ggml-cuda-fattn-vec-cuh-flash-att-c61e200679`
- **Affected instances:**
  - `ggml/src/ggml-cuda/fattn-vec.cuh#flash_attn_ext_vec`
