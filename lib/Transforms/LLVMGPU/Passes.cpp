//===- Passes.cpp - Nova GPU Pass Pipeline --------------------------------===//
//
// Defines the Nova GPU optimized compilation pipeline and the
// addNovaGPUBufferizePasses helper.
//
// The main entry point is addNovaGPUOptimizedPipeline(), which mirrors IREE's
// addGPUTileAndFusePassPipeline in LLVMGPU/Passes.cpp.  It drives the full
// tensor → PTX lowering sequence: Nova dialect lowering, TOSA conversion,
// tiling and fusion, GPU-aware bufferization, forall-to-gpu.launch conversion,
// NVVM lowering, and final LLVM IR generation.
//
//===----------------------------------------------------------------------===//

#include "Passes.h"
#include "Compiler/Dialect/nova/NovaOps.h"
#include "Compiler/Transforms/Passes.h"
#include "Compiler/Transforms/GenerateDynamicWrapper.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorDistribution.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Vector/Transforms/Passes.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Conversion/BufferizationToMemRef/BufferizationToMemRef.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
// Nova frontend translation passes
#include "Compiler/Translation/NovaToTosa/NovaToTosa.h"
#include "Compiler/Translation/NovaToGpu/NovaToGpu.h"
#include "Compiler/Translation/NovaToArith/NovaToArith.h"
#include "Compiler/Translation/NovaToLinalg/NovaToLinalg.h"
// TOSA conversion passes
#include "mlir/Conversion/TosaToLinalg/TosaToLinalg.h"
#include "mlir/Conversion/TosaToArith/TosaToArith.h"
#include "mlir/Conversion/TosaToSCF/TosaToSCF.h"
#include "mlir/Conversion/TosaToTensor/TosaToTensor.h"
// LLVM lowering
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/GPUCommon/GPUCommonPass.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
// VectorToSCF is used for HOST-SIDE scalarization only (rank-0 target).
// Do NOT use it inside gpu.module — it explodes vector transfers into
// scf.for loops, creating massive IR and slow compile times.
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
// VectorToGPU: converts vector.transfer ops to gpu.load/gpu.store with
// thread-level indexing.  Much faster to compile than the VectorToSCF path.
#include "mlir/Conversion/VectorToGPU/VectorToGPU.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/SCF/Transforms/Passes.h"
#include "mlir/Target/LLVMIR/Dialect/GPU/GPUToLLVMIRTranslation.h"
#include "Compiler/Transforms/FixGpuLaunch.h"

#include "Compiler/Transforms/LLVMGPU/LoopSplit.h"
#include "Compiler/Transforms/LLVMGPU/NovaScfLoopUnroll.h"
#include "Compiler/Transforms/LLVMGPU/NovaScfLoopVectorize.h"

using namespace mlir;

namespace mlir::nova
{

  /*
  --------------------------------------------------
  CORE LOGIC — addNovaGPUOptimizedPipeline

  Full Nova GPU compilation pipeline, mirroring IREE's
  addGPUTileAndFusePassPipeline (LLVMGPU/Passes.cpp).

  Pipeline order (step numbers match IREE reference):

    Step -1   : Fuse elementwise ops before tiling
                Chains like exp→log must become a single linalg.generic
                BEFORE the tiling pipeline stamps per-op configs. Without
                this, each op gets its own thread-mapped forall and
                FuseAndHoist may not converge.

    Step -0.5 : Fold unit-extent dims before tiling
                Softmax keepdims reductions produce rank-mismatched ops
                that block fusion.  Folding here collapses them.

    Step 0    : SelectLoweringStrategy
                Stamps #nova.lowering_config on every matmul/reduction op.

    Step 1    : TileAndDistribute → scf.forall {block} per workgroup
    Step 2    : PadOperands → pad A/B/C to static tile sizes
    Step 3    : PromoteMatmulOperands → global→shared copy + barrier [BEFORE K-TILE]
    Step 4    : ApplyTilingLevelReduction → K-dim → scf.for [AFTER PROMOTE]
    Step 5    : ApplyTilingLevelThread → per-thread M/N register tiles
    Step 6    : FuseAndHoistParallelLoops
    Step 7    : NormalizeLoopBounds
    Step 7.75 : Post-tiling Linalg cleanup (GeneralizeNamedOps, ElementwiseFusion)
    Step 8    : GPU-aware bufferization (tensor → memref)
    Step 8.5  : Normalize again — remove degenerate (1,1) foralls
    Step 9    : scf.forall → gpu.launch (dynamic block dims)
    Step 10   : linalg → scf loops
    Step 11   : Insert gpu.barrier at workgroup memory write→read transitions
    Step 12   : Outline gpu.launch bodies → gpu.module kernels
    Step 12.5 : Convert workgroup memref.alloc → memref.global inside gpu.module
    Step 12.75: Convert host-side cross-kernel allocs to gpu.alloc
    Step 13   : Full CUDA/NVVM LLVM lowering

  IMPORTANT: After each tiling step, ops are replaced. Plain canonicalize
  drops the `lowering_config` attribute. ConfigTrackingCanonicalize propagates
  it to the replacement ops so every subsequent tiling level can read it.
  --------------------------------------------------
  */

  // ---------------------------------------------------------------------------
  // Vectorization Pipeline Builders
  // ---------------------------------------------------------------------------

  /// Path A: CUDA Core (Generic Vectorization)
  void addNovaGPUVectorizationPasses(OpPassManager &pm) {
    pm.addNestedPass<func::FuncOp>(createLinalgGeneralizeNamedOpsPass());
    pm.addNestedPass<func::FuncOp>(createNovaGPUGenericVectorizationPass());
    pm.addNestedPass<func::FuncOp>(createNovaGPUSubsetHoistingPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
  }

  /// Path B: Tensor Core (MMA Vectorization)
  void addNovaGPUTensorCoreVectorizationPasses(OpPassManager &pm) {
    // DEBUG: dump IR before vectorization to diagnose any mismatches.
    struct PreVectDumpPass
        : public PassWrapper<PreVectDumpPass, OperationPass<mlir::ModuleOp>> {
      MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PreVectDumpPass)
      void runOnOperation() override {
        std::error_code ec;
        llvm::raw_fd_ostream dest("pre_vect_ir.mlir", ec,
                                  llvm::sys::fs::OpenFlags(0));
        if (!ec) { getOperation().print(dest); dest.flush(); }
      }
      StringRef getArgument() const override { return "nova-pre-vect-dump"; }
    };
    pm.addPass(std::make_unique<PreVectDumpPass>());

    // 1. Vectorize named contraction ops (linalg.matmul) directly to
    //    vector.contract via tryVectorizeAsContraction.  PackToIntrinsics is
    //    intentionally skipped: packing converts the rank-2 matmul to rank-6,
    //    which tryVectorizeAsContraction cannot handle (rank-2 guard), causing
    //    linalg::vectorize to emit arith.mulf + vector.multi_reduction instead
    //    of vector.contract.  Without vector.contract, PrepareVectorToGPU
    //    (post-outlining) cannot reach the TF32 WMMA path.  Skipping packing
    //    keeps the rank-2 named op alive so tryVectorizeAsContraction emits the
    //    correct vector.contract, which UnrollToIntrinsics then unrolls to the
    //    native MMA shape ({16,16,8} for WMMA_TF32_16x16x8).
    pm.addNestedPass<func::FuncOp>(createNovaGPUGenericVectorizationPass());

    // 3. Unroll vector.contract to the native MMA shape from lowering_config
    //    (e.g. {16,16,16} for WMMA_F32, {16,8,16} for MMA_SYNC_F16).
    //    Must run BEFORE VectorDistribute so each lane sees one MMA fragment.
    pm.addNestedPass<func::FuncOp>(createNovaGPUUnrollToIntrinsicsPass());

    // 4. Distribute warp-level vectors across threads (SIMD-to-SIMT).
    //    Lowers vector.contract → outer-product chains, then flattens to 1-D
    //    vectors suitable for thread-level LLVM/NVVM lowering.
    pm.addNestedPass<func::FuncOp>(createNovaGPUVectorDistributePass());

    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
  }

  // CORE LOGIC
  void addNovaGPUOptimizedPipeline(OpPassManager &pm,
                                   StringRef cudaArch)
  {
    // Default to sm_86 (RTX 3060 / Ampere) when no architecture is specified.
    StringRef arch = cudaArch.empty() ? "sm_86" : cudaArch;

    // ---- Nova dialect → Arith / Tosa / Linalg lowering ----
    // Strip #nova.device encoding from all tensor types before conversion.
    // The conversion passes (NovaToArith/Tosa/Linalg) use applyPartialConversion
    // with no TypeConverter, so they cannot materialize device-encoded types to
    // plain tensor types. RemDevAttrPass rewrites all result types in-place,
    // making every tensor<..., #nova.device<"N">> into a plain tensor<...>.
    pm.addNestedPass<mlir::func::FuncOp>(mlir::nova::createRemDevAttrPass());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::nova::createNovaToArithLoweringPass());
    pm.addPass(mlir::nova::createNovaToTosaLoweringPass());
    pm.addNestedPass<mlir::func::FuncOp>(mlir::nova::createNovaElementwiseToLinalgPass());
    pm.addNestedPass<mlir::func::FuncOp>(mlir::nova::createNovaToLinalgPass());

    pm.addNestedPass<mlir::func::FuncOp>(mlir::tosa::createTosaToLinalgNamed());
    pm.addNestedPass<mlir::func::FuncOp>(mlir::tosa::createTosaToLinalg());

    pm.addNestedPass<mlir::func::FuncOp>(mlir::createTosaToArithPass());
    pm.addNestedPass<mlir::func::FuncOp>(mlir::createTosaToTensorPass());
    pm.addNestedPass<mlir::func::FuncOp>(mlir::createTosaToSCFPass());
    pm.addPass(mlir::createCanonicalizerPass());

    // -------------------------------------------------------------------------
    // Step -1: Fuse elementwise ops before tiling
    //
    // Chains like exp→exp2→log→log2→log10 must become a single linalg.generic
    // BEFORE the tiling pipeline stamps per-op configs and creates per-op
    // scf.forall loops. Without this, each elementwise op gets its own
    // thread-mapped forall and the FuseAndHoist pass may not converge
    // (non-deterministic pattern ordering causes intermittent stalls).
    // IREE performs the same fusion before its tile-and-fuse pipeline.
    // -------------------------------------------------------------------------
    // pm.addPass(createLinalgElementwiseOpFusionPass());
    pm.addNestedPass<mlir::func::FuncOp>(createNovaFuseReductionIntoProducerPass());
    pm.addNestedPass<mlir::func::FuncOp>(createNovaElementwiseOpFusionPass());
    pm.addNestedPass<mlir::func::FuncOp>(createNovaCheckInsParallelFuse());
    pm.addNestedPass<mlir::func::FuncOp>(createNovaMultiConsumerFusion());
    pm.addNestedPass<mlir::func::FuncOp>(createNovaLinalgHorizontalFusionPass());
    // pm.addNestedPass<mlir::func::FuncOp>(createNovaLinalgVerticalFusionPass());

    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step -0.5: Fold unit-extent dims before tiling
    //
    // Softmax lowering produces keepdims reductions (e.g. 4x1x8 → 4x1) that
    // insert tensor.expand_shape between 2D elementwise and 3D reduction ops.
    // This rank mismatch prevents the tiling pass from fusing all ops into a
    // single GPU kernel. Folding unit dims here collapses the reductions to
    // 2D (matching the elementwise ops), enabling uniform tiling and fusion.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createLinalgFoldUnitExtentDimsPass());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 0: Select lowering strategy
    // Stamps #nova.lowering_config on each linalg contraction/reduction op.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(
        createNovaGPUSelectLoweringStrategyPass(arch));

    // pm.addNestedPass<func::FuncOp>(createNovaAccumulationFusionPass(arch));

    // -------------------------------------------------------------------------
    // Step 1: Tile and distribute to workgroups
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(
        createNovaTileAndDistributeToWorkgroupsPass());
    pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 2: Pad operands to static multiples of tile sizes
    //
    // Reads the "padding" list from each op's lowering_config (set by
    // SelectLoweringStrategy). Pads parallel dims to workgroup tile and
    // reduction dims to reduction tile. This prevents dynamic alloca in
    // GPU kernels and ensures correct K-dimension coverage.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaGPUPadOperandsPass());
    pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 3: Promote operands to shared memory   [BEFORE K-TILING]
    //
    // IREE order: Pad → Promote → Reduction tiling.
    // Promotion inserts alloc_tensor(workgroup) + copy + fusion_barrier on
    // the FULL workgroup slice. Then reduction tiling (Step 4) creates the
    // scf.for K-loop, which tiles the copies along K — each K-iteration
    // copies only [wgM × kStep] into shared memory. BufferLoopHoisting
    // (post-bufferize) then hoists the alloc out of the K-loop so it is
    // reused across iterations.
    //
    // If promotion were done AFTER K-tiling, the operand shapes would
    // already be K-sliced, making the shared memory allocation pattern
    // harder to set up correctly.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaGPUPromoteMatmulOperandsPass());
    pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 4: Tile reduction (K) dimension   [AFTER PROMOTION]
    //
    // After K-tiling, the matmul operates on [wgM × kStep] and [kStep × wgN]
    // slices. The promoted copies (from Step 3) are also tiled along K,
    // so each K-iteration loads only kStep-sized data into shared memory.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(
        createNovaGPUApplyTilingLevelReductionPass());
    pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 5: Tile thread-level M/N dimensions
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaGPUApplyTilingLevelThreadPass());
    pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
    pm.addPass(createCSEPass());

    // Step 6 (Subgroup tiling) is disabled — warp-level tiling is not yet
    // tuned for all shapes.  Re-enable when subgroup config is stable.
    //   pm.addNestedPass<func::FuncOp>(createNovaGPUApplyTilingLevelSubgroupPass());
    //   pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
    //   pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 6: Normalize forall loop bounds (lb=0, step=1)
    // Must run BEFORE FuseAndHoist — FuseForalls requires isNormalized()
    // (step==1) to compute flat trip counts for fusion matching.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaNormalizeLoopBoundsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 6.5: Fuse and hoist parallel loops
    // Now that foralls are normalized (lb=0, step=1), FuseForalls can compare
    // flat trip counts and merge copy foralls into matmul foralls.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(
        createNovaGPUFuseAndHoistParallelLoopsPass());

    // -------------------------------------------------------------------------
    // Step 6.6: Greedily distribute orphaned ops to threads
    // After FuseAndHoist, any parallel op NOT inside a thread-mapped forall
    // is distributed here as a fallback.  Without this, orphaned ops launch
    // kernels with threads(1,1,1).
    // Mirrors IREE's GPUGreedilyDistributeToThreads pass.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(
        createNovaGPUGreedilyDistributeToThreadsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 6.75: Lower barrier_region → two value_barrier ops
    // FuseAndHoist generates nova.barrier_region for dimension-mismatched
    // forall fusion. Lower these before bufferization.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(
        createNovaGPULowerBarrierRegionPass());

    // -------------------------------------------------------------------------
    // Step 7.75: Post-tiling elementwise fusion only (BEFORE vectorization).
    //
    // NOTE: GeneralizeNamedOps is intentionally NOT run here for sm_80+.
    // linalg::vectorize on linalg.generic (matmul body) creates vector.multi_reduction
    // instead of vector.contract. Only named contraction ops (linalg.matmul etc.)
    // vectorize to vector.contract, which is required for the TF32 MMA path
    // (PrepareVectorToGPU needs vector.contract to emit gpu.subgroup_mma_compute).
    // Generalization is done AFTER vectorization in the sm_80+ path.
    //
    // ElementwiseOpFusion: fuses any elementwise epilogue ops with the matmul
    // output before vectorization.
    //
    // IMPORTANT: A second FoldUnitExtentDims was here but was removed.
    // It breaks batch matmul (3D+) by folding unit dims inside scf.if
    // branches independently, creating type mismatches between the
    // static-padded and dynamic-sliced branches.  The pre-tiling
    // FoldUnitExtentDims (Step -0.5) handles the critical softmax case.
    // -------------------------------------------------------------------------
    if (arch.starts_with("sm_") && arch.substr(3).compare("80") >= 0) {
      // For MMA path: skip generalization so named ops vectorize to vector.contract.
      pm.addPass(createLinalgElementwiseOpFusionPass());
      pm.addPass(createCanonicalizerPass());
      pm.addPass(createCSEPass());
    } else {
      pm.addPass(createLinalgGeneralizeNamedOpsPass());
      pm.addPass(createLinalgElementwiseOpFusionPass());
      pm.addPass(createCanonicalizerPass());
      pm.addPass(createCSEPass());
    }

    // -------------------------------------------------------------------------
    // Step 7.8: Vectorization (Dual-Path)
    //
    // For matmuls on f16/i8, uses Tensor Core (MMA) path.
    // Otherwise falls back to Generic (CUDA Core) vectorization.
    // -------------------------------------------------------------------------
    if (arch.starts_with("sm_") && arch.substr(3).compare("80") >= 0) {
      addNovaGPUTensorCoreVectorizationPasses(pm);
      // Generalize named ops AFTER vectorization (named matmul already replaced by
      // vector ops; this cleans up any remaining named linalg ops for bufferization).
      pm.addPass(createLinalgGeneralizeNamedOpsPass());
      pm.addPass(createCanonicalizerPass());
      pm.addPass(createCSEPass());
    } else {
      addNovaGPUVectorizationPasses(pm);
    }

    // -------------------------------------------------------------------------
    // Step 7.9: Lower linalg.pack / linalg.unpack to bufferizable tensor ops.
    //
    // linalg.pack and linalg.unpack do NOT implement BufferizableOpInterface
    // in MLIR 21. NovaGPUPackToIntrinsicsPass (Step 1 of the MMA path) creates
    // linalg.pack ops on tensors; these survive the vectorization passes as
    // tensor-level ops. OneShotBufferize (Step 8) fails with "op was not
    // bufferized" when it encounters them.
    //
    // Fix: lower them here to standard tensor dialect ops
    // (tensor.pad, tensor.expand_shape, linalg.transpose, tensor.extract_slice)
    // that all implement BufferizableOpInterface.
    //
    // Must run AFTER all vectorization passes (so the packed linalg.generic
    // has already been converted to vector.contract) and BEFORE bufferization.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaGPULowerPackOpsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 8: GPU-aware bufferization (tensor → memref)
    //
    // Uses NovaGPUComprehensiveBufferizePass which has a GPU-aware copy
    // function (gpuCopyFn) that emits linalg.copy instead of memref.copy
    // inside scf.forall bodies. This is critical: memref.copy would later
    // become gpu.memcpy (via ConvertMemRefToGpu) which convert-gpu-to-nvvm
    // cannot lower when operands have strided layouts. linalg.copy is
    // expanded to scf.for + memref.load/store by createConvertLinalgToLoopsPass.
    // -------------------------------------------------------------------------
    addNovaGPUBufferizePasses(pm);
    pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertBufferizationToMemRefPass());

    // -------------------------------------------------------------------------
    // Step 8.1: Vectorize Memref Copies
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaGPUVectorizeMemrefCopyPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 8.5: Eliminate degenerate single-iteration foralls
    //
    // After bufferization, some scf.forall ops with bounds (1, 1) may remain
    // (e.g. from padding small tensors to tile size). These block-mapped
    // degenerate foralls inside thread-mapped contexts cause the transform
    // interpreter to fail. Re-running normalize-loop-bounds eliminates them.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaNormalizeLoopBoundsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());


    pm.addNestedPass<func::FuncOp>(createNovaGPUFillCopyForwardingPass());
    pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    pm.addNestedPass<func::FuncOp>(createNovaGPUCoalesceWorkgroupBuffersPass());
    pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
    pm.addPass(createCSEPass());
   
    pm.addNestedPass<func::FuncOp>(createNovaNormalizeLoopBoundsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 9: scf.forall → gpu.launch (C++ pass with dynamic block dims)
    //
    // Replaces the transform script (gpu_forall_to_launch.mlir) which
    // hardcoded block_dims = [32, 32, 1]. This pass computes block dims
    // from the actual thread-mapped forall iteration bounds.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaGPUMapForallToGPUPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());


    // -------------------------------------------------------------------------
    // Step 10: Lower remaining linalg → scf loops
    // -------------------------------------------------------------------------
    pm.addPass(createConvertLinalgToLoopsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    pm.addNestedPass<mlir::func::FuncOp>(createNovaRepositionStorePass());
    
    // start of my Pass
    

    pm.addNestedPass<func::FuncOp>(
        mlir::nova::createSCFScalarizeAccumulatorPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // Warp butterfly shuffle: replace double-atomic reduction patterns
    // (which over-count by N×) with register-based shuffle + thread-0 write.
    pm.addNestedPass<func::FuncOp>(
        mlir::nova::createNovaWarpShuffleReductionPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    pm.addNestedPass<func::FuncOp>(mlir::nova::createNovaScfLoopSplitPass());
    pm.addPass(createCanonicalizerPass());

    pm.addNestedPass<func::FuncOp>(
        mlir::nova::createNovaScfLoopVectorizePass(16));
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // pm.addNestedPass<func::FuncOp>(mlir::nova::createNovaScfLoopUnrollPass(4));
    // pm.addPass(createCanonicalizerPass());
    // pm.addPass(createCSEPass());


    // // end of my pass







   

    // -------------------------------------------------------------------------
    // Step 11: Insert gpu.barrier at workgroup memory write→read transitions
    //
    // Must run AFTER linalg-to-loops (so scalar store/load ops are visible)
    // and AFTER forall→gpu.launch and bufferization.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaGPUInsertWorkgroupBarriersPass());

    // -------------------------------------------------------------------------
    // Step 12: Host-side vector / memref cleanup before kernel outlining.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(mlir::vector::createLowerVectorMultiReductionPass());
    
    pm.addPass(nova::createConvertMemRefToGpuPass());
    pm.addPass(createCanonicalizerPass());

    // -------------------------------------------------------------------------
    // Step 12.4: Sink wide-vector constants into gpu.launch bodies
    //
    // MMA accumulator vectorization produces ub.poison : vector<64xf32> at
    // function scope. GpuKernelOutliningPass would outline this as a kernel
    // parameter — NVPTX cannot lower vectors > 128 bits as parameters,
    // generating llvm.mlir.poison, demoting all __shared__ memory, hanging.
    // Must run IMMEDIATELY before outlining, after all other transforms.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaGPUSinkVectorConstantsPass());
    // NOTE: No canonicalizer here — it might re-hoist ub.poison back to
    // function scope, undoing the sink. Keep sink output as-is for outlining.

    // DEBUG: dump IR after sink pass, immediately before kernel outlining.
    struct PreOutlineDumpPass : public PassWrapper<PreOutlineDumpPass, OperationPass<mlir::ModuleOp>> {
      MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PreOutlineDumpPass)
      void runOnOperation() override {
        std::error_code ec;
        llvm::raw_fd_ostream dest("pre_outline_ir.mlir", ec, llvm::sys::fs::OpenFlags(0));
        if (!ec) { getOperation().print(dest); dest.flush(); }
      }
    };
    pm.addPass(std::make_unique<PreOutlineDumpPass>());

    // -------------------------------------------------------------------------
    // Step 12.5: Outline gpu.launch bodies into gpu.module kernels
    // -------------------------------------------------------------------------
    pm.addPass(createGpuKernelOutliningPass());
    pm.addPass(mlir::nova::createRenameGpuKernelsPass());
    pm.addPass(createCanonicalizerPass());

    // -------------------------------------------------------------------------
    // Step 12.75: Convert workgroup memref.alloc → memref.global
    // -------------------------------------------------------------------------
    {
      auto &gpuPm = pm.nest<gpu::GPUModuleOp>();
      gpuPm.addPass(createNovaConvertSharedMemAllocsPass());
      gpuPm.addPass(createCanonicalizerPass());
    }

    // -------------------------------------------------------------------------
    // Step 12.8: Aggressive Host-side lowering BEFORE GpuAsyncRegionPass
    //
    // We MUST lower all scf, arith, and index operations on the host that
    // might be using gpu.alloc results. GpuAsyncRegionPass will crash if
    // it encounters unrecognized ops using gpu pointers.
    // -------------------------------------------------------------------------
    {
      auto &funcPm = pm.nest<func::FuncOp>();
      funcPm.addPass(mlir::vector::createLowerVectorMultiReductionPass());
      VectorTransferToSCFOptions opts;
      opts.setTargetRank(0); // scalarize all host transfers
      funcPm.addPass(mlir::createConvertVectorToSCFPass(opts));
      
      // Expand complex memref metadata (e.g. reshape) into basic pointers/strides
      funcPm.addPass(memref::createExpandStridedMetadataPass());
      
      funcPm.addPass(createSCFToControlFlowPass());
      funcPm.addPass(createCanonicalizerPass());
      funcPm.addPass(createCSEPass());
    }

    // -------------------------------------------------------------------------
    // Step 12.9: Convert GPU regions to async
    //
    // [STABILITY FIX] Temporarily disabled because it's unstable with
    // aggressive host-side vectorization and causes gpu.alloc use-after-destruction.
    // -------------------------------------------------------------------------
    // pm.addNestedPass<func::FuncOp>(createGpuAsyncRegionPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Step 13: Full CUDA/NVVM LLVM lowering for kernels
    // -------------------------------------------------------------------------
    GpuNVVMAttachTargetOptions nvvmTargetOptions;
    nvvmTargetOptions.triple = "nvptx64-nvidia-cuda";
    nvvmTargetOptions.chip = arch.str();
    nvvmTargetOptions.features = "+ptx76";
    nvvmTargetOptions.optLevel = 3;
    nvvmTargetOptions.fastFlag = true;
    nvvmTargetOptions.ftzFlag = true;
    pm.addPass(createGpuNVVMAttachTarget(nvvmTargetOptions));

    {
      auto &gpuPm = pm.nest<gpu::GPUModuleOp>();
      gpuPm.addPass(memref::createExpandStridedMetadataPass());
      gpuPm.addPass(createNovaGPULowerMemorySpacePass());

      // -----------------------------------------------------------------------
      // Kernel vector lowering order (GPU dialect path — avoids VectorToSCF
      // loop explosion):
      //
      //  *** WHY NOT VectorToSCF inside gpu.module ***
      //  The old path used createConvertVectorToSCFPass() here, which converted
      //  every vector.transfer_read/write into an scf.for loop over the vector
      //  width. For VF=16 this means 16-iteration loops per access, which the
      //  NovaScfLoopVectorize re-vectorized from — creating a circular and
      //  massively redundant loop nesting.  The result was 37k+ line IR and
      //  compile times >> 30s per kernel.
      //
      //  *** NEW PATH ***
      //  Step 1a. PrepareVectorToMMA patterns (Tensor Core path only):
      //           Canonicalize vector.contract/transfer into a form compatible
      //           with nvvm.mma.sync so Step 1b fires on as many ops as possible.
      //  Step 1b. convertVectorToNVVMCompatibleMMASync (Tensor Core path) OR
      //           createConvertVectorToGPUPass (CUDA core path):
      //           Converts vector.transfer ops directly to gpu.load/gpu.store
      //           with thread-id-indexed accesses. No loops are created.
      //           Residual 1-D vectors (from NovaScfLoopVectorize) are lowered
      //           straight to VectorToLLVM in step 7.
      //  Step 2.  LowerAffine: lowers affine.apply remnants from expand-strided.
      //  Step 3.  SCF → CF   : scf.if/for from predication → cf.br.
      //  Step 4.  Index → LLVM.
      //  Step 5.  Arith → LLVM.
      //  Step 6.  ExpandStridedMetadata (2nd pass) + LowerAffine + Index→LLVM.
      //  Step 7.  Vector → LLVM: handles any surviving 1-D vector ops
      //           (e.g. vector.load/vector.store from NovaScfLoopVectorize).
      //  Step 8.  ReconcileUnrealizedCasts.
      //  Step 9.  GpuOps → NVVM.
      //  Step 10. Math / UB → LLVM.
      //  Step 11. ReconcileUnrealizedCasts (second sweep: from NVVM lowering).
      // -----------------------------------------------------------------------

      // Step 1a: Prepare vector ops for GPU/MMA lowering.
      // For both paths: canonicalize transfer ops so VectorToGPU can match them.
      gpuPm.addNestedPass<gpu::GPUFuncOp>([&]() -> std::unique_ptr<Pass> {
        struct PrepareVectorToGPUPass
            : public PassWrapper<PrepareVectorToGPUPass,
                                 OperationPass<gpu::GPUFuncOp>> {
          MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepareVectorToGPUPass)
          void runOnOperation() override {
            auto funcOp = getOperation();
            MLIRContext *ctx = &getContext();
            RewritePatternSet patterns(ctx);

            // populatePrepareVectorToMMAPatterns converts ALL 2-D
            // vector.transfer_read/write to gpu.subgroup_mma_* ops, even for
            // non-matmul kernels with small tiles like vector<1x2xf32>.  Those
            // non-standard shapes are not valid WMMA fragments, so
            // ConvertGpuOpsToNVVM can't lower them and errors with
            // "explicitly marked illegal".  Only apply the MMA-preparation
            // patterns when the function actually contains a vector.contract
            // (which only matmul-style kernels have).
            bool hasContract = false;
            funcOp.walk([&](vector::ContractionOp) {
              hasContract = true;
              return WalkResult::interrupt();
            });
            if (hasContract)
              populatePrepareVectorToMMAPatterns(patterns, /*useNvGpu=*/false);

            // Always lower high-rank transfers to rank-1 so VectorToSCF /
            // VectorToLLVM can handle them in later steps.
            vector::populateVectorTransferLoweringPatterns(patterns,
                                                          /*maxTransferRank=*/1);
            if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns))))
              signalPassFailure();
          }
          StringRef getArgument() const override {
            return "nova-prepare-vector-to-mma";
          }
        };
        return std::make_unique<PrepareVectorToGPUPass>();
      }());

      // Step 1a.5: Inline constant-valued kernel arguments.
      //
      // GpuKernelOutliningPass passes every value used inside gpu.launch as a
      // kernel argument — including arith.constant ops (e.g. tile-size index
      // constants like 4, 8, 16).  ConvertVectorToGPU pattern-matches the
      // chain  gpu.thread_id → arith.divui/remui → vector access  to compute
      // thread layouts. When the divisor is a function argument (not a
      // compile-time constant), the pattern cannot compute the layout and
      // reports "unhandled vector to mma type: arith.divui".
      //
      // This pass walks every gpu.func kernel in the gpu.module, finds all
      // gpu.launch_func callers in the parent module, and for each kernel arg
      // that is ALWAYS passed the same arith.constant value at every call site,
      // replaces the arg with an inline arith.constant inside the kernel body
      // and removes it from the function signature and all call sites.
      gpuPm.addNestedPass<gpu::GPUFuncOp>([&]() -> std::unique_ptr<Pass> {
        struct InlineConstantKernelArgsPass
            : public PassWrapper<InlineConstantKernelArgsPass,
                                 OperationPass<gpu::GPUFuncOp>> {
          MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
              InlineConstantKernelArgsPass)

          void runOnOperation() override {
            gpu::GPUFuncOp funcOp = getOperation();
            if (!funcOp.isKernel())
              return;

            // The parent chain is: gpu.func → gpu.module → parent module.
            auto gpuMod = dyn_cast<gpu::GPUModuleOp>(funcOp->getParentOp());
            if (!gpuMod)
              return;
            auto parentMod = dyn_cast<ModuleOp>(gpuMod->getParentOp());
            if (!parentMod)
              return;

            // Collect all gpu.launch_func callers targeting this kernel.
            SmallVector<gpu::LaunchFuncOp> callers;
            parentMod.walk([&](gpu::LaunchFuncOp launch) {
              // The kernel symbol is module::func.
              if (launch.getKernelModuleName().getValue() == gpuMod.getName() &&
                  launch.getKernelName().getValue() == funcOp.getName())
                callers.push_back(launch);
            });
            if (callers.empty())
              return;

            unsigned numArgs = funcOp.getNumArguments();
            OpBuilder builder(&getContext());
            Block &entry = funcOp.getBody().front();

            // Collect which args to inline: those where all callers pass the
            // same integer constant.
            SmallVector<std::pair<unsigned, int64_t>> toInline;
            for (unsigned i = 0; i < numArgs; ++i) {
              BlockArgument arg = funcOp.getArgument(i);
              if (!arg.getType().isIndex() &&
                  !arg.getType().isSignlessInteger(64) &&
                  !arg.getType().isSignlessInteger(32))
                continue;

              int64_t cv = std::numeric_limits<int64_t>::min();
              bool ok = true;
              for (gpu::LaunchFuncOp caller : callers) {
                Value karg = caller.getKernelOperands()[i];
                IntegerAttr attr;
                if (!matchPattern(karg, m_Constant(&attr))) {
                  ok = false;
                  break;
                }
                int64_t v = attr.getInt();
                if (cv == std::numeric_limits<int64_t>::min())
                  cv = v;
                else if (cv != v) {
                  ok = false;
                  break;
                }
              }
              if (ok && cv != std::numeric_limits<int64_t>::min())
                toInline.emplace_back(i, cv);
            }

            if (toInline.empty())
              return;

            // Replace arg uses with inline constants.
            builder.setInsertionPointToStart(&entry);
            for (auto [idx, cv] : toInline) {
              BlockArgument arg = funcOp.getArgument(idx);
              Value inlined;
              if (arg.getType().isIndex())
                inlined = builder.create<arith::ConstantIndexOp>(
                    funcOp.getLoc(), cv);
              else
                inlined = builder.create<arith::ConstantIntOp>(
                    funcOp.getLoc(), arg.getType(), cv);
              arg.replaceAllUsesWith(inlined);
            }

            // Erase the args from the signature and all call sites.
            // Process in reverse order to preserve index validity.
            BitVector toErase(numArgs, false);
            for (auto [idx, cv] : toInline)
              toErase.set(idx);

            funcOp.eraseArguments(toErase);
            for (gpu::LaunchFuncOp caller : callers) {
              SmallVector<Value> newKernelOps;
              auto kernelOps = caller.getKernelOperands();
              for (unsigned i = 0; i < numArgs; ++i)
                if (!toErase.test(i))
                  newKernelOps.push_back(kernelOps[i]);
              // MutableOperandRange::assign replaces the kernel operands and
              // updates the operand_segment_sizes attribute automatically.
              caller.getKernelOperandsMutable().assign(newKernelOps);
            }
          }

          StringRef getArgument() const override {
            return "nova-inline-constant-kernel-args";
          }
        };
        return std::make_unique<InlineConstantKernelArgsPass>();
      }());

      // Step 1b: Convert vector transfers to GPU dialect ops (gpu.load/store)
      // instead of scf.for loops. This is the key change that eliminates the
      // compile-time explosion.
      //
      // createConvertVectorToGPUPass(useNvGpu=true) attempts to lower
      // vector.contract to nvvm.mma.sync for Tensor Core operations on sm_80+.
      // Ops that cannot be matched (e.g. elementwise) are left as-is and
      // handled by VectorToLLVM in step 7.
      gpuPm.addPass(createConvertVectorToGPUPass(/*useNvGpu=*/false));
      gpuPm.addPass(createCanonicalizerPass());
      gpuPm.addPass(createCSEPass());

      // Step 1c: Fallback for gpu.subgroup_mma_* ops that ConvertVectorToGPU
      // could not lower (non-WMMA shapes, elementwise-only chains with no
      // gpu.subgroup_mma_compute).  PrepareVectorToMMAPatterns converts ALL 2-D
      // vector.transfer_read/write to MMA ops, including small tiles like
      // vector<1x2xf32> from SCE normalization.  ConvertVectorToGPU only matches
      // the load→compute→store chain; orphaned elementwise patterns remain.
      // This pass converts them back to plain vector/arith ops so the rest of
      // the pipeline can lower them normally.
      gpuPm.addNestedPass<gpu::GPUFuncOp>([&]() -> std::unique_ptr<Pass> {
        struct FallbackMmaToVectorPass
            : public PassWrapper<FallbackMmaToVectorPass,
                                 OperationPass<gpu::GPUFuncOp>> {
          MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FallbackMmaToVectorPass)

          // Returns the vector type corresponding to an MMA matrix type.
          static VectorType toVecType(gpu::MMAMatrixType mmaT) {
            return VectorType::get(mmaT.getShape(), mmaT.getElementType());
          }

          void runOnOperation() override {
            gpu::GPUFuncOp funcOp = getOperation();
            MLIRContext *ctx = &getContext();
            IRRewriter rewriter(ctx);

            // Pass 1: Convert all remaining mma_load → vector.transfer_read.
            //
            // After ConvertVectorToGPUPass:
            //   - Standard WMMA shapes (e.g. K=16,8): the ENTIRE chain
            //     (load+compute+store) is replaced by NVVM intrinsics — no
            //     SubgroupMma* ops remain for those paths.
            //   - Non-WMMA shapes (e.g. K=7): ConvertVectorToGPU cannot
            //     match the chain → ALL three ops (load, compute, store)
            //     survive and need fallback conversion here.
            //
            // Therefore any remaining SubgroupMmaLoadMatrixOp belongs to an
            // un-lowered chain and must be converted — there is nothing to
            // "protect".
            DenseMap<Value, Value> mmaToVec;
            SmallVector<gpu::SubgroupMmaLoadMatrixOp> loads;
            funcOp.walk([&](gpu::SubgroupMmaLoadMatrixOp op) {
              loads.push_back(op);
            });
            for (auto load : loads) {
              rewriter.setInsertionPoint(load);
              auto mmaT = cast<gpu::MMAMatrixType>(load.getType());
              auto vecTy = toVecType(mmaT);
              auto srcMemref = load.getSrcMemref();
              auto srcMemrefTy = cast<MemRefType>(srcMemref.getType());
              SmallVector<Value> indices(load.getIndices());
              Location loc = load.getLoc();
              Value vec;

              if (srcMemrefTy.getRank() < (int64_t)vecTy.getRank()) {
                // Rank-deficient load (broadcast): load scalar → splat.
                // The source memref has fewer dimensions than the MMA matrix —
                // the extra dimensions are broadcast. Use a scalar load + splat.
                if (srcMemrefTy.getRank() == 0) {
                  Value scalar = rewriter.create<memref::LoadOp>(loc, srcMemref, ValueRange{});
                  vec = rewriter.create<vector::SplatOp>(loc, vecTy, scalar);
                } else {
                  // Load into a flat scalar by narrowing to the first element.
                  Value scalar = rewriter.create<memref::LoadOp>(loc, srcMemref, indices);
                  vec = rewriter.create<vector::SplatOp>(loc, vecTy, scalar);
                }
              } else {
                // Same-rank load: use vector.transfer_read with identity map.
                int rank = vecTy.getRank();
                auto identMap = AffineMap::getMinorIdentityMap(rank, rank, ctx);
                Value pad = rewriter.create<arith::ConstantOp>(
                    loc, rewriter.getZeroAttr(vecTy.getElementType()));
                SmallVector<bool> inBoundsVec(rank, true);
                vec = vector::TransferReadOp::create(
                    rewriter, loc, vecTy, srcMemref, ValueRange(indices),
                    std::optional<Value>{pad}, identMap,
                    ArrayRef<bool>(inBoundsVec));
              }
              mmaToVec[load.getResult()] = vec;
            }

            // Pass 2: Replace elementwise ops using the mmaToVec mapping.
            SmallVector<gpu::SubgroupMmaElementwiseOp> elems;
            funcOp.walk([&](gpu::SubgroupMmaElementwiseOp op) {
              elems.push_back(op);
            });
            for (auto elem : elems) {
              // All args must already be in the mapping (from prior loads/elems).
              SmallVector<Value> vecArgs;
              bool allMapped = true;
              for (Value arg : elem.getArgs()) {
                auto it = mmaToVec.find(arg);
                if (it == mmaToVec.end()) { allMapped = false; break; }
                vecArgs.push_back(it->second);
              }
              if (!allMapped) continue;

              rewriter.setInsertionPoint(elem);
              auto mmaT = cast<gpu::MMAMatrixType>(elem.getType());
              auto vecTy = toVecType(mmaT);
              Location loc = elem.getLoc();
              Value result;
              using Op = gpu::MMAElementwiseOp;
              switch (elem.getOpType()) {
                case Op::ADDF: result = rewriter.create<arith::AddFOp>(loc, vecTy, vecArgs); break;
                case Op::SUBF: result = rewriter.create<arith::SubFOp>(loc, vecTy, vecArgs); break;
                case Op::MULF: result = rewriter.create<arith::MulFOp>(loc, vecTy, vecArgs); break;
                case Op::DIVF: result = rewriter.create<arith::DivFOp>(loc, vecTy, vecArgs); break;
                case Op::MAXF: result = rewriter.create<arith::MaximumFOp>(loc, vecTy, vecArgs); break;
                case Op::MINF: result = rewriter.create<arith::MinimumFOp>(loc, vecTy, vecArgs); break;
                default:
                  // Unknown elementwise — leave in place.
                  continue;
              }
              mmaToVec[elem.getResult()] = result;
            }

            // Pass 2b: Convert remaining SubgroupMmaComputeOp → vector.contract.
            // These are un-lowered matmul ops from non-WMMA shapes (e.g. K=7).
            // Build a standard 2-D matmul vector.contract: C[i,j]+=A[i,k]*B[k,j].
            SmallVector<gpu::SubgroupMmaComputeOp> computes;
            funcOp.walk([&](gpu::SubgroupMmaComputeOp op) {
              computes.push_back(op);
            });
            for (auto compute : computes) {
              auto operands = compute->getOperands();
              if (operands.size() < 3) continue;
              auto itA = mmaToVec.find(operands[0]);
              auto itB = mmaToVec.find(operands[1]);
              auto itC = mmaToVec.find(operands[2]);
              if (itA == mmaToVec.end() || itB == mmaToVec.end() ||
                  itC == mmaToVec.end())
                continue;
              Value vecA = itA->second; // vector<MxK>
              Value vecB = itB->second; // vector<KxN>
              Value vecC = itC->second; // vector<MxN>
              // Matmul affine maps: (d0,d1,d2)->(d0,d2), (d2,d1), (d0,d1)
              SmallVector<AffineMap> maps = {
                AffineMap::get(3,0,{getAffineDimExpr(0,ctx),getAffineDimExpr(2,ctx)},ctx),
                AffineMap::get(3,0,{getAffineDimExpr(2,ctx),getAffineDimExpr(1,ctx)},ctx),
                AffineMap::get(3,0,{getAffineDimExpr(0,ctx),getAffineDimExpr(1,ctx)},ctx)
              };
              SmallVector<Attribute> iterAttrs = {
                vector::IteratorTypeAttr::get(ctx, vector::IteratorType::parallel),
                vector::IteratorTypeAttr::get(ctx, vector::IteratorType::parallel),
                vector::IteratorTypeAttr::get(ctx, vector::IteratorType::reduction)
              };
              rewriter.setInsertionPoint(compute);
              auto contract = rewriter.create<vector::ContractionOp>(
                  compute.getLoc(), vecA, vecB, vecC,
                  rewriter.getAffineMapArrayAttr(maps),
                  rewriter.getArrayAttr(iterAttrs));
              mmaToVec[compute.getResult()] = contract.getResult();
              // Do NOT erase here — the store op still uses compute.getResult().
              // Pass 3 will erase the store, making compute use-empty for Pass 4.
            }

            // Pass 3: Replace stores → vector.transfer_write.
            SmallVector<gpu::SubgroupMmaStoreMatrixOp> stores;
            funcOp.walk([&](gpu::SubgroupMmaStoreMatrixOp op) {
              stores.push_back(op);
            });
            for (auto store : stores) {
              auto it = mmaToVec.find(store.getSrc());
              if (it == mmaToVec.end()) continue;
              Value vec = it->second;
              auto vecTy = cast<VectorType>(vec.getType());
              int rank = vecTy.getRank();
              auto identMap = AffineMap::getMinorIdentityMap(rank, rank, ctx);
              SmallVector<bool> inBoundsVec(rank, true);
              SmallVector<Value> indices(store.getIndices());
              rewriter.setInsertionPoint(store);
              vector::TransferWriteOp::create(
                  rewriter, store.getLoc(), vec, store.getDstMemref(),
                  ValueRange(indices), identMap,
                  ArrayRef<bool>(inBoundsVec));
              rewriter.eraseOp(store);
            }

            // Pass 4: Erase remaining loads, elementwise, and compute ops (now dead).
            for (auto &op : llvm::reverse(computes))
              if (op->use_empty()) rewriter.eraseOp(op);
            for (auto &op : llvm::reverse(elems))
              if (op->use_empty()) rewriter.eraseOp(op);
            for (auto &op : llvm::reverse(loads))
              if (op->use_empty()) rewriter.eraseOp(op);
          }

          StringRef getArgument() const override {
            return "nova-fallback-mma-to-vector";
          }
        };
        return std::make_unique<FallbackMmaToVectorPass>();
      }());

      // Step 2: Lower affine.apply (from expand-strided-metadata).
      gpuPm.addNestedPass<gpu::GPUFuncOp>(createLowerAffinePass());

      // Step 3: SCF → CF (predication scf.if from MapForallToGPU + any
      // residual scf.for from non-matched vector ops).
      gpuPm.addPass(createSCFToControlFlowPass());

      // Step 4: Index → LLVM.
      gpuPm.addPass(createConvertIndexToLLVMPass());

      // Step 5: Arith → LLVM.
      gpuPm.addPass(createArithToLLVMConversionPass());

      // Step 6: Second expand-strided + affine + index sweep.
      gpuPm.addPass(memref::createExpandStridedMetadataPass());
      gpuPm.addNestedPass<gpu::GPUFuncOp>(createLowerAffinePass());
      gpuPm.addPass(createConvertIndexToLLVMPass());

      // Step 7a: Lower any remaining rank>1 vector transfers (e.g. MMA output
      // stores: vector<8x8xf32> → memref after ConvertVectorToGPU emits an
      // unrealized_cast from !llvm.array<8xvector<8xf32>>).  Target rank=1
      // collapses the 2-D write to a scf.for of 1-D writes without the full
      // unroll that causes compile-time explosion.
      {
        VectorTransferToSCFOptions scfOpts;
        scfOpts.setTargetRank(1);
        gpuPm.addNestedPass<gpu::GPUFuncOp>(
            mlir::createConvertVectorToSCFPass(scfOpts));
        gpuPm.addNestedPass<gpu::GPUFuncOp>(createLowerAffinePass());
        gpuPm.addPass(createSCFToControlFlowPass());
      }

      // Step 7b: Remaining 1-D vector ops (from NovaScfLoopVectorize's
      // vector.load/vector.store and any unmatched transfers) → LLVM.
      // These are simple 1-D aligned loads/stores that LLVM/PTX can directly
      // express as ld.global.v4.f32 / st.global.v4.f32 instructions.
      gpuPm.addPass(mlir::createConvertVectorToLLVMPass());

      // Step 8: Reconcile after type conversions.
      gpuPm.addPass(createReconcileUnrealizedCastsPass());

      // Step 9: gpu.* → NVVM intrinsics.
      ConvertGpuOpsToNVVMOpsOptions nvvmOpts;
      gpuPm.addPass(createConvertGpuOpsToNVVMOps(nvvmOpts));

      // Step 10: Math / UB → LLVM.
      gpuPm.addPass(createConvertMathToLLVMPass());
      gpuPm.addPass(createUBToLLVMConversionPass());

      // Step 11: Final reconcile (from NVVM lowering introducing new casts).
      gpuPm.addPass(createReconcileUnrealizedCastsPass());

      // Safety net: any surviving vector ops after NVVM lowering.
      gpuPm.addPass(createConvertVectorToLLVMPass());
    }
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // 13.3 — Compile the gpu.module blobs to a PTX ISA binary embedded in IR.
    GpuModuleToBinaryPassOptions binaryOptions;
    binaryOptions.toolkitPath = "/usr/local/cuda-13.0";
    binaryOptions.compilationTarget = "isa";
    pm.addPass(createGpuModuleToBinaryPass(binaryOptions));

    // 13.4 — Convert any remaining #gpu.address_space<private> on host-side
    //         memrefs to generic address space 0 BEFORE gpu-to-llvm, so that
    //         gpu.launch_func args don't carry symbolic address spaces that
    //         the LLVM lowering cannot convert.
    pm.addPass(createNovaGPULowerMemorySpacePass());


    // 13.4b — Lower gpu.* host ops (gpu.alloc, gpu.launch_func, gpu.dealloc,
    //          gpu.memcpy) to LLVM runtime calls.
    //
    // Two-pass strategy (mirrors Gpupipeline.cpp):
    //   1. createGpuRuntimeLoweringPass() — Nova-custom pass that converts
    //      gpu.alloc → cudaMallocAsync, gpu.dealloc → cudaFreeAsync,
    //      gpu.memcpy → cudaMemcpyAsync, etc.  Works directly on memref types
    //      so it MUST run before any LLVM type conversion.
    //   2. createGpuToLLVMConversionPass() — MLIR standard pass that converts
    //      gpu.launch_func → mgpuLaunchKernel runtime calls.  Also runs before
    //      full LLVM type conversion for the same reason.
    pm.addPass(mlir::nova::createGpuRuntimeLoweringPass());
    GpuToLLVMConversionPassOptions hostOpts;
    pm.addPass(createGpuToLLVMConversionPass(hostOpts));
    pm.addPass(createReconcileUnrealizedCastsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // 13.5 — Lower remaining host dialects to LLVM.
    //
    // LowerAffine + SCFToControlFlow must precede ArithToLLVM because
    // createConvertVectorToSCFPass (Step 12.8) introduces affine.apply and
    // scf.for loops on the host side for vector transfer-to-loop lowering.
    {
      auto &funcPm = pm.nest<func::FuncOp>();
      funcPm.addPass(createLowerAffinePass());
      funcPm.addPass(createSCFToControlFlowPass());
      funcPm.addPass(createArithToLLVMConversionPass());
      funcPm.addPass(memref::createExpandStridedMetadataPass());
    }
    pm.addPass(createConvertControlFlowToLLVMPass());

    // DEBUG: dump IR just before FinalizeMemRefToLLVM to find surviving workgroup memrefs
    struct PreFinalizeDumpPass : public PassWrapper<PreFinalizeDumpPass, OperationPass<mlir::ModuleOp>> {
      MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PreFinalizeDumpPass)
      void runOnOperation() override {
        std::error_code ec;
        llvm::raw_fd_ostream dest("pre_finalize_ir.mlir", ec, llvm::sys::fs::OpenFlags(0));
        if (!ec) { getOperation().print(dest); dest.flush(); }
      }
    };
    pm.addPass(std::make_unique<PreFinalizeDumpPass>());

    pm.addPass(createFinalizeMemRefToLLVMConversionPass());
    pm.addPass(createConvertFuncToLLVMPass());

    // Dynamic ABI wrapper generation for JIT.
    // Must run AFTER ConvertFuncToLLVM so it can find and wrap the entry point.
    pm.addPass(mlir::nova::createGenerateDynamicWrapperPass());
    pm.addPass(createReconcileUnrealizedCastsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
  }

  // ---------------------------------------------------------------------------
  // Pass Registration
  // ---------------------------------------------------------------------------

  void registerNovaLLVMGPUPasses()
  {
    registerNovaConfigTrackingCanonicalizerPass();
    registerNovaGPUSelectLoweringStrategyPass();
    registerNovaTileAndDistributePass();
    registerNovaGPUPadOperandsPass();
    registerNovaGPUPromoteMatmulOperandsPass();
    registerNovaGPUApplyTilingLevelReductionPass();
    registerNovaGPUApplyTilingLevelThreadPass();
    registerNovaGPUApplyTilingLevelSubgroupPass();
    registerNovaGPUFuseAndHoistParallelLoopsPass();
    registerNovaGPUGreedilyDistributeToThreadsPass();
    registerNovaGPULowerBarrierRegionPass();
    registerNovaGPUEraseFusionBarriersPass();
    registerNovaGPUInferMemorySpacePass();
    registerNovaGPUComprehensiveBufferizePass();
    registerNovaGPUInsertWorkgroupBarriersPass();
    registerNovaNormalizeLoopBoundsPass();
    registerNovaEliminateEmptyTensorsPass();
    registerNovaConvertSharedMemAllocsPass();
    registerNovaGPUMapForallToGPUPass();
    registerNovaGPUSinkVectorConstantsPass();
    registerNovaGPULowerMemorySpacePass();
    registerNovaWarpShuffleReductionPass();
    registerNovaGPUFillCopyForwardingPass();
    registerNovaGPUCoalesceWorkgroupBuffersPass();

    // Vectorization
    registerNovaGPUPackToIntrinsicsPass();
    registerNovaGPUGenericVectorizationPass();
    registerNovaGPUSubsetHoistingPass();
    registerNovaGPUVectorizeMemrefCopyPass();
    registerNovaGPUVectorDistributePass();
    registerNovaGPUUnrollToIntrinsicsPass();
    registerNovaGPULowerPackOpsPass();

    // Register the full optimized pipeline as a named pipeline so it can be
    // invoked from mlir-opt with --nova-gpu-optimized-pipeline.


    // nova-scf-loop-unroll: wraps mlir::scf::loopUnrollByFactor.
    // Usage from nova-opt: --nova-scf-loop-unroll
    mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
        return mlir::nova::createNovaScfLoopUnrollPass();
    });

    // scf-for-loop-specialization: already registered by registerAllPasses()
    // in nova-opt.cpp, but registered here explicitly so it appears in the
    // Nova pass list when --help is run against the pipeline.
    mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
        return mlir::createForLoopSpecializationPass();
    });

    // scf-for-loop-peeling: peels the last partial iteration off each scf.for.
    // Usage from nova-opt: --scf-for-loop-peeling
    mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
        return mlir::createForLoopPeelingPass();
    });


    PassPipelineRegistration<>(
        "nova-gpu-optimized-pipeline",
        "Nova GPU Optimized Pipeline (tile+fuse → normalize → bufferize → "
        "gpu.launch → linalg-to-loops)",
        [](OpPassManager &pm)
        { addNovaGPUOptimizedPipeline(pm, ""); });
  }

  /*
  --------------------------------------------------
  CORE LOGIC — addNovaGPUBufferizePasses

  GPU-aware bufferization helper, mirroring IREE's addGPUBufferizePasses().

  Three ordered steps:
    1. NovaEliminateEmptyTensorsPass    — eliminate tensor.empty ops by
       finding existing destination tensors (reduces allocations).
    2. createEmptyTensorToAllocTensorPass — convert remaining tensor.empty
       → bufferization.alloc_tensor for OneShotBufferize.
    3. NovaGPUInferMemorySpacePass      — tag each alloc_tensor as
       workgroup (shared SRAM) or private (register/stack) based on
       usage pattern. Must run before bufferization so the allocation
       function receives the correct MemRefType.
    4. NovaGPUComprehensiveBufferizePass — erase nova.fusion_barrier ops
       then run OneShotBufferize with GPU-aware alloc/copy functions.
    5. Post-bufferization cleanup: resolve shaped-type result dims, then
       canonicalize + CSE.
    6. BufferLoopHoistingPass — hoist memref.alloc out of loops where
       possible (moves shared memory allocations out of the K-reduction
       loop so they are reused across iterations).
    7. BufferDeallocationPipeline — insert memref.dealloc for all allocs.
  --------------------------------------------------
  */

  // CORE LOGIC
  void addNovaGPUBufferizePasses(OpPassManager &pm)
  {
    // Pre-bufferization passes (per-function).
    pm.addNestedPass<func::FuncOp>(createNovaEliminateEmptyTensorsPass());
    pm.addNestedPass<func::FuncOp>(
        bufferization::createEmptyTensorToAllocTensorPass());

    // DEBUG: dump alloc_tensor patterns before InferMemorySpace
    struct PreInferDumpPass : public PassWrapper<PreInferDumpPass, OperationPass<mlir::ModuleOp>> {
      MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PreInferDumpPass)
      void runOnOperation() override {
        std::error_code ec;
        llvm::raw_fd_ostream dest("pre_infer_ir.mlir", ec, llvm::sys::fs::OpenFlags(0));
        if (!ec) { getOperation().print(dest); dest.flush(); }
      }
    };
    pm.addPass(std::make_unique<PreInferDumpPass>());

    pm.addNestedPass<func::FuncOp>(createNovaGPUInferMemorySpacePass());

    pm.addNestedPass<func::FuncOp>(
        memref::createResolveShapedTypeResultDimsPass());
    pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());

    // GPU-aware comprehensive bufferize (module-level).
    // Erases nova.fusion_barrier, converts function boundaries with identity
    // layout map, and runs OneShotBufferize with GPU alloc/copy functions.
    pm.addPass(createNovaGPUComprehensiveBufferizePass());

    // Post-bufferization cleanup (per-function).
    pm.addNestedPass<func::FuncOp>(
        memref::createResolveShapedTypeResultDimsPass());
    pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
    pm.addNestedPass<func::FuncOp>(createCSEPass());

    // NOTE: BufferLoopHoistingPass is DISABLED.
    //
    // This pass hoists memref.alloc out of loops to reuse buffers across
    // iterations. However, it treats scf.forall (parallel) the same as
    // scf.for (sequential). Hoisting an alloc out of a parallel forall
    // collapses N per-thread buffers into one shared buffer, creating a
    // race condition between threads. The per-thread K-accumulator
    // (memref<1x1x16xf32>) gets hoisted from the thread forall to
    // function scope, causing all 256 threads to share one 64-byte buffer.
    //
    // TODO: Implement a custom hoisting pass that only hoists from
    // sequential loops (scf.for) and not from parallel loops (scf.forall).
    // pm.addNestedPass<func::FuncOp>(
    //     bufferization::createBufferLoopHoistingPass());

    // Insert memref.dealloc for all memref.alloc ops.
    bufferization::BufferDeallocationPipelineOptions deallocOpts;
    bufferization::buildBufferDeallocationPipeline(pm, deallocOpts);
  }

} // namespace mlir::nova
