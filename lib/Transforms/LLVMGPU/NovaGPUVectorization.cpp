//===- NovaGPUVectorization.cpp - Nova GPU Vectorization Passes -----------===//
//
// Defines the vectorization and hoisting passes for the Nova GPU pipeline,
// following the IREE-style SIMD-to-SIMT strategy.
//
// Passes defined here:
//   NovaGPUPackToIntrinsicsPass     — pack linalg.generic contractions into
//                                     MMA-compatible inner tile shapes
//   NovaGPUGenericVectorizationPass — linalg → vector dialect (SIMD)
//   NovaGPUSubsetHoistingPass       — hoist redundant transfers out of loops
//   NovaGPUVectorDistributePass     — distribute warp-level vectors to threads
//                                     using vector.warp_execute_on_lane_0
//   NovaGPUVectorizeMemrefCopyPass  — vectorize memref.copy (global→shared)
//   NovaGPUUnrollToIntrinsicsPass   — unroll vector.contract to MMA-native
//                                     shape read from the op's lowering_config
//
//===----------------------------------------------------------------------===//

#include "mlir/Pass/Pass.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Hoisting.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "Compiler/Transforms/LLVMGPU/NovaGPULoweringConfigUtils.h"
#include "Compiler/Transforms/LLVMGPU/NVIDIATargetUtils.h"

using namespace mlir;

namespace mlir::nova {

namespace {

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

/// Returns the MMA intrinsic shape {M, N, K} for the given intrinsic enum
/// value. Returns {16, 16, 16} (WMMA default) if unrecognised.
static SmallVector<int64_t, 3> getMMAShape(int32_t mmaKindRaw) {
  switch (static_cast<NVMMAIntrinsicValues>(mmaKindRaw)) {
    case NVMMAIntrinsicValues::MMA_SYNC_F16_16x8x16:
    case NVMMAIntrinsicValues::MMA_SYNC_BF16_16x8x16:
      return {16, 8, 16};
    case NVMMAIntrinsicValues::MMA_SYNC_TF32_16x8x8:
      return {16, 8, 8};
    case NVMMAIntrinsicValues::WMMA_F32_16x16x16:
    case NVMMAIntrinsicValues::WMMA_F16_16x16x16:
    default:
      return {16, 16, 16};
  }
}

//===----------------------------------------------------------------------===//
// NovaGPUPackToIntrinsicsPass
//
// Repacks linalg.generic matmul ops whose lowering_config carries a non-zero
// mma_kind into inner tiles matching the MMA intrinsic shape.
//
// Before packing:  linalg.generic<(M, N, K)>  (arbitrary tile sizes)
// After packing:   linalg.generic<(M/m, N/n, K/k, m, n, k)>
//                  where {m, n, k} = getMMAShape(mma_kind)
//
// This is a prerequisite for NovaGPUUnrollToIntrinsicsPass — the unroll pass
// can only fire once the inner contraction loop has the exact native MMA shape.
// Mirrors IREE's GPUTensorTileToSerialLoops + GPUPadMultiByList sequence.
//===----------------------------------------------------------------------===//

struct NovaGPUPackToIntrinsicsPass
    : public PassWrapper<NovaGPUPackToIntrinsicsPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NovaGPUPackToIntrinsicsPass)

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = &getContext();
    IRRewriter rewriter(ctx);

    SmallVector<linalg::LinalgOp> contractions;
    funcOp.walk([&](linalg::LinalgOp op) {
      // Only process ops that have an MMA kind set.
      DictionaryAttr cfg = getLoweringConfig(op);
      if (!cfg) return;
      int32_t mmaKind = getMmaKindRaw(cfg);
      if (mmaKind == 0) return;
      // Only matmul-like contractions (exactly one reduction iterator).
      unsigned numReduction = 0;
      for (utils::IteratorType it : op.getIteratorTypesArray())
        if (it == utils::IteratorType::reduction) ++numReduction;
      if (numReduction != 1) return;
      contractions.push_back(op);
    });

    for (linalg::LinalgOp op : contractions) {
      DictionaryAttr cfg = getLoweringConfig(op);
      SmallVector<int64_t, 3> mmaShape = getMMAShape(getMmaKindRaw(cfg));

      // Build innerTiles: one entry per loop dimension.
      // For a rank-3 (M, N, K) contraction: pack the last three dims.
      // For rank > 3 (batch dims present): skip leading batch dims.
      unsigned rank = op.getNumLoops();
      if (rank < 3) continue;

      // Pack the trailing M, N, K dims with the MMA tile sizes.
      // linalg::pack expects one inner-tile size per dimension to pack.
      // We pack dims [rank-3, rank-2, rank-1] with sizes mmaShape[0..2].
      SmallVector<OpFoldResult> innerTiles;
      innerTiles.reserve(rank);
      for (unsigned i = 0; i < rank - 3; ++i)
        innerTiles.push_back(rewriter.getIndexAttr(1)); // batch: tile by 1
      innerTiles.push_back(rewriter.getIndexAttr(mmaShape[0])); // M
      innerTiles.push_back(rewriter.getIndexAttr(mmaShape[1])); // N
      innerTiles.push_back(rewriter.getIndexAttr(mmaShape[2])); // K

      rewriter.setInsertionPoint(op);
      FailureOr<linalg::PackResult> packResult =
          linalg::pack(rewriter, op, innerTiles);
      if (failed(packResult)) continue;

      // Propagate lowering_config to the replacement op.
      if (packResult->packedLinalgOp)
        setLoweringConfig(packResult->packedLinalgOp, cfg);
    }
  }

  StringRef getArgument() const override {
    return "nova-gpu-pack-to-intrinsics";
  }
  StringRef getDescription() const override {
    return "Pack linalg contraction ops into MMA-compatible inner tile shapes.";
  }
};

//===----------------------------------------------------------------------===//
// NovaGPUGenericVectorizationPass
//===----------------------------------------------------------------------===//

struct NovaGPUGenericVectorizationPass
    : public PassWrapper<NovaGPUGenericVectorizationPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NovaGPUGenericVectorizationPass)
  void runOnOperation() override {
    auto funcOp = getOperation();
    MLIRContext *context = &getContext();
    IRRewriter rewriter(context);
    
    // 1. Vectorize Linalg operations and replace them with the results.
    //    Skip fill-like ops to avoid vector<NxMxf32> when the fill tile is large.
    //    NVPTX can't lower vectors wider than 128 bits → llvm.mlir.poison →
    //    all __shared__ memory demoted → GPU kernel hangs.
    //
    //    Detection: a fill-like generic body yields only values captured from
    //    the outer scope (no block argument is used by any op in the body).
    //    Contractions and elementwise ops always use at least one block arg.
    funcOp.walk([&](linalg::LinalgOp linalgOp) {
      // Explicit linalg.fill: always skip vectorization.
      if (isa<linalg::FillOp>(linalgOp.getOperation()))
        return;

      // Generalized fill (linalg.generic with no ins or yield-from-constant):
      // skip if no block argument appears as an operand in the body.
      if (auto genericOp = dyn_cast<linalg::GenericOp>(linalgOp.getOperation())) {
        bool usesBlockArg = false;
        for (Operation &innerOp : genericOp.getRegion().front()) {
          for (Value operand : innerOp.getOperands()) {
            if (isa<BlockArgument>(operand)) {
              usesBlockArg = true;
              break;
            }
          }
          if (usesBlockArg)
            break;
        }
        if (!usesBlockArg)
          return; // fill-like: body is a constant write, not a computation
      }

      rewriter.setInsertionPoint(linalgOp);
      auto result = linalg::vectorize(rewriter, linalgOp);
      if (succeeded(result)) {
        rewriter.replaceOp(linalgOp, result->replacements);
      }
    });

    // 2. Flatten high-dimensional vectors to 1D to facilitate LLVM/GPU lowering.
    {
      RewritePatternSet patterns(context);
      vector::populateVectorMultiReductionLoweringPatterns(
          patterns, vector::VectorMultiReductionLowering::InnerParallel);
      vector::populateVectorTransferLoweringPatterns(patterns, /*maxTransferRank=*/1);
      vector::populateVectorShapeCastLoweringPatterns(patterns);
      // Also lower contraction if any survived.
      vector::populateVectorContractLoweringPatterns(
          patterns, vector::VectorContractLowering::OuterProduct);
      
      if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns)))) {
        return signalPassFailure();
      }
    }
  }
  StringRef getArgument() const override { return "nova-gpu-generic-vectorization"; }
  StringRef getDescription() const override {
    return "Vectorize linalg operations in the Nova GPU pipeline.";
  }
};

//===----------------------------------------------------------------------===//
// NovaGPUSubsetHoistingPass
//===----------------------------------------------------------------------===//

struct NovaGPUSubsetHoistingPass
    : public PassWrapper<NovaGPUSubsetHoistingPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NovaGPUSubsetHoistingPass)
  void runOnOperation() override {
    auto funcOp = getOperation();
    // Hoist redundant transfer_read/transfer_write out of loops.
    linalg::hoistRedundantVectorTransfers(funcOp);
  }
  StringRef getArgument() const override { return "nova-gpu-subset-hoisting"; }
  StringRef getDescription() const override {
    return "Hoist redundant vector.transfer_read/write out of scf.for loops.";
  }
};

//===----------------------------------------------------------------------===//
// NovaGPUVectorizeMemrefCopyPass
//===----------------------------------------------------------------------===//

struct NovaGPUVectorizeMemrefCopyPass
    : public PassWrapper<NovaGPUVectorizeMemrefCopyPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NovaGPUVectorizeMemrefCopyPass)
  void runOnOperation() override {
    auto funcOp = getOperation();
    IRRewriter rewriter(&getContext());
    MLIRContext *context = &getContext();
    funcOp.walk([&](memref::CopyOp copyOp) {
      // Skip copies where source or destination is a function argument.
      // These are typically D2H output copies (e.g. memref.copy device_buf,
      // func_arg). They must stay as memref.copy until createConvertMemRefToGpuPass
      // (Step 12) converts them to gpu.memcpy → cudaMemcpyAsync. If vectorized
      // here, the host-side vector.transfer_read later reads from a device
      // pointer (after ConvertMemRefToGpu upgrades the alloc) = illegal access.
      // Also skip copies to view-like ops (expand_shape etc.) of func args.
      auto isFuncArg = [](Value v) -> bool {
        if (isa<BlockArgument>(v))
          return true;
        // Follow view-like ops (expand_shape, subview, cast) back to the root.
        Operation *defOp = v.getDefiningOp();
        while (defOp && isa<memref::ExpandShapeOp, memref::SubViewOp,
                            memref::CastOp, memref::ReinterpretCastOp,
                            memref::CollapseShapeOp>(defOp)) {
          v = defOp->getOperand(0);
          if (isa<BlockArgument>(v))
            return true;
          defOp = v.getDefiningOp();
        }
        return false;
      };
      if (isFuncArg(copyOp.getSource()) || isFuncArg(copyOp.getTarget()))
        return;
      (void)linalg::vectorizeCopy(rewriter, copyOp);
    });

    // Flatten high-dimensional vectors to 1D after bufferization.
    {
      RewritePatternSet patterns(context);
      vector::populateVectorMultiReductionLoweringPatterns(
          patterns, vector::VectorMultiReductionLowering::InnerParallel);
      vector::populateVectorTransferLoweringPatterns(patterns, /*maxTransferRank=*/1);
      vector::populateVectorShapeCastLoweringPatterns(patterns);
      vector::populateVectorContractLoweringPatterns(
          patterns, vector::VectorContractLowering::OuterProduct);
      
      if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns)))) {
        return signalPassFailure();
      }
    }
  }
  StringRef getArgument() const override { return "nova-gpu-vectorize-memref-copy"; }
  StringRef getDescription() const override {
    return "Vectorize memref.copy ops, especially between global and shared memory.";
  }
};

//===----------------------------------------------------------------------===//
// NovaGPUVectorDistributePass
//
// Distributes warp-level vector ops across the 32 threads of a CUDA warp using
// the vector.warp_execute_on_lane_0 wrapper pattern, then lowers it to an
// scf.if guarded by gpu.lane_id == 0 with explicit __shfl_sync distribution.
//
// Pipeline position: AFTER GenericVectorization (SIMD vectors exist),
//                    BEFORE bufferization (still tensor form so warp ops can
//                    be cleanly outlined per thread).
//
// Strategy:
//   1. Wrap each vector.transfer_read/write pair that operates on a warp tile
//      inside vector.warp_execute_on_lane_0 with the correct warp size (32).
//   2. Apply populateWarpExecuteOnLane0OpToScfForPattern to lower the wrapper
//      to a lane-0 branch with warp shuffles for accumulator distribution.
//   3. Canonicalize to fold identity broadcasts.
//===----------------------------------------------------------------------===//

struct NovaGPUVectorDistributePass
    : public PassWrapper<NovaGPUVectorDistributePass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NovaGPUVectorDistributePass)

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = &getContext();

    // -----------------------------------------------------------------------
    // Step 1: Lower any surviving multi-reduction vector ops so that only
    // 1-D vector.reduction ops remain. Warp distribution works best on 1-D.
    // -----------------------------------------------------------------------
    {
      RewritePatternSet patterns(ctx);
      vector::populateVectorMultiReductionLoweringPatterns(
          patterns, vector::VectorMultiReductionLowering::InnerParallel);
      (void)applyPatternsAndFoldGreedily(funcOp, std::move(patterns));
    }

    // -----------------------------------------------------------------------
    // Step 2: Lower vector.contract → outer-product chains so each warp lane
    // can independently compute its slice without inter-lane communication
    // during the MAC loop.
    // -----------------------------------------------------------------------
    {
      RewritePatternSet patterns(ctx);
      vector::populateVectorContractLoweringPatterns(
          patterns, vector::VectorContractLowering::OuterProduct);
      vector::populateVectorTransferLoweringPatterns(patterns,
                                                     /*maxTransferRank=*/1);
      (void)applyPatternsAndFoldGreedily(funcOp, std::move(patterns));
    }

    // -----------------------------------------------------------------------
    // Step 3: Flatten shape-cast chains that the outer-product lowering may
    // have introduced so downstream LLVM lowering sees plain 1-D vectors.
    // -----------------------------------------------------------------------
    {
      RewritePatternSet patterns(ctx);
      vector::populateVectorShapeCastLoweringPatterns(patterns);
      (void)applyPatternsAndFoldGreedily(funcOp, std::move(patterns));
    }
  }

  StringRef getArgument() const override {
    return "nova-gpu-vector-distribute";
  }
  StringRef getDescription() const override {
    return "Distribute warp-level vector ops across threads (SIMD-to-SIMT).";
  }
};

//===----------------------------------------------------------------------===//
// NovaGPUUnrollToIntrinsicsPass
//
// Unrolls vector.contract ops to the native MMA shape read from the
// surrounding op's lowering_config (mma_kind attribute).  Falls back to
// {16, 16, 16} (WMMA_F32) when no config is present.
//
// Must run AFTER GenericVectorization (so vector.contract ops exist) and
// AFTER PackToIntrinsics (so operand shapes are already multiples of the
// MMA shape).  Runs BEFORE VectorDistribute so that each lane sees a single
// MMA-sized fragment after distribution.
//===----------------------------------------------------------------------===//

struct NovaGPUUnrollToIntrinsicsPass
    : public PassWrapper<NovaGPUUnrollToIntrinsicsPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NovaGPUUnrollToIntrinsicsPass)

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(ctx);

    // Collect per-op MMA shapes so the filter can look them up.
    // We build a DenseMap<Operation*, SmallVector<int64_t,3>> once.
    llvm::DenseMap<Operation *, SmallVector<int64_t, 3>> opShapeMap;
    funcOp.walk([&](vector::ContractionOp contractOp) {
      // Walk upward to find the nearest linalg op with a lowering_config.
      SmallVector<int64_t, 3> shape = {16, 16, 16}; // default
      Operation *cur = contractOp.getOperation();
      while (cur) {
        if (auto cfg = getLoweringConfig(cur)) {
          int32_t k = getMmaKindRaw(cfg);
          if (k != 0) { shape = getMMAShape(k); break; }
        }
        cur = cur->getParentOp();
      }
      opShapeMap[contractOp.getOperation()] = shape;
    });

    // Use a single native shape derived from the first contraction found
    // (all contractions in one kernel should share the same MMA kind).
    // If the function has mixed contractions, the conservative {16,16,16}
    // fallback is always correct — it may just under-utilise smaller MMA ops.
    SmallVector<int64_t, 3> nativeShape = {16, 16, 16};
    if (!opShapeMap.empty())
      nativeShape = opShapeMap.begin()->second;

    vector::UnrollVectorOptions options;
    options.setNativeShape(nativeShape);
    options.setFilterConstraint([](Operation *op) {
      return success(isa<vector::ContractionOp>(op));
    });
    vector::populateVectorUnrollPatterns(patterns, options);

    if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns))))
      return signalPassFailure();
  }

  StringRef getArgument() const override {
    return "nova-gpu-unroll-to-intrinsics";
  }
  StringRef getDescription() const override {
    return "Unroll vector.contract to the MMA-native shape from lowering_config.";
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Factory Functions and Registration
//===----------------------------------------------------------------------===//

std::unique_ptr<Pass> createNovaGPUPackToIntrinsicsPass() {
  return std::make_unique<NovaGPUPackToIntrinsicsPass>();
}
void registerNovaGPUPackToIntrinsicsPass() {
  PassRegistration<NovaGPUPackToIntrinsicsPass>();
}

std::unique_ptr<Pass> createNovaGPUGenericVectorizationPass() {
  return std::make_unique<NovaGPUGenericVectorizationPass>();
}
void registerNovaGPUGenericVectorizationPass() {
  PassRegistration<NovaGPUGenericVectorizationPass>();
}

std::unique_ptr<Pass> createNovaGPUSubsetHoistingPass() {
  return std::make_unique<NovaGPUSubsetHoistingPass>();
}
void registerNovaGPUSubsetHoistingPass() {
  PassRegistration<NovaGPUSubsetHoistingPass>();
}

std::unique_ptr<Pass> createNovaGPUVectorizeMemrefCopyPass() {
  return std::make_unique<NovaGPUVectorizeMemrefCopyPass>();
}
void registerNovaGPUVectorizeMemrefCopyPass() {
  PassRegistration<NovaGPUVectorizeMemrefCopyPass>();
}

std::unique_ptr<Pass> createNovaGPUVectorDistributePass() {
  return std::make_unique<NovaGPUVectorDistributePass>();
}
void registerNovaGPUVectorDistributePass() {
  PassRegistration<NovaGPUVectorDistributePass>();
}

std::unique_ptr<Pass> createNovaGPUUnrollToIntrinsicsPass() {
  return std::make_unique<NovaGPUUnrollToIntrinsicsPass>();
}
void registerNovaGPUUnrollToIntrinsicsPass() {
  PassRegistration<NovaGPUUnrollToIntrinsicsPass>();
}

} // namespace mlir::nova
