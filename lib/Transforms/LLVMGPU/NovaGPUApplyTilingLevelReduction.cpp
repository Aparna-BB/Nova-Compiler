// Nova GPU Apply Tiling Level Pass
//
// A unified pass that tiles a specific level (Reduction, Thread, or Subgroup)
// for ops with lowering_config attributes inside workgroup scf.forall loops.
//
// Architecture mirrors IREE's GPUApplyTilingLevel.cpp + TileAndFuseUtils.cpp:
//   - An enum `NovaTilingLevel` selects which loop level to tile.
//   - `getTiledOps()` collects all linalg ops with non-zero tile sizes at the
//     requested level (purely config-driven, like IREE).
//   - `applyTileAndFuseToEachRoot()` tiles + fuses producers for each root,
//     with IREE-matching fusion control: payloadOps exclusion, pad/dest
//     blocking, and yield replacement tracking.
//   - Level-specific cleanup patterns mirror IREE's post-tiling cleanup.
//
// Tiling levels:
//   Reduction  — K dimension → scf.for (sequential)
//   Thread     — M/N per-thread → scf.forall + GPUThreadMappingAttr
//   Subgroup   — M/N per-warp  → scf.forall + GPUWarpMappingAttr

#include "Passes.h"
#include "NovaGPUTileAndFuseUtils.h"
#include "Compiler/Transforms/LLVMGPU/NovaGPULoweringConfigUtils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "nova-tiling"

using namespace mlir;

namespace mlir::nova {

//===----------------------------------------------------------------------===//
// Tiling Level Enum — mirrors IREE::GPU::TilingLevel
//===----------------------------------------------------------------------===//

enum class NovaTilingLevel {
  Reduction, // K dimension → scf.for (sequential)
  Thread,    // M/N per-thread → scf.forall + thread mapping
  Subgroup,  // M/N per-warp  → scf.forall + warp mapping
};

// Maximum threads per block (CUDA hardware limit).
static constexpr int64_t kMaxThreadsPerBlock = 1024;

/// Returns the config key string for a given tiling level.
static StringRef getLevelKey(NovaTilingLevel level) {
  switch (level) {
  case NovaTilingLevel::Reduction:
    return kReductionKey;
  case NovaTilingLevel::Thread:
    return kThreadKey;
  case NovaTilingLevel::Subgroup:
    return kSubgroupKey;
  }
  llvm_unreachable("unknown tiling level");
}

/// Adjusts threadTiles so that the product of (actualDims[i] / threadTiles[i])
/// over all active dims is at most kMaxThreadsPerBlock.
static void clampThreadTilesToMaxThreads(ArrayRef<int64_t> actualDims,
                                         SmallVectorImpl<int64_t> &threadTiles) {
  int n = (int)threadTiles.size();
  auto computeTotal = [&]() -> int64_t {
    int64_t total = 1;
    for (int i = 0; i < n; ++i) {
      if (threadTiles[i] <= 0) continue;
      if (i >= (int)actualDims.size() || actualDims[i] <= 0 ||
          ShapedType::isDynamic(actualDims[i])) continue;
      total *= (actualDims[i] + threadTiles[i] - 1) / threadTiles[i];
    }
    return total;
  };
  while (computeTotal() > kMaxThreadsPerBlock) {
    int worstDim = -1;
    int64_t worstTrips = 0;
    for (int i = 0; i < n; ++i) {
      if (threadTiles[i] <= 0) continue;
      if (i >= (int)actualDims.size() || actualDims[i] <= 0 ||
          ShapedType::isDynamic(actualDims[i])) continue;
      int64_t trips = (actualDims[i] + threadTiles[i] - 1) / threadTiles[i];
      if (trips > worstTrips) {
        worstTrips = trips;
        worstDim = i;
      }
    }
    if (worstDim < 0 || worstTrips <= 1) break;
    threadTiles[worstDim] *= 2;
  }
}

//===----------------------------------------------------------------------===//
// getTiledOps — config-driven, mirrors IREE's getTiledOps()
//
// Collects all linalg ops that have non-zero tile sizes at the requested
// level in their lowering_config. No heuristic checks needed.
//===----------------------------------------------------------------------===//

static SmallVector<TilingInterface>
getTiledOps(func::FuncOp funcOp, NovaTilingLevel tilingLevel) {
  SmallVector<TilingInterface> targets;
  StringRef levelKey = getLevelKey(tilingLevel);

  funcOp.walk([&](TilingInterface target) {
    // Only collect linalg ops — config propagation may accidentally stamp
    // lowering_config on non-linalg TilingInterface ops (e.g. extract_slice)
    // whose TilingInterface impl can't handle our tile size queries.
    if (!isa<linalg::LinalgOp>(target.getOperation()))
      return WalkResult::advance();

    auto config = getLoweringConfig(target.getOperation());
    if (!config)
      return WalkResult::advance();

    auto tiles = getLoweringConfigTileSizes(config, levelKey);
    if (tiles.empty() || !llvm::any_of(tiles, [](int64_t t) { return t > 0; }))
      return WalkResult::advance();

    targets.push_back(target);
    return WalkResult::advance();
  });

  return targets;
}

//===----------------------------------------------------------------------===//
// getTileSizes — read directly from config using level key
//===----------------------------------------------------------------------===//

static SmallVector<OpFoldResult>
getTileSizes(RewriterBase &rewriter, TilingInterface tilingOp,
             NovaTilingLevel tilingLevel) {
  Operation *op = tilingOp.getOperation();

  // Get numLoops safely via linalg interface.
  int64_t numLoops = 0;
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op))
    numLoops = linalgOp.getNumLoops();
  else
    numLoops = tilingOp.getLoopIteratorTypes().size();
  auto zero = rewriter.getIndexAttr(0);

  auto config = getLoweringConfig(op);
  if (!config)
    return SmallVector<OpFoldResult>(numLoops, zero);

  StringRef levelKey = getLevelKey(tilingLevel);
  SmallVector<int64_t> tiles = getLoweringConfigTileSizes(config, levelKey);

  // Pad with zeros to numLoops.
  while ((int64_t)tiles.size() < numLoops)
    tiles.push_back(0);
  if ((int64_t)tiles.size() > numLoops)
    return SmallVector<OpFoldResult>(numLoops, zero);

  // Derived-thread config: recompute thread tiles from the op's actual
  // (K-tiled) loop ranges and the stored target_threads count.  This ensures
  // the copy forall trip count matches the matmul forall trip count, enabling
  // FuseForalls in Step 6.  Mirrors IREE's DerivedThreadConfigAttr.
  if (tilingLevel == NovaTilingLevel::Thread && isDerivedThreadConfig(config)) {
    int64_t targetThreads = getTargetThreadCount(config);
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
      SmallVector<int64_t> loopRanges = linalgOp.getStaticLoopRanges();
      unsigned elemBits =
          getElementTypeOrSelf(linalgOp->getResultTypes()[0])
              .getIntOrFloatBitWidth();
      tiles = deriveThreadTileSizes(loopRanges, targetThreads, elemBits);
      // Pad/truncate to numLoops.
      while ((int64_t)tiles.size() < numLoops)
        tiles.push_back(0);
      tiles.resize(numLoops);

      LLVM_DEBUG(llvm::dbgs() << "[nova-tiling] derived thread tiles for "
                               << op->getName() << ": [";
                 for (int64_t t : tiles) llvm::dbgs() << t << " ";
                 llvm::dbgs() << "] target=" << targetThreads << "\n");
    }
  }

  // Thread level: clamp to max threads using the op's ACTUAL loop ranges.
  //
  // The thread forall iterates over actualDim / threadTile for each dim.
  // When an op is fused into a block forall that doesn't tile some dims
  // (e.g., a batch_matmul inside a single-block weight-gradient forall),
  // the actualDims can be much larger than the workgroup tiles from config.
  // We must clamp based on actualDims to limit real thread count ≤ 1024.
  //
  // This is safe because outer parallel dims now have threadTile=0 (not 1),
  // so they don't create spurious thread iterations. Only dims with
  // non-zero thread tiles contribute to the thread count.
  if (tilingLevel == NovaTilingLevel::Thread) {
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
      SmallVector<int64_t> actualDims = linalgOp.getStaticLoopRanges();
      clampThreadTilesToMaxThreads(actualDims, tiles);
    }
  }

  SmallVector<OpFoldResult> tileSizes;
  for (int64_t t : tiles)
    tileSizes.push_back(rewriter.getIndexAttr(t));
  return tileSizes;
}

//===----------------------------------------------------------------------===//
// applyTileAndFuseToEachRoot — mirrors IREE's TileAndFuseUtils.cpp
//
// For each root op:
//   1. Collect the set of ops that will be tiled+fused (for fusion control)
//   2. Compute yield replacement set (dominance-based)
//   3. Build tiling options (scf.for for Reduction, scf.forall for Thread/Sub)
//   4. Build fusion control fn matching IREE's logic
//   5. Tile and fuse
//   6. Replace original uses with tiled results
//===----------------------------------------------------------------------===//

static LogicalResult
applyTileAndFuseToEachRoot(func::FuncOp funcOp, IRRewriter &rewriter,
                           SmallVector<TilingInterface> &targetOps,
                           NovaTilingLevel tilingLevel) {
  MLIRContext *ctx = funcOp.getContext();

  // Build a set of payload ops for fusion control (avoid fusing independently-
  // tiled ops into each other). Mirrors IREE's payloadOps set.
  llvm::SmallDenseSet<TilingInterface> payloadOps(targetOps.begin(),
                                                   targetOps.end());

  for (TilingInterface tilingOp : targetOps) {
    // Skip if already erased by a previous iteration's replacement.
    // After replaceAllUsesWith + eraseOp, the op is removed from its block.
    if (!tilingOp->getBlock())
      continue;

    // Verify it's still a linalg op with config (memory could be reused).
    if (!isa<linalg::LinalgOp>(tilingOp.getOperation()))
      continue;
    if (!getLoweringConfig(tilingOp.getOperation()))
      continue;

    DominanceInfo dominanceInfo(tilingOp);

    // Collect the transitive set of ops that will be tiled+fused with this
    // root. Used for yield replacement computation.
    llvm::SmallDenseSet<Operation *> tiledAndFusedOps;
    collectTiledAndFusedOps(tilingOp.getOperation(), tiledAndFusedOps);

    // Compute yieldReplacementsFor: ops whose results have users dominated
    // by the root op need yield replacement to maintain correctness.
    // Mirrors IREE TileAndFuseUtils.cpp lines 287-296.
    llvm::DenseSet<Operation *> yieldReplacementsFor;
    for (auto *op : tiledAndFusedOps) {
      if (llvm::any_of(op->getUsers(), [&](Operation *user) {
            return dominanceInfo.properlyDominates(tilingOp.getOperation(),
                                                   user);
          })) {
        yieldReplacementsFor.insert(op);
      }
    }

    // Get tile sizes from config.
    SmallVector<OpFoldResult> tileSizes =
        getTileSizes(rewriter, tilingOp, tilingLevel);

    // If all tile sizes are 0, skip.
    bool anyNonZero = llvm::any_of(tileSizes, [](OpFoldResult ofr) {
      auto cst = getConstantIntValue(ofr);
      return cst && *cst != 0;
    });
    if (!anyNonZero)
      continue;

    // Build tiling options.
    scf::SCFTilingOptions tilingOptions;
    tilingOptions.setTileSizes(tileSizes);

    if (tilingLevel == NovaTilingLevel::Reduction) {
      tilingOptions.setLoopType(scf::SCFTilingOptions::LoopType::ForOp);
    } else {
      // Thread / Subgroup: parallel scf.forall with GPU mapping.
      tilingOptions.setLoopType(scf::SCFTilingOptions::LoopType::ForallOp);

      // Check if any non-zero tile is on a reduction dim (full-reduction ops).
      // If so, use partial reduction to parallelize the reduction across threads.
      bool hasReductionTile = false;
      if (auto linalgOp = dyn_cast<linalg::LinalgOp>(tilingOp.getOperation())) {
        auto iterTypes = linalgOp.getIteratorTypesArray();
        for (int i = 0; i < (int)tileSizes.size() && i < (int)iterTypes.size();
             ++i) {
          if (!isZeroInteger(tileSizes[i]) &&
              linalg::isReductionIterator(iterTypes[i])) {
            hasReductionTile = true;
            break;
          }
        }
      }
      // If the op uses linalg::IndexOp in its body for data-dependent indexing
      // (e.g. gather-style tensor.extract), PartialReductionOuterParallel would
      // clone the body into a partial-reduction op where IndexOp(i) returns the
      // within-tile index (always 0 for tile=1) instead of the global index.
      // Skip thread tiling for such ops to avoid incorrect index substitution.
      if (hasReductionTile) {
        bool hasIndexOp = false;
        if (auto linalgOp = dyn_cast<linalg::LinalgOp>(tilingOp.getOperation()))
          linalgOp.getBlock()->walk(
              [&](linalg::IndexOp) { hasIndexOp = true; });
        if (hasIndexOp)
          continue; // leave this op untiled at Thread level
        tilingOptions.setReductionTilingStrategy(
            ReductionTilingStrategy::PartialReductionOuterParallel);
      }

      SmallVector<Attribute> mapping;
      int idx = 0;
      for (auto size : tileSizes) {
        if (isZeroInteger(size))
          continue;
        unsigned mappingId =
            static_cast<unsigned>(gpu::MappingId::LinearDim0) + idx++;
        if (tilingLevel == NovaTilingLevel::Thread) {
          mapping.push_back(gpu::GPUThreadMappingAttr::get(
              ctx, static_cast<gpu::MappingId>(mappingId)));
        } else {
          mapping.push_back(gpu::GPUWarpMappingAttr::get(
              ctx, static_cast<gpu::MappingId>(mappingId)));
        }
      }
      // Reverse so innermost dim gets LinearDim0 (fastest-moving).
      tilingOptions.setMapping(llvm::to_vector(llvm::reverse(mapping)));
    }

    // Build fusion control function matching IREE's logic.
    scf::SCFTileAndFuseOptions tileAndFuseOptions;
    tileAndFuseOptions.setTilingOptions(tilingOptions);

    scf::SCFTileAndFuseOptions::ControlFnTy controlFn =
        [&](tensor::ExtractSliceOp candidateSliceOp, OpResult originalProducer,
            bool isDestinationOperand)
        -> std::optional<scf::SCFTileAndFuseOptions::ControlFnResult> {
      Operation *owner = originalProducer.getOwner();

      // Reduction/Subgroup: do not fuse pad ops. We fuse them as a cleanup
      // pattern instead (ExtractSliceOfPadTensorSwap).
      if (tilingLevel == NovaTilingLevel::Reduction ||
          tilingLevel == NovaTilingLevel::Subgroup) {
        if (isa<tensor::PadOp>(owner))
          return std::nullopt;
      }

      // Yield replacement: needed for ops with post-root users, but NOT
      // at reduction level (would yield large tensors).
      bool yieldProducerReplacement = false;
      if (tilingLevel != NovaTilingLevel::Reduction) {
        yieldProducerReplacement = yieldReplacementsFor.contains(owner);
      }

      // Core fusion decision: fuse if the producer is NOT independently
      // tiled at this level (i.e., not in the payloadOps set).
      bool shouldFuse = false;
      if (auto tilingOwner = dyn_cast<TilingInterface>(owner)) {
        shouldFuse = !payloadOps.contains(tilingOwner);
      }

      // Do not fuse destination operands at reduction level.
      if (isDestinationOperand &&
          tilingLevel == NovaTilingLevel::Reduction) {
        shouldFuse = false;
      }

      if (shouldFuse) {
        return scf::SCFTileAndFuseOptions::ControlFnResult{
            yieldProducerReplacement};
      }
      return std::nullopt;
    };
    tileAndFuseOptions.setFusionControlFn(controlFn);

    // Build cleanup patterns (passed to tileConsumerAndFuseProducersUsingSCF).
    RewritePatternSet cleanupPatterns(ctx);

    // Fuse pad without zero-slice guard for Reduction/Thread levels.
    if (tilingLevel == NovaTilingLevel::Reduction ||
        tilingLevel == NovaTilingLevel::Thread) {
      cleanupPatterns.add<linalg::ExtractSliceOfPadTensorSwapPattern>(
          ctx, [](tensor::ExtractSliceOp) -> std::optional<bool> {
            return false; // no zero-slice guard
          });
    }

    // Skip cleanup for Subgroup level — IREE skips because lane tiling
    // follows and fusion must happen there.
    if (tilingLevel != NovaTilingLevel::Subgroup) {
      tensor::ExtractSliceOp::getCanonicalizationPatterns(cleanupPatterns, ctx);
      tensor::populateMergeConsecutiveInsertExtractSlicePatterns(
          cleanupPatterns);
    }

    tileAndFuseOptions.cleanupPatterns =
        FrozenRewritePatternSet(std::move(cleanupPatterns));

    // Tile and fuse.
    rewriter.setInsertionPoint(tilingOp);
    FailureOr<scf::SCFTileAndFuseResult> result =
        scf::tileConsumerAndFuseProducersUsingSCF(rewriter, tilingOp,
                                                  tileAndFuseOptions);
    if (failed(result)) {
      tilingOp.emitWarning()
          << "nova-gpu-apply-tiling-level: tiling failed at level "
          << static_cast<int>(tilingLevel) << ", skipping\n";
      continue;
    }

    // Replace original uses with tiled results.
    // Use replaceAllUsesWith (not dominance-based replaceUsesWithIf) to
    // ensure the original op becomes use_empty and can be erased. This is
    // safe because the tiled loop result dominates all original users.
    for (auto [origValue, replacement] : result->replacements)
      rewriter.replaceAllUsesWith(origValue, replacement);
  }
  return success();
}

//===----------------------------------------------------------------------===//
// applyCleanupPatterns — post-tiling cleanup
// Mirrors IREE GPUApplyTilingLevel.cpp lines 107-122.
//===----------------------------------------------------------------------===//

static LogicalResult applyCleanupPatterns(func::FuncOp funcOp,
                                          NovaTilingLevel tilingLevel) {
  MLIRContext *ctx = funcOp.getContext();
  RewritePatternSet patterns(ctx);

  // Fold empty tensors and merge consecutive insert/extract slices.
  tensor::populateFoldTensorEmptyPatterns(patterns);
  tensor::populateMergeConsecutiveInsertExtractSlicePatterns(patterns);

  tensor::InsertSliceOp::getCanonicalizationPatterns(patterns, ctx);
  tensor::ExtractSliceOp::getCanonicalizationPatterns(patterns, ctx);
  scf::ForOp::getCanonicalizationPatterns(patterns, ctx);
  linalg::populateLinalgTilingCanonicalizationPatterns(patterns);

  if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
    funcOp.emitError("nova-gpu-apply-tiling-level: cleanup patterns failed\n");
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Pass implementations — one per level
//===----------------------------------------------------------------------===//

template <typename DerivedPass>
struct NovaGPUApplyTilingLevelBase
    : public PassWrapper<DerivedPass, OperationPass<func::FuncOp>> {

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, linalg::LinalgDialect,
                    tensor::TensorDialect, affine::AffineDialect,
                    gpu::GPUDialect>();
  }

  void applyTilingLevel(NovaTilingLevel tilingLevel) {
    func::FuncOp funcOp = this->getOperation();
    IRRewriter rewriter(funcOp.getContext());

    auto targetOps = getTiledOps(funcOp, tilingLevel);
    if (targetOps.empty())
      return;

    if (failed(applyTileAndFuseToEachRoot(funcOp, rewriter, targetOps,
                                           tilingLevel))) {
      this->signalPassFailure();
      return;
    }

    // Skip cleanup for Subgroup level — lane tiling follows.
    if (tilingLevel == NovaTilingLevel::Subgroup)
      return;

    if (failed(applyCleanupPatterns(funcOp, tilingLevel)))
      this->signalPassFailure();
  }
};

//===--- Reduction pass ---================================================//

struct NovaGPUApplyTilingLevelReductionPass final
    : NovaGPUApplyTilingLevelBase<NovaGPUApplyTilingLevelReductionPass> {

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      NovaGPUApplyTilingLevelReductionPass)

  NovaGPUApplyTilingLevelReductionPass() = default;
  NovaGPUApplyTilingLevelReductionPass(
      const NovaGPUApplyTilingLevelReductionPass &pass)
      : NovaGPUApplyTilingLevelBase(pass) {}

  void runOnOperation() override {
    applyTilingLevel(NovaTilingLevel::Reduction);
  }

  StringRef getArgument() const override {
    return "nova-gpu-apply-tiling-level-reduction";
  }
  StringRef getDescription() const override {
    return "Tiles reduction (K) dimension into inner scf.for loop. "
           "Config-driven. Mirrors IREE GPUApplyTilingLevel(Reduction).";
  }
};

//===--- Thread pass ---===================================================//

struct NovaGPUApplyTilingLevelThreadPass final
    : NovaGPUApplyTilingLevelBase<NovaGPUApplyTilingLevelThreadPass> {

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      NovaGPUApplyTilingLevelThreadPass)

  NovaGPUApplyTilingLevelThreadPass() = default;
  NovaGPUApplyTilingLevelThreadPass(
      const NovaGPUApplyTilingLevelThreadPass &pass)
      : NovaGPUApplyTilingLevelBase(pass) {}

  void runOnOperation() override { applyTilingLevel(NovaTilingLevel::Thread); }

  StringRef getArgument() const override {
    return "nova-gpu-apply-tiling-level-thread";
  }
  StringRef getDescription() const override {
    return "Tiles M/N parallel dims to per-thread register tiles. "
           "Config-driven. Mirrors IREE GPUApplyTilingLevel(Thread).";
  }
};

//===--- Subgroup pass ---=================================================//

struct NovaGPUApplyTilingLevelSubgroupPass final
    : NovaGPUApplyTilingLevelBase<NovaGPUApplyTilingLevelSubgroupPass> {

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      NovaGPUApplyTilingLevelSubgroupPass)

  NovaGPUApplyTilingLevelSubgroupPass() = default;
  NovaGPUApplyTilingLevelSubgroupPass(
      const NovaGPUApplyTilingLevelSubgroupPass &pass)
      : NovaGPUApplyTilingLevelBase(pass) {}

  void runOnOperation() override { applyTilingLevel(NovaTilingLevel::Subgroup); }

  StringRef getArgument() const override {
    return "nova-gpu-apply-tiling-level-subgroup";
  }
  StringRef getDescription() const override {
    return "Tiles M/N parallel dims to per-subgroup (warp) tiles. "
           "Config-driven. Mirrors IREE GPUApplyTilingLevel(Subgroup).";
  }
};

//===----------------------------------------------------------------------===//
// Public factory functions & registration
//===----------------------------------------------------------------------===//

std::unique_ptr<Pass> createNovaGPUApplyTilingLevelReductionPass() {
  return std::make_unique<NovaGPUApplyTilingLevelReductionPass>();
}
std::unique_ptr<Pass> createNovaGPUApplyTilingLevelThreadPass() {
  return std::make_unique<NovaGPUApplyTilingLevelThreadPass>();
}
std::unique_ptr<Pass> createNovaGPUApplyTilingLevelSubgroupPass() {
  return std::make_unique<NovaGPUApplyTilingLevelSubgroupPass>();
}

void registerNovaGPUApplyTilingLevelReductionPass() {
  PassRegistration<NovaGPUApplyTilingLevelReductionPass>();
}
void registerNovaGPUApplyTilingLevelThreadPass() {
  PassRegistration<NovaGPUApplyTilingLevelThreadPass>();
}
void registerNovaGPUApplyTilingLevelSubgroupPass() {
  PassRegistration<NovaGPUApplyTilingLevelSubgroupPass>();
}

} // namespace mlir::nova
