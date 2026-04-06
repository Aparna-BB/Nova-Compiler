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
// Pipeline order:
//
//   Stage 0    : Host Constant Propagation (InlineHostConstantsPass)
//   Stage 1    : Frontend dialect lowering (Nova → Arith/Tosa/Linalg)
//   Stage 2    : Pre-tiling fusion (FuseReduction, Elementwise, Horizontal)
//   Stage 3    : Unit-extent dim folding (before tiling)
//   Stage 4    : Select lowering strategy (stamps lowering_config)
//   Stage 5    : Tile and distribute to workgroups
//   Stage 6    : Pad operands to static tile sizes
//   Stage 7    : Promote operands to shared memory  [BEFORE K-TILING]
//   Stage 8    : Tile reduction (K) dimension       [AFTER PROMOTION]
//   Stage 9    : Tile thread-level M/N dimensions
//   Stage 10   : Normalize loop bounds
//   Stage 11   : Fuse and hoist parallel loops
//   Stage 12   : Greedily distribute orphaned ops
//   Stage 13   : Lower barrier regions
//   Stage 14   : Post-tiling elementwise fusion
//   Stage 15   : CastTypeToFitMMA             [BEFORE vectorization - FIX]
//   Stage 16   : LowerPackOps                 [BEFORE vectorization - FIX]
//   Stage 17   : SubsetHoisting               [BEFORE vectorization - FIX]
//   Stage 18   : Vectorization (linalg → vector.contract)
//   Stage 19   : UnrollToIntrinsics           [AFTER type cast - FIX]
//   Stage 20   : GeneralizeNamedOps (sm_80+ only, post-vectorization)
//   Stage 21   : Host-side vector scalarization (before bufferization)
//   Stage 22   : GPU-aware bufferization (tensor → memref)
//   Stage 23   : Vectorize memref copies
//   Stage 24   : Post-bufferization normalization
//   Stage 25   : Post-bufferization buffer optimizations
//   Stage 26   : scf.forall → gpu.launch
//   Stage 27   : Lower remaining linalg → scf loops
//   Stage 28   : Warp shuffle reduction
//   Stage 29   : Insert workgroup barriers
//   Stage 30   : Host-side memref → GPU lowering
//   Stage 31   : Sink wide-vector constants
//   Stage 32   : Pre-outlining signature synchronization
//   Stage 33   : Kernel outlining
//   Stage 34   : Kernel signature specialization
//   Stage 35   : Device-side hardware mapping (inside gpu.GPUModuleOp)
//                  - GpuHardwareMappingPass (shield + fold + prepare MMA)
//                  - ConvertVectorToGPU (vector.contract → nvgpu.mma.sync)
//   Stage 36   : Shared memory alloc → memref.global
//   Stage 37   : NVVM target attachment
//   Stage 38   : Full CUDA/NVVM LLVM lowering (inside gpu.GPUModuleOp)
//   Stage 39   : PTX binary compilation
//   Stage 40   : Host-side final lowering
//
// Key ordering invariants:
//   CastTypeToFitMMA BEFORE GenericVectorization BEFORE UnrollToIntrinsics
//   LowerPackOps BEFORE GenericVectorization
//   SubsetHoisting BEFORE GenericVectorization
//   Promotion BEFORE K-tiling
//   VectorToSCF BEFORE ConvertNVGPUToNVVM (index-domain boundary)
//   SinkVectorConstants immediately before outlining (no canonicalize after)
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
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorDistribution.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Vector/Transforms/Passes.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Conversion/BufferizationToMemRef/BufferizationToMemRef.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "Compiler/Translation/NovaToTosa/NovaToTosa.h"
#include "Compiler/Translation/NovaToGpu/NovaToGpu.h"
#include "Compiler/Translation/NovaToArith/NovaToArith.h"
#include "Compiler/Translation/NovaToLinalg/NovaToLinalg.h"
#include "mlir/Conversion/TosaToLinalg/TosaToLinalg.h"
#include "mlir/Conversion/TosaToArith/TosaToArith.h"
#include "mlir/Conversion/TosaToSCF/TosaToSCF.h"
#include "mlir/Conversion/TosaToTensor/TosaToTensor.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/NVGPUToNVVM/NVGPUToNVVM.h"
#include "mlir/Conversion/GPUCommon/GPUCommonPass.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Conversion/VectorToGPU/VectorToGPU.h"
#include "mlir/Dialect/NVGPU/IR/NVGPUDialect.h"
// VectorToSCF: used for HOST-SIDE scalarization (rank-0 target) and for
// remaining non-MMA transfers inside gpu.module BEFORE ConvertNVGPUToNVVM.
// Do NOT use inside gpu.module for MMA-path transfers — it explodes vector
// transfers into scf.for loops, creating massive IR and slow compile times.
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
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

namespace mlir::nova {

//===----------------------------------------------------------------------===//
// Helper pass builders (used by addNovaGPUOptimizedPipeline)
//===----------------------------------------------------------------------===//

/// addNovaGPUHardwareLoweringPasses — hardware-specific lowering on MemRefs.
/// Applied to both func.func (host debug path) and gpu.GPUFuncOp (device path).
/// NOTE: This builder is kept for reference / legacy use. The main pipeline
/// uses GpuHardwareMappingPass inside gpu.GPUModuleOp instead.
void addNovaGPUHardwareLoweringPasses(OpPassManager &pm) {
  auto &funcPm = pm.nest<func::FuncOp>();
  funcPm.addPass(createNovaGPUPackToIntrinsicsPass());
  funcPm.addPass(createNovaGPUOptimizeVectorTransferPass());
  funcPm.addPass(createNovaGPUHoistVectorExtractInsertSlicePass());
  funcPm.addPass(createNovaGPUDropVectorUnitDimsPass());
  funcPm.addPass(createNovaGPUUnrollToIntrinsicsPass());
  funcPm.addPass(createNovaGPUVectorDistributePass());
  funcPm.addPass(createCanonicalizerPass());
  funcPm.addPass(createCSEPass());

  auto &gpuFuncPm = pm.nest<gpu::GPUFuncOp>();
  gpuFuncPm.addPass(createNovaGPUPackToIntrinsicsPass());
  gpuFuncPm.addPass(createNovaGPUOptimizeVectorTransferPass());
  gpuFuncPm.addPass(createNovaGPUHoistVectorExtractInsertSlicePass());
  gpuFuncPm.addPass(createNovaGPUDropVectorUnitDimsPass());
  gpuFuncPm.addPass(createNovaGPUUnrollToIntrinsicsPass());
  gpuFuncPm.addPass(createNovaGPUVectorDistributePass());
  gpuFuncPm.addPass(createCanonicalizerPass());
  gpuFuncPm.addPass(createCSEPass());
}

/// addNovaGPUTensorCoreVectorizationPasses — legacy MMA vectorization path.
/// Kept for reference. The main pipeline uses the rearranged inline sequence.
void addNovaGPUTensorCoreVectorizationPasses(OpPassManager &pm) {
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
  pm.addNestedPass<func::FuncOp>(createNovaGPUGenericVectorizationPass());
  pm.addNestedPass<func::FuncOp>(createNovaGPUCastTypeToFitMMAPass());
  pm.addNestedPass<func::FuncOp>(createNovaGPUOptimizeVectorTransferPass());
  pm.addNestedPass<func::FuncOp>(createNovaGPUHoistVectorExtractInsertSlicePass());
  pm.addNestedPass<func::FuncOp>(createNovaGPUDropVectorUnitDimsPass());
  pm.addNestedPass<func::FuncOp>(createNovaGPUUnrollToIntrinsicsPass());
  pm.addNestedPass<func::FuncOp>(createNovaGPUVectorDistributePass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
}

//===----------------------------------------------------------------------===//
// Stage 0 helper: InlineHostConstantsPass
//
// Runs on the host-side top-level function at the very start of the pipeline.
// Pre-folds arith.divui/remui whose operands are already constants so that
// the grid/block launch math never reaches hardware legalizers.
//===----------------------------------------------------------------------===//
struct InlineHostConstantsPass
    : public PassWrapper<InlineHostConstantsPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InlineHostConstantsPass)

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    MLIRContext *ctx = &getContext();
    OpBuilder builder(func.getContext());

    for (auto arg : func.getArguments()) {
      auto tensorType = llvm::dyn_cast<RankedTensorType>(arg.getType());
      if (!tensorType) continue;

      // Blanket-fold all constant arith.divui before any legalizer scans.
      func.walk([&](arith::DivUIOp divOp) {
        Value lhs = divOp.getLhs();
        Value rhs = divOp.getRhs();
        IntegerAttr lAttr, rAttr;
        if (matchPattern(lhs, m_Constant(&lAttr)) &&
            matchPattern(rhs, m_Constant(&rAttr))) {
          uint64_t lVal = lAttr.getInt();
          uint64_t rVal = rAttr.getInt();
          if (rVal != 0) {
            OpBuilder b(divOp);
            auto res = b.create<arith::ConstantIndexOp>(divOp.getLoc(),
                                                        lVal / rVal);
            divOp.replaceAllUsesWith(res.getResult());
            divOp.erase();
          }
        }
      });

      for (int64_t i = 0; i < tensorType.getRank(); ++i) {
        if (tensorType.isDynamicDim(i)) continue;
        // Dimension value available for future use.
        (void)tensorType.getDimSize(i);
      }
    }

    func.walk([&](Operation *op) {
      if (!isa<arith::DivUIOp, arith::RemUIOp>(op)) return;
      Value divisor = op->getOperand(1);
      if (llvm::dyn_cast<BlockArgument>(divisor)) {
        // Placeholder: aggressive canonicalization handles this case.
      }
    });
  }
  StringRef getArgument() const override {
    return "nova-inline-host-constants";
  }
};

//===----------------------------------------------------------------------===//
// Stage 34 helper: InlineConstantKernelArgsPass
//
// Post-outlining kernel signature specialization. Identifies kernel arguments
// that are always the same constant across all launch sites, inlines them into
// the kernel body, and removes them from the signature. Also folds any
// arith.divui/remui that become constant after inlining, preventing hardware
// legalizer failures from dynamic division ops inside gpu.func kernels.
//===----------------------------------------------------------------------===//
struct InlineConstantKernelArgsPass
    : public PassWrapper<InlineConstantKernelArgsPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InlineConstantKernelArgsPass)

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();

    // Step 1: Collect all launch sites to identify common constant arguments.
    llvm::StringMap<llvm::DenseMap<unsigned, TypedAttr>> kernelToConstants;
    llvm::StringMap<llvm::DenseSet<unsigned>> invalidatedArgs;

    module.walk([&](gpu::LaunchFuncOp launchOp) {
      StringRef kernelName = launchOp.getKernelName().getValue();
      auto &constMap = kernelToConstants[kernelName];
      auto &invalidSet = invalidatedArgs[kernelName];

      for (unsigned i = 0, e = launchOp.getNumKernelOperands(); i < e; ++i) {
        if (invalidSet.count(i)) continue;
        Value op = launchOp.getKernelOperand(i);
        TypedAttr c = nullptr;

        // Trace through index casts to find the underlying constant.
        while (op) {
          if (auto cOp = op.getDefiningOp<arith::ConstantOp>()) {
            c = cOp.getValue(); break;
          }
          if (auto iCast = op.getDefiningOp<arith::IndexCastOp>()) {
            op = iCast.getIn(); continue;
          }
          break;
        }
        if (!c) {
          invalidSet.insert(i); constMap.erase(i); continue;
        }
        if (constMap.count(i)) {
          if (constMap[i] != c) { invalidSet.insert(i); constMap.erase(i); }
        } else {
          constMap[i] = c;
        }
      }
    });

    // Step 2: Specialize each kernel found in the module.
    module.walk([&](gpu::GPUModuleOp gpuMod) {
      gpuMod.walk([&](gpu::GPUFuncOp kernel) {
        StringRef kernelName = kernel.getName();
        if (!kernelToConstants.count(kernelName)) return;
        auto &constMap = kernelToConstants[kernelName];
        if (constMap.empty()) return;

        // 2a. Blanket-fold constant divui/remui in the kernel before
        //     the hardware mapper runs.
        kernel.walk([&](Operation *op) {
          if (auto divOp = llvm::dyn_cast<arith::DivUIOp>(op)) {
            Value lhs = divOp.getLhs(), rhs = divOp.getRhs();
            IntegerAttr lAttr, rAttr;
            if (matchPattern(lhs, m_Constant(&lAttr)) &&
                matchPattern(rhs, m_Constant(&rAttr))) {
              OpBuilder b(divOp);
              auto res = b.create<arith::ConstantIndexOp>(
                  divOp.getLoc(), lAttr.getInt() / rAttr.getInt());
              divOp.replaceAllUsesWith(res.getResult());
              divOp.erase();
            }
          } else if (auto remOp = llvm::dyn_cast<arith::RemUIOp>(op)) {
            Value lhs = remOp.getLhs(), rhs = remOp.getRhs();
            IntegerAttr lAttr, rAttr;
            if (matchPattern(lhs, m_Constant(&lAttr)) &&
                matchPattern(rhs, m_Constant(&rAttr))) {
              OpBuilder b(remOp);
              auto res = b.create<arith::ConstantIndexOp>(
                  remOp.getLoc(), lAttr.getInt() % rAttr.getInt());
              remOp.replaceAllUsesWith(res.getResult());
              remOp.erase();
            }
          }
        });

        // 2b. Identify arguments to specialize.
        llvm::SmallVector<unsigned> argsToErase;
        for (auto &pair : constMap) argsToErase.push_back(pair.first);
        llvm::sort(argsToErase, std::greater<unsigned>());

        Block &entryBlock = kernel.getBlocks().front();
        OpBuilder builder(&entryBlock, entryBlock.begin());

        // 2c. In-kernel dimension propagation: resolve memref.dim on static shapes.
        kernel.walk([&](memref::DimOp dimOp) {
          if (auto bArg = llvm::dyn_cast<BlockArgument>(dimOp.getSource())) {
            if (bArg.getOwner() == &entryBlock) {
              auto memrefType =
                  llvm::dyn_cast<MemRefType>(bArg.getType());
              if (!memrefType) return;
              std::optional<int64_t> constantLoc = dimOp.getConstantIndex();
              if (constantLoc.has_value()) {
                int64_t i = constantLoc.value();
                if (!memrefType.isDynamicDim(i)) {
                  int64_t dimVal = memrefType.getDimSize(i);
                  OpBuilder local(dimOp);
                  auto literal = local.create<arith::ConstantIndexOp>(
                      dimOp.getLoc(), dimVal);
                  dimOp.replaceAllUsesWith(literal.getResult());
                  dimOp.erase();
                }
              }
            }
          }
        });

        // 2d. Scalar argument inlining.
        for (unsigned argIdx : argsToErase) {
          TypedAttr val = constMap[argIdx];
          BlockArgument oldArg = kernel.getArgument(argIdx);
          auto newConst = builder.create<arith::ConstantOp>(kernel.getLoc(), val);
          for (auto &use : llvm::make_early_inc_range(oldArg.getUses())) {
            Operation *user = use.getOwner();
            if (isa<arith::DivUIOp, arith::RemUIOp>(user)) {
              OpBuilder local(user);
              auto localC = local.create<arith::ConstantOp>(user->getLoc(), val);
              user->setOperand(use.getOperandNumber(), localC);
            } else {
              use.set(newConst);
            }
          }
        }

        // 2e. Erase specialized arguments from the signature.
        llvm::BitVector erasedIndices(kernel.getNumArguments());
        for (unsigned idx : argsToErase) erasedIndices.set(idx);
        kernel.eraseArguments(erasedIndices);

        // 2f. Apply greedy folding immediately after replacement.
        if (failed(applyPatternsAndFoldGreedily(
                kernel,
                FrozenRewritePatternSet(RewritePatternSet(ctx)))))
          return signalPassFailure();

        // Step 3: Synchronize all launch sites and rename kernel.
        std::string newKernelName = (kernelName + "_specialized_v22").str();

        module.walk([&](gpu::LaunchFuncOp launchOp) {
          if (launchOp.getKernelName().getValue() != kernelName) return;
          llvm::SmallVector<Value> newOperands;
          for (unsigned i = 0, e = launchOp.getNumKernelOperands(); i < e; ++i)
            if (!erasedIndices.test(i))
              newOperands.push_back(launchOp.getKernelOperand(i));
          OpBuilder b(launchOp);
          gpu::KernelDim3 grid = {launchOp.getGridSizeX(),
                                  launchOp.getGridSizeY(),
                                  launchOp.getGridSizeZ()};
          gpu::KernelDim3 block = {launchOp.getBlockSizeX(),
                                   launchOp.getBlockSizeY(),
                                   launchOp.getBlockSizeZ()};
          auto newLaunch = b.create<gpu::LaunchFuncOp>(
              launchOp.getLoc(), kernel, grid, block,
              launchOp.getDynamicSharedMemorySize(), newOperands);
          newLaunch->setAttr(
              newLaunch.getKernelAttrName(),
              SymbolRefAttr::get(
                  ctx, launchOp.getKernelModuleName(),
                  {FlatSymbolRefAttr::get(ctx, newKernelName)}));
          launchOp.replaceAllUsesWith(newLaunch);
          launchOp.erase();
        });

        kernel.setName(newKernelName);
        llvm::errs() << "Nova [EXCISED]: Specialized and renamed "
                     << kernelName << " to " << newKernelName << "\n";
      });
    });

    // Step 4: Purge unspecialized zombie kernels.
    module.walk([&](gpu::GPUModuleOp gpuMod) {
      llvm::SmallVector<gpu::GPUFuncOp> zombies;
      gpuMod.walk([&](gpu::GPUFuncOp kernel) {
        if (!kernel.getName().ends_with("_specialized_v22"))
          zombies.push_back(kernel);
      });
      for (auto z : zombies) z.erase();
    });
  }

  StringRef getArgument() const override {
    return "nova-specialize-kernel-signatures";
  }
};

//===----------------------------------------------------------------------===//
// addNovaGPUBufferizePasses
//
// GPU-aware bufferization helper, mirroring IREE's addGPUBufferizePasses().
//
//   1. NovaEliminateEmptyTensorsPass    — reuse existing dest tensors
//   2. EmptyTensorToAllocTensorPass     — tensor.empty → alloc_tensor
//   3. NovaGPUInferMemorySpacePass      — tag workgroup vs private
//   4. NovaGPUComprehensiveBufferizePass — OneShotBufferize with GPU
//      alloc/copy functions (emits linalg.copy not memref.copy — avoids
//      strided layout issues when lowering to NVVM)
//   5. Post-bufferization cleanup
//
// NOTE: BufferLoopHoistingPass is DISABLED — it incorrectly hoists allocs
// out of parallel scf.forall loops, collapsing N per-thread buffers into
// one shared buffer and creating race conditions.
// TODO: Implement a custom hoisting pass that only hoists from scf.for.
//===----------------------------------------------------------------------===//
void addNovaGPUBufferizePasses(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(createNovaEliminateEmptyTensorsPass());
  pm.addNestedPass<func::FuncOp>(
      bufferization::createEmptyTensorToAllocTensorPass());

  // DEBUG: dump alloc_tensor patterns before InferMemorySpace.
  struct PreInferDumpPass
      : public PassWrapper<PreInferDumpPass, OperationPass<mlir::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PreInferDumpPass)
    void runOnOperation() override {
      std::error_code ec;
      llvm::raw_fd_ostream dest("pre_infer_ir.mlir", ec,
                                llvm::sys::fs::OpenFlags(0));
      if (!ec) { getOperation().print(dest); dest.flush(); }
    }
  };
  pm.addPass(std::make_unique<PreInferDumpPass>());

  pm.addNestedPass<func::FuncOp>(createNovaGPUInferMemorySpacePass());
  pm.addNestedPass<func::FuncOp>(
      memref::createResolveShapedTypeResultDimsPass());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());

  // GPU-aware comprehensive bufferize (module-level).
  pm.addPass(createNovaGPUComprehensiveBufferizePass());

  // Post-bufferization cleanup.
  pm.addNestedPass<func::FuncOp>(
      memref::createResolveShapedTypeResultDimsPass());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addNestedPass<func::FuncOp>(createCSEPass());

  // BufferLoopHoistingPass intentionally disabled — see header comment.

  // Insert memref.dealloc for all memref.alloc ops.
  bufferization::BufferDeallocationPipelineOptions deallocOpts;
  bufferization::buildBufferDeallocationPipeline(pm, deallocOpts);
}

//===----------------------------------------------------------------------===//
// addNovaGPUOptimizedPipeline — Main entry point
//===----------------------------------------------------------------------===//
void addNovaGPUOptimizedPipeline(OpPassManager &pm, StringRef cudaArch) {

  StringRef arch = cudaArch.empty() ? "sm_86" : cudaArch;

  // =========================================================================
  // STAGE 0: Host Constant Propagation
  //
  // Pre-folds arith.divui/remui that are already constant at the source.
  // Prevents grid/block launch math from triggering hardware legalizers.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(std::make_unique<InlineHostConstantsPass>());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 1: Frontend Dialect Lowering  (Nova → Arith / Tosa / Linalg)
  //
  // Strip #nova.device encoding first — conversion passes use
  // applyPartialConversion with no TypeConverter and cannot materialize
  // device-encoded types. RemDevAttrPass rewrites result types in-place.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createRemDevAttrPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createNovaToArithLoweringPass());
  pm.addPass(createNovaToTosaLoweringPass());
  pm.addNestedPass<func::FuncOp>(createNovaElementwiseToLinalgPass());
  pm.addNestedPass<func::FuncOp>(createNovaToLinalgPass());
  pm.addNestedPass<func::FuncOp>(tosa::createTosaToLinalgNamed());
  pm.addNestedPass<func::FuncOp>(tosa::createTosaToLinalg());
  pm.addNestedPass<func::FuncOp>(createTosaToArithPass());
  pm.addNestedPass<func::FuncOp>(createTosaToTensorPass());
  pm.addNestedPass<func::FuncOp>(createTosaToSCFPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 2: Pre-Tiling Fusion  (Step -1)
  //
  // Fuse elementwise chains into single linalg.generic BEFORE tiling stamps
  // per-op configs. Pass order matters:
  //   1. FuseReductionIntoProducer — fuses parallel producer into reduction
  //      consumer when memory threshold is exceeded.
  //   2. ElementwiseOpFusion       — fuses exp→log chains etc.
  //   3. CheckInsParallelFuse      — validates parallel fusion candidates.
  //   4. MultiConsumerFusion       — fuses ops with multiple consumers.
  //   5. HorizontalFusion          — fuses independent ops with same
  //      iteration space into one linalg.generic.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaFuseReductionIntoProducerPass());
  pm.addNestedPass<func::FuncOp>(createNovaElementwiseOpFusionPass());
  pm.addNestedPass<func::FuncOp>(createNovaCheckInsParallelFuse());
  pm.addNestedPass<func::FuncOp>(createNovaMultiConsumerFusion());
  pm.addNestedPass<func::FuncOp>(createNovaLinalgHorizontalFusionPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 3: Unit-Extent Dim Folding  (Step -0.5)
  //
  // Softmax keepdims reductions produce rank-mismatched ops that block fusion.
  // Fold BEFORE tiling — do NOT repeat after tiling because it breaks batch
  // matmul by independently folding unit dims inside scf.if branches,
  // creating type mismatches between static-padded and dynamic-sliced paths.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createLinalgFoldUnitExtentDimsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 4: Select Lowering Strategy  (Step 0)
  //
  // Stamps lowering_config on every matmul/reduction op with:
  //   - workgroup/thread/subgroup/reduction tile sizes
  //   - mma_kind (5 = MMA_SYNC for sm_80+, 0 = SIMT fallback)
  //   - promoted_operands list
  //   - padding sizes
  // Uses NovaKernelConfig (Doc3) with Fix6 fused-op smem awareness.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUSelectLoweringStrategyPass(arch));
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 5: Tile and Distribute to Workgroups  (Step 1)
  //
  // Creates scf.forall {block} loops per workgroup, consuming workgroup
  // tile sizes from lowering_config.
  // ConfigTrackingCanonicalize preserves lowering_config on replacement ops
  // so every subsequent tiling level can still read it.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaTileAndDistributeToWorkgroupsPass());
  pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 6: Pad Operands  (Step 2)
  //
  // Reads padding list from lowering_config. Pads parallel dims to workgroup
  // tile and reduction dims to reduction tile size. Ensures static shapes for
  // shared memory allocation and correct K-dimension coverage.
  // Must run BEFORE promotion so promoted slices have static shapes.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUPadOperandsPass());
  pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 7: Promote Operands to Shared Memory  (Step 3)  [BEFORE K-TILING]
  //
  // Inserts alloc_tensor(workgroup) + copy + fusion_barrier on the FULL
  // workgroup slice. K-tiling (Stage 8) then slices these copies along K so
  // each K-iteration copies only [wgM × kStep] into shared memory.
  //
  // CRITICAL ORDER: Promotion MUST precede K-tiling. If done after, operand
  // shapes are already K-sliced and the full-workgroup promotion pattern
  // cannot match — resulting in per-iteration global→register loads instead
  // of global→shared→register, destroying tensor core pipeline efficiency.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUPromoteMatmulOperandsPass());
  pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 8: Tile Reduction (K) Dimension  (Step 4)  [AFTER PROMOTION]
  //
  // Creates the scf.for K-loop. The promoted copies from Stage 7 are
  // automatically tiled along K so each iteration loads only kStep-sized
  // data into shared memory.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUApplyTilingLevelReductionPass());
  pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 9: Tile Thread-Level M/N Dimensions  (Step 5)
  //
  // Distributes the workgroup tile across threads using thread tile sizes
  // from lowering_config. Creates per-thread register tiles.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUApplyTilingLevelThreadPass());
  pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
  pm.addPass(createCSEPass());

  // NOTE: Subgroup tiling (warp-level) is disabled — not yet tuned for all
  // shapes. Re-enable when subgroup config is stable:
  //   pm.addNestedPass<func::FuncOp>(createNovaGPUApplyTilingLevelSubgroupPass());
  //   pm.addNestedPass<func::FuncOp>(createNovaConfigTrackingCanonicalizerPass());
  //   pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 10: Normalize Loop Bounds  (Step 6)
  //
  // Normalizes all forall bounds to (lb=0, step=1).
  // MUST run BEFORE FuseAndHoist — FuseForalls requires isNormalized()
  // (step==1) to compute flat trip counts for fusion matching.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaNormalizeLoopBoundsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 11: Fuse and Hoist Parallel Loops  (Step 6.5)
  //
  // Merges copy foralls into matmul foralls now that bounds are normalized.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUFuseAndHoistParallelLoopsPass());

  // =========================================================================
  // STAGE 12: Greedily Distribute Orphaned Ops  (Step 6.6)
  //
  // Any parallel op NOT inside a thread-mapped forall after FuseAndHoist
  // gets distributed here. Prevents kernels launching with threads(1,1,1).
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(
      createNovaGPUGreedilyDistributeToThreadsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 13: Lower Barrier Regions  (Step 6.75)
  //
  // Lowers nova.barrier_region → two value_barrier ops.
  // FuseAndHoist generates barrier_region for dimension-mismatched forall
  // fusion. Must be lowered before bufferization.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPULowerBarrierRegionPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 14: Post-Tiling Elementwise Fusion  (Step 7.75)
  //
  // For sm_80+: skip GeneralizeNamedOps so linalg.matmul/batch_matmul
  // vectorize to vector.contract (required for the tensor core path).
  // linalg.vectorize on linalg.generic produces vector.multi_reduction
  // instead of vector.contract, which populatePrepareVectorToMMAPatterns
  // cannot match.
  //
  // For older targets: generalize first so everything goes through the
  // generic vectorization path.
  //
  // NOTE: A second FoldUnitExtentDims is intentionally NOT added here.
  // It breaks batch matmul (3D+) by folding unit dims inside scf.if
  // branches independently, creating type mismatches.
  // =========================================================================
  if (arch.starts_with("sm_") && arch.substr(3).compare("80") >= 0) {
    pm.addPass(createLinalgElementwiseOpFusionPass());
  } else {
    pm.addPass(createLinalgGeneralizeNamedOpsPass());
    pm.addPass(createLinalgElementwiseOpFusionPass());
  }
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 15: Cast Types to Fit MMA  [BEFORE Vectorization — CRITICAL FIX]
  //
  // FIX: Was previously placed AFTER UnrollToIntrinsics (wrong).
  //
  // Must run BEFORE GenericVectorization so the linalg ops have correct
  // element types (e.g. f32 → tf32) when vectorized to vector.contract.
  // UnrollToIntrinsics reads mma_kind from lowering_config and selects the
  // MMA instruction based on element types — if types are wrong at unroll
  // time, it picks the wrong intrinsic or silently falls back to SIMT.
  //
  // Correct order: CastTypeToFitMMA → Vectorize → UnrollToIntrinsics
  // Wrong order:   Vectorize → UnrollToIntrinsics → CastTypeToFitMMA ❌
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUCastTypeToFitMMAPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 16: Lower Pack Ops  [BEFORE Vectorization — CRITICAL FIX]
  //
  // FIX: Was previously placed after UnrollToIntrinsics (wrong).
  //
  // Pack ops define the tiled layout that GenericVectorization expects.
  // Lowering them before vectorization ensures the vectorizer sees the
  // correct tile shapes and produces properly shaped vector.contract ops.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPULowerPackOpsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 17: Pre-Vectorization Subset Hoisting  [BEFORE Vectorization — FIX]
  //
  // FIX: Was previously placed AFTER GenericVectorization (wrong).
  //
  // Hoisting before vectorization gives the vectorizer cleaner IR:
  // loop-invariant subsets are already extracted, so it sees direct tensor
  // reads instead of loop-carried slice chains. Mirrors IREE's placement of
  // IREELoopInvariantCodeMotionPass before addGPUVectorizationPasses.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUSubsetHoistingPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 18: Vectorization  [CORE TENSOR-LEVEL VECTORIZATION]
  //
  //   1. GenericVectorization:
  //      - linalg.matmul / batch_matmul → vector.contract (named ops)
  //      - linalg.generic → vector.multi_reduction / vector.transfer
  //      Types must be correct before this (handled by Stage 15).
  //
  //   2. OptimizeVectorTransfer:
  //      Folds redundant transfer_read/write pairs and improves memory
  //      access patterns before unrolling.
  //
  //   3. HoistVectorExtractInsertSlice:
  //      Hoists extract/insert out of loops to expose contiguous vector
  //      accesses for UnrollToIntrinsics.
  //
  //   4. DropVectorUnitDims:
  //      Removes unit dimensions from vector types
  //      (e.g. vector<1x16xf32> → vector<16xf32>) to simplify MMA matching.
  //
  // IMPORTANT: Do NOT add VectorDistributePass here. The unrolled
  // vector.contract ops must survive through bufferization and outlining
  // intact. VectorDistributePass would lower contracts to vector.fma chains
  // BEFORE they reach the tensor-core path in GpuHardwareMappingPass.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUGenericVectorizationPass());
  pm.addNestedPass<func::FuncOp>(createNovaGPUOptimizeVectorTransferPass());
  pm.addNestedPass<func::FuncOp>(
      createNovaGPUHoistVectorExtractInsertSlicePass());
  pm.addNestedPass<func::FuncOp>(createNovaGPUDropVectorUnitDimsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 19: Unroll to MMA Intrinsic Shapes  [AFTER Type Cast — CRITICAL FIX]
  //
  // Reads mma_kind from lowering_config and unrolls vector.contract ops to
  // match the exact MMA instruction tile shape:
  //   MMA_SYNC_TF32_16x8x8  → 16×8×8 vector.contract fragments
  //   MMA_SYNC_F16_16x8x16  → 16×8×16 vector.contract fragments
  //
  // Each fragment corresponds to one future nvgpu.mma.sync call.
  // The extract_strided_slice ops produced here are folded into
  // transfer_reads by FoldExtractStridedSliceFromTransferRead inside
  // GpuHardwareMappingPass (post-outlining, Stage 35).
  //
  // IMPORTANT: Types MUST be correct before this runs (Stage 15).
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUUnrollToIntrinsicsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 20: Generalize Remaining Named Ops  (sm_80+ only, post-vectorize)
  //
  // For sm_80+: named contraction ops are already gone (vectorized in
  // Stage 18). Generalize any remaining named non-contraction linalg ops
  // so bufferization handles them uniformly.
  //
  // For pre-sm_80: already generalized in Stage 14.
  // =========================================================================
  if (arch.starts_with("sm_") && arch.substr(3).compare("80") >= 0) {
    pm.addPass(createLinalgGeneralizeNamedOpsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
  }

  // =========================================================================
  // STAGE 21: Host-Side Vector Scalarization  [BEFORE Bufferization]
  //
  // Lower all HOST-side vector operations to SCF/standard dialect BEFORE
  // bufferization. This prevents host-side arith.divui (grid/block tiling
  // math) from triggering the hardware-native vector-to-gpu legalizer.
  // Only device-side gpu.func kernels should see MMA-mapping.
  //
  // targetRank=0 scalarizes all host-side vectors. This is safe because
  // we target only func.func (host). Device-side vector.contract ops survive
  // and are lowered by GpuHardwareMappingPass post-outlining.
  // =========================================================================
  {
    auto &funcPm = pm.nest<func::FuncOp>();
    VectorTransferToSCFOptions opts;
    opts.setTargetRank(0);
    funcPm.addPass(createConvertVectorToSCFPass(opts));
    funcPm.addPass(createCanonicalizerPass());
    funcPm.addPass(createCSEPass());
  }

  // =========================================================================
  // STAGE 22: GPU-Aware Bufferization  (Step 8)  [Tensor → Memref]
  //
  // See addNovaGPUBufferizePasses header for full sequence.
  // Uses linalg.copy (not memref.copy) for shared memory copies to avoid
  // strided layout issues when lowering to NVVM.
  // =========================================================================
  addNovaGPUBufferizePasses(pm);
  pm.addNestedPass<func::FuncOp>(createConvertBufferizationToMemRefPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 23: Vectorize Shared Memory Copies  (Step 8.1)
  //
  // Must run AFTER bufferization (memrefs must exist).
  // Vectorizes linalg.copy ops on shared memory buffers to produce wide
  // vector loads targeting 128-bit LDS.128 instructions on sm_80+.
  // These copies are NOT unrolled to MMA shapes — they target coalesced
  // load bandwidth, not compute.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUVectorizeMemrefCopyPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 24: Post-Bufferization Normalization  (Step 8.5)
  //
  // Remove degenerate single-iteration foralls (bounds 1,1) that may remain
  // after bufferization from padding small tensors to tile size. Block-mapped
  // degenerate foralls inside thread-mapped contexts cause failures.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaNormalizeLoopBoundsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 25: Post-Bufferization Buffer Optimizations
  //
  //   FillCopyForwarding:
  //     Eliminates redundant fill+copy pairs where the fill value is
  //     immediately overwritten by a copy. Reduces unnecessary writes to
  //     shared memory.
  //
  //   CoalesceWorkgroupBuffers:
  //     Merges multiple small shared memory allocations into fewer larger
  //     ones. Reduces barrier count and improves smem layout.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUFillCopyForwardingPass());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  pm.addNestedPass<func::FuncOp>(createNovaGPUCoalesceWorkgroupBuffersPass());
  pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  pm.addNestedPass<func::FuncOp>(createNovaNormalizeLoopBoundsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 26: scf.forall → gpu.launch  (Step 9)
  //
  // Computes block dims from actual thread-mapped forall iteration bounds.
  // Avoids the hardcoded block_dims = [32,32,1] from the old transform script.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUMapForallToGPUPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 27: Lower Remaining Linalg → SCF Loops  (Step 10)
  //
  // Any linalg ops not vectorized (e.g. scalar reductions, small ops below
  // vectorization threshold) are lowered to scf.for loops here.
  // =========================================================================
  pm.addPass(createConvertLinalgToLoopsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  pm.addNestedPass<func::FuncOp>(createNovaRepositionStorePass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 28: Warp Shuffle Reduction
  //
  // Replaces double-atomic reduction patterns (which over-count by N×) with
  // register-based warp shuffle + thread-0 write. More correct and avoids
  // atomic serialization overhead for reduction outputs.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaWarpShuffleReductionPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  pm.addNestedPass<func::FuncOp>(createNovaNormalizeLoopBoundsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 29: Insert Workgroup Barriers  (Step 11)
  //
  // Inserts gpu.barrier at workgroup memory write→read transitions.
  // Must run AFTER linalg-to-loops (scalar store/load ops are visible),
  // AFTER forall→gpu.launch, and AFTER bufferization.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUInsertWorkgroupBarriersPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 30: Host-Side Memref → GPU Lowering  (Step 12)
  // =========================================================================
  pm.addPass(createConvertMemRefToGpuPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 31: Sink Wide-Vector Constants  (Step 12.4)
  //
  // MMA accumulator vectorization produces ub.poison : vector<64xf32> at
  // function scope. GpuKernelOutliningPass would outline this as a kernel
  // parameter — NVPTX cannot lower vectors >128 bits as parameters.
  //
  // IMPORTANT: No canonicalizer immediately after this pass. Canonicalize
  // would re-hoist ub.poison back to function scope, undoing the sink.
  // =========================================================================
  pm.addNestedPass<func::FuncOp>(createNovaGPUSinkVectorConstantsPass());
  // ^^^ NO createCanonicalizerPass() here — would undo the sink.

  // DEBUG: dump IR immediately before kernel outlining.
  struct PreOutlineDumpPass
      : public PassWrapper<PreOutlineDumpPass, OperationPass<mlir::ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PreOutlineDumpPass)
    void runOnOperation() override {
      std::error_code ec;
      llvm::raw_fd_ostream dest("pre_outline_ir.mlir", ec,
                                llvm::sys::fs::OpenFlags(0));
      if (!ec) { getOperation().print(dest); dest.flush(); }
    }
  };
  pm.addPass(std::make_unique<PreOutlineDumpPass>());

  // =========================================================================
  // STAGE 32: Pre-Outlining Signature Synchronization  (Step 12.5)
  //
  // Expand strided metadata and sink index computations BEFORE outlining
  // so gpu.launch call and resulting gpu.func kernel have identical
  // signatures. Must run after SinkVectorConstants (Stage 31).
  // =========================================================================
  pm.addPass(createNovaGPULowerMemorySpacePass());
  pm.addPass(memref::createExpandStridedMetadataPass());
  pm.addPass(createGpuLaunchSinkIndexComputationsPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 33: Kernel Outlining  (Step 12.6)
  //
  // Outlines gpu.launch bodies into gpu.module kernels.
  // After this, device code is isolated inside gpu.GPUModuleOp.
  // =========================================================================
  pm.addPass(createGpuKernelOutliningPass());
  pm.addPass(createRenameGpuKernelsPass());

  // =========================================================================
  // STAGE 34: Kernel Signature Specialization
  //
  // Inlines constant launch arguments into the kernel body and removes them
  // from the signature. Folds resulting constant divui/remui to prevent
  // hardware legalizer failures. Renames kernels to _specialized_v22 and
  // purges zombie (unspecialized) kernels.
  // =========================================================================
  pm.addPass(std::make_unique<InlineConstantKernelArgsPass>());
  pm.addPass(createSymbolDCEPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 35: Device-Side Hardware Mapping  (inside gpu.GPUModuleOp)
  //
  // ALL hardware-native mapping is isolated inside the gpu.module to prevent
  // host-side preparational math from triggering MMA legalizers.
  //
  //   35a. GpuHardwareMappingPass (per gpu.GPUFuncOp):
  //
  //        Step 1 — Surgical shielding:
  //          Converts non-indexing arith.divui/remui to affine.apply.
  //          Naked divisions crash the legalizer; divisions used as
  //          vector.transfer indices must be kept as-is for MMA emission.
  //
  //        Step 2 — FoldExtractStridedSliceFromTransferRead:
  //          Folds extract_strided_slice(transfer_read) → narrowed
  //          transfer_read. Required because populatePrepareVectorToMMAPatterns
  //          refuses to match vector.contract whose LHS comes from
  //          extract_strided_slice (see VectorToGPU.cpp line ~260).
  //          UnrollToIntrinsics (Stage 19, pre-outlining) produces these
  //          slices; this fold recovers the direct transfer_read form.
  //
  //        Step 3 — populatePrepareVectorToMMAPatterns(useNvGpu=true):
  //          Transforms transfer_read/write ops into nvgpu fragment load/store
  //          form for m16n8k8 (TF32) and m16n8k16 (F16) MMA shapes.
  //
  //   35b. createConvertVectorToGPUPass(useNvGpu=true):
  //          vector.contract → nvgpu.mma.sync
  //          Must run AFTER GpuHardwareMappingPass (prepare patterns applied)
  //          and BEFORE ConvertNVGPUToNVVM (Stage 38g).
  // =========================================================================
  {
    auto &gpuPm = pm.nest<gpu::GPUModuleOp>();

    // 35a. GpuHardwareMappingPass.
    gpuPm.addNestedPass<gpu::GPUFuncOp>([&]() -> std::unique_ptr<Pass> {
      struct GpuHardwareMappingPass
          : public PassWrapper<GpuHardwareMappingPass,
                               OperationPass<gpu::GPUFuncOp>> {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GpuHardwareMappingPass)

        void runOnOperation() override {
          auto funcOp = getOperation();

          // Step 1: Surgical shielding — convert non-indexing divui/remui
          // to affine.apply before the hardware legalizer runs.
          funcOp.walk([&](Operation *op) {
            auto isIndexingMath = [](Value v) -> bool {
              for (auto &use : v.getUses()) {
                if (auto r =
                        dyn_cast<vector::TransferReadOp>(use.getOwner()))
                  for (auto idx : r.getIndices())
                    if (idx == v) return true;
                if (auto w =
                        dyn_cast<vector::TransferWriteOp>(use.getOwner()))
                  for (auto idx : w.getIndices())
                    if (idx == v) return true;
              }
              return false;
            };

            if (auto divOp = dyn_cast<arith::DivUIOp>(op)) {
              if (!isIndexingMath(divOp.getResult())) {
                OpBuilder b(divOp);
                auto map = AffineMap::get(
                    2, 0,
                    b.getAffineDimExpr(0).floorDiv(b.getAffineDimExpr(1)),
                    b.getContext());
                auto applyOp = b.create<affine::AffineApplyOp>(
                    divOp.getLoc(), map,
                    ValueRange{divOp.getLhs(), divOp.getRhs()});
                divOp.replaceAllUsesWith(applyOp.getResult());
                divOp.erase();
              }
            } else if (auto remOp = dyn_cast<arith::RemUIOp>(op)) {
              if (!isIndexingMath(remOp.getResult())) {
                OpBuilder b(remOp);
                auto map = AffineMap::get(
                    2, 0,
                    b.getAffineDimExpr(0) % b.getAffineDimExpr(1),
                    b.getContext());
                auto applyOp = b.create<affine::AffineApplyOp>(
                    remOp.getLoc(), map,
                    ValueRange{remOp.getLhs(), remOp.getRhs()});
                remOp.replaceAllUsesWith(applyOp.getResult());
                remOp.erase();
              }
            }
          });

          // Step 2: Fold extract_strided_slice(transfer_read) →
          // narrowed transfer_read so LHS reaches MMA patterns directly.
          {
            struct FoldExtractStridedSliceFromTransferRead
                : public OpRewritePattern<vector::ExtractStridedSliceOp> {
              using OpRewritePattern::OpRewritePattern;
              LogicalResult matchAndRewrite(
                  vector::ExtractStridedSliceOp extractOp,
                  PatternRewriter &rewriter) const override {
                auto extractType =
                    cast<VectorType>(extractOp.getType());
                if (extractType.getRank() != 2)
                  return failure();
                auto readOp =
                    extractOp.getVector()
                        .getDefiningOp<vector::TransferReadOp>();
                if (!readOp)
                  return failure();
                if (!isa<MemRefType>(readOp.getBase().getType()))
                  return failure();
                if (readOp.getMask() || readOp.hasOutOfBoundsDim())
                  return failure();
                auto strides =
                    extractOp.getStrides().getAsValueRange<IntegerAttr>();
                if (!llvm::all_of(
                        strides, [](const APInt &v) { return v.isOne(); }))
                  return failure();
                SmallVector<int64_t> offsets;
                for (auto attr :
                     extractOp.getOffsets().getAsValueRange<IntegerAttr>())
                  offsets.push_back(attr.getSExtValue());
                if ((int64_t)offsets.size() !=
                    (int64_t)readOp.getIndices().size())
                  return failure();
                Location loc = extractOp.getLoc();
                SmallVector<Value> newIndices =
                    llvm::to_vector(readOp.getIndices());
                for (size_t i = 0; i < offsets.size(); ++i) {
                  if (offsets[i] != 0) {
                    Value off = rewriter.create<arith::ConstantIndexOp>(
                        loc, offsets[i]);
                    newIndices[i] = rewriter.create<arith::AddIOp>(
                        loc, newIndices[i], off);
                  }
                }
                SmallVector<bool> inBounds(2, true);
                rewriter.replaceOpWithNewOp<vector::TransferReadOp>(
                    extractOp, extractType, readOp.getBase(), newIndices,
                    readOp.getPermutationMapAttr(), readOp.getPadding(),
                    /*mask=*/Value{},
                    rewriter.getBoolArrayAttr(inBounds));
                return success();
              }
            };
            RewritePatternSet foldPatterns(&getContext());
            foldPatterns.add<FoldExtractStridedSliceFromTransferRead>(
                &getContext());
            (void)applyPatternsAndFoldGreedily(funcOp,
                                               std::move(foldPatterns));
          }

          // Step 3: Prepare vector.transfer ops into nvgpu fragment form.
          // useNvGpu=true targets m16n8k8 (TF32) and m16n8k16 (F16).
          {
            RewritePatternSet patterns(&getContext());
            populatePrepareVectorToMMAPatterns(patterns, /*useNvGpu=*/true);
            if (failed(applyPatternsAndFoldGreedily(funcOp,
                                                    std::move(patterns))))
              return signalPassFailure();
          }
        }

        StringRef getArgument() const override {
          return "nova-gpu-hardware-mapping";
        }
      };
      return std::make_unique<GpuHardwareMappingPass>();
    }());

    // 35b. vector.contract → nvgpu.mma.sync.
    // Must run AFTER GpuHardwareMappingPass, BEFORE ConvertNVGPUToNVVM.
    gpuPm.addNestedPass<gpu::GPUFuncOp>(
        createConvertVectorToGPUPass(/*useNvGpu=*/true));

    // 35c. Fix missing tf32_enabled attribute on nvgpu.mma.sync ops with f32 inputs.
    //
    // VectorToGPU's convertContractOpToMmaSync creates nvgpu.mma.sync without
    // the tf32_enabled attribute even when the A-matrix element type is f32.
    // ConvertNVGPUToNVVMPass (NVGPUToNVVM.cpp, line ~347) explicitly guards:
    //   if (aType.getElementType().isF32() && !tf32Enabled) return failure();
    // A missing attribute causes silent pattern failure, leaving nvgpu.mma.sync
    // unconverted.  The downstream ConvertVectorToLLVMPass then partially lowers
    // the fragment operands to !llvm.array<> types, bridged to the still-present
    // nvgpu.mma.sync by unrealized_conversion_casts that the LLVM translator
    // cannot materialise → "LLVM Translation failed" error.
    //
    // Fix: walk every nvgpu.mma.sync in the gpu.func and set tf32_enabled when
    // the A operand is f32 and the attribute is absent.
    gpuPm.addNestedPass<gpu::GPUFuncOp>([&]() {
      struct FixMmaSyncTF32Pass
          : public PassWrapper<FixMmaSyncTF32Pass,
                               OperationPass<gpu::GPUFuncOp>> {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FixMmaSyncTF32Pass)
        void runOnOperation() override {
          getOperation().walk([](nvgpu::MmaSyncOp mmaSyncOp) {
            auto aType =
                dyn_cast<VectorType>(mmaSyncOp.getMatrixA().getType());
            if (aType && aType.getElementType().isF32() &&
                !mmaSyncOp.getTf32Enabled()) {
              mmaSyncOp.setTf32Enabled(true);
            }
          });
        }
        StringRef getArgument() const override {
          return "nova-fix-mma-sync-tf32";
        }
      };
      return std::make_unique<FixMmaSyncTF32Pass>();
    }());

    gpuPm.addPass(createCanonicalizerPass());
    gpuPm.addPass(createCSEPass());
  }

  pm.addPass(createSymbolDCEPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 36: Shared Memory Alloc → memref.global
  //
  // NovaGPULowerMemorySpacePass (Stage 32) converted
  // #gpu.address_space<workgroup> → integer AS 3.
  // ConvertSharedMemAllocsPass recognizes integer AS 3 and converts to
  // memref.global for correct GPU shared memory lowering.
  // =========================================================================
  {
    auto &gpuPm = pm.nest<gpu::GPUModuleOp>();
    gpuPm.addPass(createNovaConvertSharedMemAllocsPass());
    gpuPm.addPass(createSymbolDCEPass());
    gpuPm.addPass(createCanonicalizerPass());
    gpuPm.addPass(createCSEPass());
  }

  // =========================================================================
  // STAGE 37: NVVM Target Attachment
  // =========================================================================
  GpuNVVMAttachTargetOptions nvvmTargetOptions;
  nvvmTargetOptions.triple   = "nvptx64-nvidia-cuda";
  nvvmTargetOptions.chip     = arch.str();
  nvvmTargetOptions.features = "+ptx76";
  nvvmTargetOptions.optLevel = 3;
  nvvmTargetOptions.fastFlag = true;
  nvvmTargetOptions.ftzFlag  = true;
  pm.addPass(createGpuNVVMAttachTarget(nvvmTargetOptions));

  // =========================================================================
  // STAGE 38: Full CUDA/NVVM LLVM Lowering  (inside gpu.GPUModuleOp)
  //
  // Pass ordering is CRITICAL — must respect the index-type domain boundary.
  //
  //   [Index domain — all index-type ops must be lowered before NVGPU→NVVM]
  //
  //   38a. ExpandStridedMetadata + FoldMemRefAliasOps:
  //        Fold subviews into MMA load/store indices and strip 'offset: ?'
  //        from operand types before NVVM legalization.
  //
  //   38b. CastTypeToFitMMA (second pass):
  //        Fix any residual type mismatches introduced by outlining.
  //
  //   38c. PrepareVectorToGPUPass:
  //        Lower rank-1 vector.transfer ops for non-MMA paths.
  //        (MMA paths were already prepared in Stage 35a.)
  //
  //   38d. ConvertVectorToSCFPass:
  //        Lower remaining non-MMA vector.transfer → scf.for loops.
  //        nvgpu.mma.sync is NOT a vector.transfer — it survives untouched.
  //        MUST run BEFORE ConvertNVGPUToNVVM to stay in the index domain:
  //        after NVGPU→NVVM, some ops become i64 which VectorToSCF cannot
  //        use as loop bounds → unrealized_conversion_cast errors.
  //
  //   38e. LowerAffine: clean up affine index math.
  //   38f. SCFToControlFlow: scf.for → cf.br.
  //
  //   [NVVM domain — starts here, index-domain passes no longer safe]
  //
  //   38g. ConvertNVGPUToNVVM: nvgpu.mma.sync → nvvm.mma.sync.
  //
  //   38h. ConvertGpuOpsToNVVM: gpu.* → NVVM intrinsics (thread IDs,
  //        barriers, subgroup_mma_compute → wmma.* fallback path).
  //
  //   [LLVM domain]
  //   38i-n. Full LLVM type lowering.
  // =========================================================================
  {
    auto &gpuPm3 = pm.nest<gpu::GPUModuleOp>();

    // 38a. Strided metadata and alias folding.
    gpuPm3.addPass(memref::createExpandStridedMetadataPass());
    gpuPm3.addPass(memref::createFoldMemRefAliasOpsPass());

    // 38b. Residual type fixes post-outlining.
    gpuPm3.addPass(createNovaGPUCastTypeToFitMMAPass());

    // 38c. Final vector.transfer lowering for non-MMA paths (rank-1).
    gpuPm3.addNestedPass<gpu::GPUFuncOp>([&]() -> std::unique_ptr<Pass> {
        struct PrepareVectorToGPUPass
            : public PassWrapper<PrepareVectorToGPUPass,
                                 OperationPass<gpu::GPUFuncOp>> {
            MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepareVectorToGPUPass)
            void runOnOperation() override {
                RewritePatternSet patterns(&getContext());
                vector::populateVectorTransferLoweringPatterns(patterns, 1);
                if (failed(applyPatternsAndFoldGreedily(getOperation(),
                                                        std::move(patterns))))
                    signalPassFailure();
            }
            StringRef getArgument() const override {
                return "nova-prepare-vector-to-gpu";
            }
        };
        return std::make_unique<PrepareVectorToGPUPass>();
    }());

    gpuPm3.addPass(createCanonicalizerPass());
    gpuPm3.addPass(createCSEPass());

    // 38d. VectorToSCF — BEFORE ConvertNVGPUToNVVM (index domain).
    gpuPm3.addPass(createConvertVectorToSCFPass());

    // 38e-f. Index math cleanup.
    gpuPm3.addPass(createLowerAffinePass());
    gpuPm3.addPass(createSCFToControlFlowPass());

    // 38g. nvgpu.mma.sync → nvvm.mma.sync  [NVVM domain starts here].
    gpuPm3.addPass(createConvertNVGPUToNVVMPass());

    // 38h. gpu.* → NVVM intrinsics.
    ConvertGpuOpsToNVVMOpsOptions nvvmOpts;
    gpuPm3.addPass(createConvertGpuOpsToNVVMOps(nvvmOpts));

    // 38i. Arith → LLVM (safe at gpu.module scope).
    gpuPm3.addPass(createArithToLLVMConversionPass());

    // 38j-n. Function-level LLVM lowering — nested on gpu::GPUFuncOp
    //        to satisfy each pass's anchor restriction.
    {
        auto &funcPm = gpuPm3.nest<gpu::GPUFuncOp>();

        funcPm.addPass(createConvertControlFlowToLLVMPass());
        funcPm.addPass(createConvertVectorToLLVMPass());
        funcPm.addPass(createConvertMathToLLVMPass());
        funcPm.addPass(createUBToLLVMConversionPass());
        funcPm.addPass(createFinalizeMemRefToLLVMConversionPass());
        funcPm.addPass(createConvertFuncToLLVMPass());
        funcPm.addPass(createConvertIndexToLLVMPass());
        funcPm.addPass(createArithToLLVMConversionPass()); // mop up any arith the above introduced
    }

    // 38o. Cast reconciliation after all type lowering is done.
    gpuPm3.addPass(createReconcileUnrealizedCastsPass());
    gpuPm3.addPass(createReconcileUnrealizedCastsPass()); // second pass catches chains
}

  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // =========================================================================
  // STAGE 39: Compile PTX Binary
  // =========================================================================
  GpuModuleToBinaryPassOptions binaryOptions;
  binaryOptions.toolkitPath       = "/usr/local/cuda-13.0";
  binaryOptions.compilationTarget = "isa";
  pm.addPass(createGpuModuleToBinaryPass(binaryOptions));

  // =========================================================================
  // STAGE 40: Host-Side Final Lowering
  // =========================================================================
  pm.addPass(createNovaGPUDropMemoryDeallocsPass());
  pm.addPass(createGpuRuntimeLoweringPass());

  GpuToLLVMConversionPassOptions hostOpts;
  pm.addPass(createGpuToLLVMConversionPass(hostOpts));
  pm.addPass(createReconcileUnrealizedCastsPass());

  {
    auto &funcPm = pm.nest<func::FuncOp>();
    funcPm.addPass(createLowerAffinePass());
    funcPm.addPass(createSCFToControlFlowPass());
    funcPm.addPass(createArithToLLVMConversionPass());
  }

  pm.addPass(createConvertControlFlowToLLVMPass());
  pm.addPass(createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(createConvertFuncToLLVMPass());
  pm.addPass(createGenerateDynamicWrapperPass());
  pm.addPass(createReconcileUnrealizedCastsPass());
}

//===----------------------------------------------------------------------===//
// Pass Registration
//===----------------------------------------------------------------------===//
void registerNovaLLVMGPUPasses() {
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

  // Vectorization passes.
  registerNovaGPUPackToIntrinsicsPass();
  registerNovaGPUGenericVectorizationPass();
  registerNovaGPUSubsetHoistingPass();
  registerNovaGPUVectorizeMemrefCopyPass();
  registerNovaGPUVectorDistributePass();
  registerNovaGPUUnrollToIntrinsicsPass();
  registerNovaGPULowerPackOpsPass();
  registerNovaGPUOptimizeVectorTransferPass();
  registerNovaGPUDropVectorUnitDimsPass();
  registerNovaGPUHoistVectorExtractInsertSlicePass();
  registerNovaGPUCastTypeToFitMMAPass();
  PassRegistration<InlineConstantKernelArgsPass>();

  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return mlir::nova::createNovaScfLoopUnrollPass();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return mlir::createForLoopSpecializationPass();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return mlir::createForLoopPeelingPass();
  });

  PassPipelineRegistration<>(
      "nova-gpu-optimized-pipeline",
      "Nova GPU Optimized Pipeline (tile+fuse → normalize → bufferize → "
      "gpu.launch → linalg-to-loops)",
      [](OpPassManager &pm) { addNovaGPUOptimizedPipeline(pm, ""); });
}

} // namespace mlir::nova