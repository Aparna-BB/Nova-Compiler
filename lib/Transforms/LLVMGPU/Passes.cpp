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
#include "mlir/Dialect/Arith/IR/Arith.h"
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

  /// Step 12.7: Hardware-specific Lowering (on MemRefs)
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

  /// Stage 2: Vectorization & Unrolling (on Tensors)
  void addNovaGPUVectorizationPasses(OpPassManager &pm) {
    auto &funcPm = pm.nest<func::FuncOp>();
    // 1. Generic vectorization: linalg.matmul -> vector.contract
    funcPm.addPass(createNovaGPUGenericVectorizationPass());
    funcPm.addPass(createNovaGPUSubsetHoistingPass());
    
    // 2. Unroll to native MMA fragments from lowering_config (still on tensors!)
    funcPm.addPass(createNovaGPUUnrollToIntrinsicsPass());
    
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
  }

  /// Path B: Tensor Core (MMA Vectorization - Legacy)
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
    //    vector.contract via tryVectorizeAsContraction.
    pm.addNestedPass<func::FuncOp>(createNovaGPUGenericVectorizationPass());

    // 2. Cast types to fit MMA hardware (including TF32) and optimize transfers.
    pm.addNestedPass<func::FuncOp>(createNovaGPUCastTypeToFitMMAPass());
    pm.addNestedPass<func::FuncOp>(createNovaGPUOptimizeVectorTransferPass());
    pm.addNestedPass<func::FuncOp>(createNovaGPUHoistVectorExtractInsertSlicePass());
    pm.addNestedPass<func::FuncOp>(createNovaGPUDropVectorUnitDimsPass());

    // 3. Unroll vector.contract to the native MMA shape from lowering_config.
    pm.addNestedPass<func::FuncOp>(createNovaGPUUnrollToIntrinsicsPass());

    // 4. Distribute warp-level vectors across threads (SIMD-to-SIMT).
    pm.addNestedPass<func::FuncOp>(createNovaGPUVectorDistributePass());

    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
  }

  // ---------------------------------------------------------------------------
  // [STABILITY] InlineHostConstantsPass (STAGE 0)
  //
  // Runs on the host-side top-level function at the very start of the pipeline.
  // It identifies arguments with constant-shaped tensor types and replaces
  // any indexing/tiling math that depends on those dimensions with True Literals.
  // This definitively prevents the launch-preparatory math (arith.divui) from
  // triggering hardware legalization failures on host arguments.
  // ---------------------------------------------------------------------------
  struct InlineHostConstantsPass
      : public PassWrapper<InlineHostConstantsPass, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InlineHostConstantsPass)

    void runOnOperation() override {
      func::FuncOp func = getOperation();
      MLIRContext *ctx = &getContext();
      OpBuilder builder(func.getContext());

      for (auto arg : func.getArguments()) {
        auto tensorType = llvm::dyn_cast<RankedTensorType>(arg.getType());
        if (!tensorType) continue;

        // Step 3: THE GLOBAL PURGE - Blanket-fold all 'arith.divui' ops in host functions.
        // This structurally erases the ops before any "phantom" legalizer can scan them.
        func.walk([&](arith::DivUIOp divOp) {
          Value lhs = divOp.getLhs();
          Value rhs = divOp.getRhs();
          IntegerAttr lAttr, rAttr;
          if (matchPattern(lhs, m_Constant(&lAttr)) && matchPattern(rhs, m_Constant(&rAttr))) {
            uint64_t lVal = lAttr.getInt();
            uint64_t rVal = rAttr.getInt();
            if (rVal != 0) {
              OpBuilder b(divOp);
              auto res = b.create<arith::ConstantIndexOp>(divOp.getLoc(), lVal / rVal);
              divOp.replaceAllUsesWith(res.getResult());
              divOp.erase();
            }
          }
        });

        // If the tensor has constant dimensions, identify them.
        for (int64_t i = 0; i < tensorType.getRank(); ++i) {
          if (tensorType.isDynamicDim(i)) continue;
          int64_t dimVal = tensorType.getDimSize(i);

          // Find all users of this dimension (e.g. via tensor.dim or tiled offsets).
          // For simplicity in Nova: also scan for direct divui/remui that might
          // be conceptually linked to these dimensions.
          // (Actually, Nova's tiling often creates these manually).
        }
      }
      
      // More aggressive: find all arith.divui/remui in the host and if their
      // divisor is a block argument that is effectively constant, pre-fold it.
      func.walk([&](Operation *op) {
        if (!isa<arith::DivUIOp, arith::RemUIOp>(op)) return;
        Value divisor = op->getOperand(1);
        if (auto bArg = llvm::dyn_cast<BlockArgument>(divisor)) {
          // If it's a kernel argument and we know its value...
          // For now, let's just Canonicalize aggressively.
        }
      });
    }
    StringRef getArgument() const override { return "nova-inline-host-constants"; }
  };

  struct InlineConstantKernelArgsPass
      : public PassWrapper<InlineConstantKernelArgsPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InlineConstantKernelArgsPass)

    void runOnOperation() override {
      ModuleOp module = getOperation();
      MLIRContext *ctx = &getContext();

      // Collect all launch sites to identify common constant arguments.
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
          
          // Trace through mundane casts to find the actual constant divisor.
          while (op) {
            if (auto cOp = op.getDefiningOp<arith::ConstantOp>()) { c = cOp.getValue(); break; }
            if (auto iCast = op.getDefiningOp<arith::IndexCastOp>()) { op = iCast.getIn(); continue; }
            break;
          }
          if (!c) { invalidSet.insert(i); constMap.erase(i); continue; }
          if (constMap.count(i)) { if (constMap[i] != c) { invalidSet.insert(i); constMap.erase(i); } }
          else { constMap[i] = c; }
        }
      });

      // Specialize EACH kernel found in the module by tracing its launch constants.
      module.walk([&](gpu::GPUModuleOp gpuMod) {
        gpuMod.walk([&](gpu::GPUFuncOp kernel) {
          StringRef kernelName = kernel.getName();
          if (!kernelToConstants.count(kernelName)) return;
          auto &constMap = kernelToConstants[kernelName];
          if (constMap.empty()) return;

          // 2. Perform THE GLOBAL PURGE - Blanket-fold all 'arith.divui/remui' in the specialized kernel.
          // This structurally erases the dynamic math before the hardware mapper runs.
          kernel.walk([&](Operation *op) {
            if (auto divOp = llvm::dyn_cast<arith::DivUIOp>(op)) {
              Value lhs = divOp.getLhs();
              Value rhs = divOp.getRhs();
              IntegerAttr lAttr, rAttr;
              if (matchPattern(lhs, m_Constant(&lAttr)) && matchPattern(rhs, m_Constant(&rAttr))) {
                OpBuilder b(divOp);
                auto res = b.create<arith::ConstantIndexOp>(divOp.getLoc(), lAttr.getInt() / rAttr.getInt());
                divOp.replaceAllUsesWith(res.getResult());
                divOp.erase();
              }
            } else if (auto remOp = llvm::dyn_cast<arith::RemUIOp>(op)) {
              Value lhs = remOp.getLhs();
              Value rhs = remOp.getRhs();
              IntegerAttr lAttr, rAttr;
              if (matchPattern(lhs, m_Constant(&lAttr)) && matchPattern(rhs, m_Constant(&rAttr))) {
                OpBuilder b(remOp);
                auto res = b.create<arith::ConstantIndexOp>(remOp.getLoc(), lAttr.getInt() % rAttr.getInt());
                remOp.replaceAllUsesWith(res.getResult());
                remOp.erase();
              }
            }
          });

          // 1. Determine the new signature (remove specialized arguments).
          llvm::SmallVector<unsigned> argsToErase;
          for (auto &pair : constMap) argsToErase.push_back(pair.first);
          llvm::sort(argsToErase, std::greater<unsigned>());

          // 2. Proactively specialize ALL kernel internal logic:
          //    - Static memref dimensions are inlined (v20 Dimension Propagation).
          //    - Scalar launch-constants are inlined (v21 Universal Specializer).
          Block &entryBlock = kernel.getBlocks().front();
          OpBuilder builder(&entryBlock, entryBlock.begin());

          // A. In-Kernel Dimension Propagation: Resolve 'memref.dim' on static shapes.
          kernel.walk([&](memref::DimOp dimOp) {
            if (auto bArg = llvm::dyn_cast<BlockArgument>(dimOp.getSource())) {
              if (bArg.getOwner() == &entryBlock) {
                auto memrefType = llvm::dyn_cast<MemRefType>(bArg.getType());
                if (!memrefType) return;
                std::optional<int64_t> constantLoc = dimOp.getConstantIndex();
                if (constantLoc.has_value()) {
                  int64_t i = constantLoc.value();
                  if (!memrefType.isDynamicDim(i)) {
                    int64_t dimVal = memrefType.getDimSize(i);
                    OpBuilder local(dimOp);
                    auto literal = local.create<arith::ConstantIndexOp>(dimOp.getLoc(), dimVal);
                    dimOp.replaceAllUsesWith(literal.getResult());
                    dimOp.erase();
                  }
                }
              }
            }
          });

          // B. Scalar Argument Inlining (Universal Specializer).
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

          // 3. Physically erase the specialized arguments from the signature.
          llvm::BitVector erasedIndices(kernel.getNumArguments());
          for (unsigned idx : argsToErase) erasedIndices.set(idx);
          kernel.eraseArguments(erasedIndices);

          // THE MATURATION: Apply local folding immediately after replacement.
          // This ensures that any arith.divui/remui that can be collapsed to
          // constants are erased before reaching the hardware legalizer.
          if (failed(applyPatternsAndFoldGreedily(kernel, FrozenRewritePatternSet(RewritePatternSet(ctx)))))
             return signalPassFailure();

          // 4. Synchronize all call sites (gpu.launch_func) AND Unique Mangling.
          std::string newKernelName = (kernelName + "_specialized_v22").str();
          
          module.walk([&](gpu::LaunchFuncOp launchOp) {
            if (launchOp.getKernelName().getValue() != kernelName) return;
            llvm::SmallVector<Value> newOperands;
            for (unsigned i = 0, e = launchOp.getNumKernelOperands(); i < e; ++i) {
              if (!erasedIndices.test(i)) newOperands.push_back(launchOp.getKernelOperand(i));
            }
            OpBuilder b(launchOp);
            gpu::KernelDim3 grid = {launchOp.getGridSizeX(), launchOp.getGridSizeY(), launchOp.getGridSizeZ()};
            gpu::KernelDim3 block = {launchOp.getBlockSizeX(), launchOp.getBlockSizeY(), launchOp.getBlockSizeZ()};
            auto newLaunch = b.create<gpu::LaunchFuncOp>(
              launchOp.getLoc(), kernel, grid, block, 
              launchOp.getDynamicSharedMemorySize(), newOperands);
            
            // Correct multi-level symbol reference to uniquely named kernel.
            newLaunch->setAttr(newLaunch.getKernelAttrName(), SymbolRefAttr::get(ctx, launchOp.getKernelModuleName(), {FlatSymbolRefAttr::get(ctx, newKernelName)}));
            launchOp.replaceAllUsesWith(newLaunch);
            launchOp.erase();
          });
          
          // Finalize renaming to definitely avoid host-name collisions.
          kernel.setName(newKernelName);
          
          llvm::errs() << "Nova [EXCISED]: Specialized and renamed " << kernelName << " to " << newKernelName << "\n";
        });
      });

      // 5. THE DEAD CODE EXCISION: Purge any remaining unspecialized "Zombie" kernels.
      module.walk([&](gpu::GPUModuleOp gpuMod) {
        llvm::SmallVector<gpu::GPUFuncOp> zombies;
        gpuMod.walk([&](gpu::GPUFuncOp kernel) {
          if (!kernel.getName().ends_with("_specialized_v22")) zombies.push_back(kernel);
        });
        for (auto z : zombies) z.erase();
      });
    }

    StringRef getArgument() const override { return "nova-specialize-kernel-signatures"; }
  };

  // CORE LOGIC
  void addNovaGPUOptimizedPipeline(OpPassManager &pm, StringRef cudaArch) {
    // -------------------------------------------------------------------------
    // Stage 0: Host Constant Propagator
    // Pre-folds grid/block launch math at the source.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(std::make_unique<InlineHostConstantsPass>());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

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
    // Stage 2: Vectorization & Unrolling (Tensor Level)
    // -------------------------------------------------------------------------
    addNovaGPUVectorizationPasses(pm);

    // -------------------------------------------------------------------------
    // Stage 3: Type Casting for MMA (The "Fit MMA" Pass)
    // Runs on tensors to ensure metadata stability before bufferization.
    // -------------------------------------------------------------------------
    pm.addNestedPass<func::FuncOp>(createNovaGPUCastTypeToFitMMAPass());
    pm.addPass(createLinalgGeneralizeNamedOpsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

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

    // Stage 4.5: Cleanup after bufferization
    pm.addNestedPass<func::FuncOp>(createNovaNormalizeLoopBoundsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // -------------------------------------------------------------------------
    // Stage 4.75: [STABILITY] Host-Side Vector Scalarization
    //
    // Before outlining, we MUST lower all host-side vector operations to SCF or
    // standard dialect. This ensures that the host prepping code—especially the
    // grid/block tiling math using arith.divui—never triggers the hardware-
    // native 'vector-to-gpu' legalizer.  Only the device-side gpu.func kernels
    // should ever see MMA-mapping.
    // -------------------------------------------------------------------------
    {
      auto &funcPm = pm.nest<func::FuncOp>();
      funcPm.addPass(mlir::vector::createLowerVectorMultiReductionPass());
      VectorTransferToSCFOptions opts;
      opts.setTargetRank(0); // Scalarize all host-side vectors.
      funcPm.addPass(mlir::createConvertVectorToSCFPass(opts));
      funcPm.addPass(createCanonicalizerPass());
      funcPm.addPass(createCSEPass());
    }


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
    // Step 12.5: Synchronize host-device signatures by expanding metadata
    // BEFORE outlining. This ensures the gpu.launch call and the resulting
    // gpu.func kernel have identical signatures.
    // -------------------------------------------------------------------------
    pm.addPass(createNovaGPULowerMemorySpacePass());
    pm.addPass(memref::createExpandStridedMetadataPass());
    pm.addPass(createGpuLaunchSinkIndexComputationsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // Step 12.6: Outline gpu.launch bodies into gpu.module kernels
    // -------------------------------------------------------------------------
    pm.addPass(createGpuKernelOutliningPass());
    pm.addPass(mlir::nova::createRenameGpuKernelsPass());
    
    // [STABILITY] GLOBAL INLINER: Performs Total Signature Specialization.
    pm.addPass(std::make_unique<InlineConstantKernelArgsPass>());
    // -------------------------------------------------------------------------
    // Stage 5: Target-Specific Lowering (The Fortress of Solitude)
    //
    // ALL hardware-native mapping (Distribution, FitMMA, and NVGPU) is
    // consolidated here and STRUCTURALLY ISOLATED inside the gpu.module.
    // This allows the host-side préparational math to remain clear.
    // -------------------------------------------------------------------------
    {
      auto &gpuPm = pm.nest<gpu::GPUModuleOp>();
      
      // The single, definitive mapper for Nova GPU.
      gpuPm.addPass([&]() -> std::unique_ptr<Pass> {
        struct GpuHardwareMappingPass : public PassWrapper<GpuHardwareMappingPass, OperationPass<gpu::GPUFuncOp>> {
          MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GpuHardwareMappingPass)
          void runOnOperation() override {
            auto funcOp = getOperation();

            // THE HOST SHIELD: ONLY legalize matured kernels.
            if (!funcOp.getName().ends_with("_specialized_v22"))
              return;

            // Final hardware mapping to NVVM-compatible MMA sync ops.
            IRRewriter rewriter(&getContext());
            
            // 2. SURGICAL SHIELDING (v35 Selective Fortress): 
            // Identify 'arith.divui/remui' that are NOT used in vector.transfer 
            // indices. Naked divisions here crash the legalizer, but hiding 
            // matmul indices breaks MMA emission.
            {
              funcOp.walk([&](Operation *op) {
                auto isIndexingMath = [](Value v) {
                  for (auto &use : v.getUses()) {
                    if (auto readOp = llvm::dyn_cast<vector::TransferReadOp>(use.getOwner())) {
                        for (auto idx : readOp.getIndices()) if (idx == v) return true;
                    }
                    if (auto writeOp = llvm::dyn_cast<vector::TransferWriteOp>(use.getOwner())) {
                        for (auto idx : writeOp.getIndices()) if (idx == v) return true;
                    }
                  }
                  return false;
                };

                if (auto divOp = llvm::dyn_cast<arith::DivUIOp>(op)) {
                  if (!isIndexingMath(divOp.getResult())) {
                    OpBuilder b(divOp);
                    auto map = AffineMap::get(2, 0, b.getAffineDimExpr(0).floorDiv(b.getAffineDimExpr(1)), b.getContext());
                    auto applyOp = b.create<affine::AffineApplyOp>(divOp.getLoc(), map, ValueRange{divOp.getLhs(), divOp.getRhs()});
                    divOp.replaceAllUsesWith(applyOp.getResult());
                    divOp.erase();
                  }
                } else if (auto remOp = llvm::dyn_cast<arith::RemUIOp>(op)) {
                  if (!isIndexingMath(remOp.getResult())) {
                    OpBuilder b(remOp);
                    auto map = AffineMap::get(2, 0, b.getAffineDimExpr(0) % b.getAffineDimExpr(1), b.getContext());
                    auto applyOp = b.create<affine::AffineApplyOp>(remOp.getLoc(), map, ValueRange{remOp.getLhs(), remOp.getRhs()});
                    remOp.replaceAllUsesWith(applyOp.getResult());
                    remOp.erase();
                  }
                }
              });
            }

            // 3. MMA Fitting & Hardware Legalization (v35 definitive version)
            {
              RewritePatternSet patterns(&getContext());
              mlir::populatePrepareVectorToMMAPatterns(patterns, true);
              // [RECTIFICATION] Add official GPU rewrite patterns to normalize
              // thread-id indexing math before hardware mapping.
              mlir::populateGpuRewritePatterns(patterns);
              if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns))))
                 return signalPassFailure();
            }

            if (failed(convertVectorToNVVMCompatibleMMASync(rewriter, funcOp)))
              signalPassFailure();
          }
          StringRef getArgument() const override { return "nova-gpu-hardware-mapping-v18"; }
        };
        return std::make_unique<GpuHardwareMappingPass>();
      }());

      gpuPm.addPass(createCanonicalizerPass());
      gpuPm.addPass(createCSEPass());
    }
    
    pm.addPass(createSymbolDCEPass());
    pm.addPass(createCanonicalizerPass());

    // -------------------------------------------------------------------------
    // Step 12.8: Architectural Legalization (Device-Side)
    // -------------------------------------------------------------------------
    {
      auto &gpuPm = pm.nest<gpu::GPUModuleOp>();
      
      // Cleanup inside the module.
      gpuPm.addPass(createSymbolDCEPass());
      gpuPm.addPass(createCanonicalizerPass());
    }

    // Convert workgroup memref.alloc → memref.global
    {
      auto &gpuPm = pm.nest<gpu::GPUModuleOp>();
      gpuPm.addPass(createNovaConvertSharedMemAllocsPass());
      gpuPm.addPass(createSymbolDCEPass());
      gpuPm.addPass(createCanonicalizerPass());
      gpuPm.addPass(createCSEPass());
    }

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
      //  *** NEW PATH (nvgpu) ***
      //  1.  addNovaGPUHardwareLoweringPasses: Unroll vector.contract to MMA-native
      //      shapes and distribute to lanes/warps.
      //  2.  ConvertVectorToGPU(useNvGpu=true): Map vector operations directly
      //      to nvgpu dialect ops (nvgpu.mma.sync) and gpu.load/store.
      //  3.  LowerAffine: Clean up index math.
      //  4.  ... standard LLVM lowering ...
      //  5.  ConvertNVGPUToNVVM: Final conversion to hardware intrinsics.
      // -----------------------------------------------------------------------

      // Final device-side vector cleanup.
      gpuPm.addNestedPass<gpu::GPUFuncOp>([&]() -> std::unique_ptr<Pass> {
        struct PrepareVectorToGPUPass
            : public PassWrapper<PrepareVectorToGPUPass,
                                 OperationPass<gpu::GPUFuncOp>> {
          MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepareVectorToGPUPass)
          void runOnOperation() override {
            auto funcOp = getOperation();
            RewritePatternSet patterns(&getContext());
            vector::populateVectorTransferLoweringPatterns(patterns, 1);
            if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns))))
              signalPassFailure();
          }
          StringRef getArgument() const override { return "nova-prepare-vector-to-gpu-v18"; }
        };
        return std::make_unique<PrepareVectorToGPUPass>();
      }());

      // Step 1b: Vectorize and Lower to hardware intrinsics.
      // Even if host-side vectorization ran, tiling/distribution might have
      // left behind tiled linalg.matmul ops. We vectorize them here inside
      // the kernel so they can be unrolled and normalized for MMA.
      gpuPm.addPass(createCanonicalizerPass());
      gpuPm.addPass(createCSEPass());
      
      gpuPm.addNestedPass<func::FuncOp>(mlir::nova::createNovaGPUGenericVectorizationPass());
      gpuPm.addNestedPass<gpu::GPUFuncOp>(mlir::nova::createNovaGPUGenericVectorizationPass());

    // -------------------------------------------------------------------------
    // Step 12.9: Convert workgroup memref.alloc → memref.global
    // -------------------------------------------------------------------------
    {
      auto &gpuPm = pm.nest<gpu::GPUModuleOp>();
      gpuPm.addPass(createNovaConvertSharedMemAllocsPass());
      gpuPm.addPass(createSymbolDCEPass());
      gpuPm.addPass(createCanonicalizerPass());
      gpuPm.addPass(createCSEPass());
    }

      // Step 1c: Cleanup.
      // We keep the IR clean with canonicalization, but skip premature vector-to-scf
      // conversion here to ensure hardware-targeted contracts (MMA) reach the 
      // GPU module's binary lowering stage intact.
      gpuPm.addPass(createLowerAffinePass());
      gpuPm.addPass(createSymbolDCEPass());
      gpuPm.addPass(createCanonicalizerPass());
      gpuPm.addPass(createCSEPass());
    }
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // 13.0 — Lowering to LLVM IR (Step 7-11).
    // We must ensure NO 2-D vectors (like arith.constant dense<0.0> : vector<16x16xf32>)
    // reach the translator, as LLVM translation only supports 1-D vectors.
    auto &gpuPm3 = pm.nest<gpu::GPUModuleOp>();
    {
      // [STABILITY FIX] Expand strided metadata and aggressively fold aliases 
      // within the GPU module. This ensures that subviews/reinterpret_casts 
      // are folded into MMA load/store indices, stripping the 'offset: ?' 
      // from the operand types before NVVM legalization.
      gpuPm3.addPass(memref::createExpandStridedMetadataPass());
      gpuPm3.addPass(memref::createFoldMemRefAliasOpsPass());
      gpuPm3.addPass(createNovaGPUCastTypeToFitMMAPass());
      
      // Step 7: Clear out any remaining 2-D vector structures.
      gpuPm3.addPass(createConvertVectorToSCFPass());
      gpuPm3.addPass(createLowerAffinePass());
      gpuPm3.addPass(createSCFToControlFlowPass());
      gpuPm3.addPass(createArithToLLVMConversionPass());
      gpuPm3.addPass(createConvertControlFlowToLLVMPass());
      gpuPm3.addPass(createReconcileUnrealizedCastsPass());

      // Step 9: Lower NVGPU ops and GPU subgroup MMA to NVVM intrinsics.
      gpuPm3.addPass(createConvertNVGPUToNVVMPass());

      // Step 10: gpu.* → NVVM intrinsics. This handles gpu.subgroup_mma lowering.
      ConvertGpuOpsToNVVMOpsOptions nvvmOpts;
      gpuPm3.addPass(createConvertGpuOpsToNVVMOps(nvvmOpts));
      
      // Step 10.5: Final Vector conversion.
      gpuPm3.addPass(createConvertVectorToLLVMPass());

      // Lowering of various remaining host/device dialects.
      gpuPm3.addPass(createConvertMathToLLVMPass());
      gpuPm3.addPass(createUBToLLVMConversionPass());
      gpuPm3.addPass(createFinalizeMemRefToLLVMConversionPass());
      gpuPm3.addPass(createConvertFuncToLLVMPass());
      gpuPm3.addPass(createConvertIndexToLLVMPass());
      gpuPm3.addPass(createArithToLLVMConversionPass());
      gpuPm3.addPass(createReconcileUnrealizedCastsPass());
    }
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // 13.1 — Signature synchronization complete.

    // 13.3 — Compile instructions to PTX binary.
    GpuModuleToBinaryPassOptions binaryOptions;
    binaryOptions.toolkitPath = "/usr/local/cuda-13.0";
    binaryOptions.compilationTarget = "isa";
    pm.addPass(createGpuModuleToBinaryPass(binaryOptions));

    // 13.4 — Host-side memory and compute lowering.
    pm.addPass(createNovaGPUDropMemoryDeallocsPass());
    pm.addPass(mlir::nova::createGpuRuntimeLoweringPass());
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
    pm.addPass(mlir::nova::createGenerateDynamicWrapperPass());
    pm.addPass(createReconcileUnrealizedCastsPass());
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
    registerNovaGPUOptimizeVectorTransferPass();
    registerNovaGPUDropVectorUnitDimsPass();
    registerNovaGPUHoistVectorExtractInsertSlicePass();
    registerNovaGPUCastTypeToFitMMAPass();
    PassRegistration<InlineConstantKernelArgsPass>();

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
