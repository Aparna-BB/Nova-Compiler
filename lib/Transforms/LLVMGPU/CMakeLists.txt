add_mlir_library(NovaLLVMGPUTransforms
  Passes.cpp
  NovaGPUTileAndFuseUtils.cpp
  NovaGPUTileDispatchUsingForall.cpp
  NovaGPUPadOperands.cpp
  NovaGPUPromoteMatmulOperands.cpp
  SCFScalarizeAccumulator.cpp
  NovaWarpShuffleReduction.cpp
  LoopSplit.cpp
  NovaScfLoopUnroll.cpp
  NovaScfLoopVectorize.cpp
  NovaWarpShuffleReduction.cpp
  LoopSplit.cpp
  NovaScfLoopUnroll.cpp
  NovaScfLoopVectorize.cpp
  NovaGPUApplyTilingLevelReduction.cpp
  # GAP 2: Erase fusion barriers before bufferization
  NovaGPUEraseFusionBarriers.cpp
  # GAP 3: Infer GPU memory spaces before bufferization
  NovaGPUInferMemorySpace.cpp
  # GAP 3: Comprehensive GPU-aware bufferize pass (mirrors IREEComprehensiveBufferizePass)
  NovaGPUBufferize.cpp
  # Pre-bufferize: eliminate tensor.empty ops (mirrors IREE's EliminateEmptyTensorsPass)
  NovaEliminateEmptyTensors.cpp
  # Config propagation (mirrors IREE's ConfigTrackingCanonicalizerPass)
  NovaConfigTrackingCanonicalizer.cpp
  # Phase 2: LoweringConfig read/write utilities
  NovaGPULoweringConfigUtils.cpp
  # Phase 3: NVIDIA target description table
  NovaGPUVectorization.cpp
  NovaGPUVectorCleanup.cpp
  NovaGPUCastTypeToFitMMA.cpp
  NVIDIATargetUtils.cpp
  # Phase 4: Kernel config heuristic
  NovaKernelConfig.cpp
  # Phase 5: Strategy pass
  NovaGPUSelectLoweringStrategy.cpp
  # Phase 6: Fuse and hoist parallel loops (mirrors IREE GPUFuseAndHoistParallelLoops)
  NovaGPUFuseAndHoistParallelLoops.cpp
  # Phase 6.5: Greedily distribute orphaned ops to threads (mirrors IREE GPUGreedilyDistributeToThreads)
  NovaGPUGreedilyDistributeToThreads.cpp
  # Lower nova.barrier_region → two nova.value_barrier ops (mirrors IREE LowerBarrierRegion)
  NovaGPULowerBarrierRegion.cpp
  # Normalize scf.forall bounds to lb=0, step=1 (mirrors IREE NormalizeLoopBounds)
  NovaNormalizeLoopBounds.cpp
  # Convert workgroup memref.alloc → memref.global + drop deallocs (mirrors IREE)
  NovaConvertSharedMemAllocs.cpp
  # Convert scf.forall → gpu.launch with dynamic block dims (replaces transform script)
  NovaGPUMapForallToGPU.cpp

  NovaGPUFillCopyForwarding.cpp
  # Step 8.2: Coalesce workgroup allocs with non-overlapping live ranges.
  NovaGPUCoalesceWorkgroupBuffers.cpp

  # rematerialization pass
  NovaFuseReductionIntoProducer.cpp
  # custom element-wise fusion pass to prevent matmul fusion
  NovaElementwiseOpFusionPass.cpp
  # parallel fusion case with same inputs
  NovaCheckInsParallelFuse.cpp
  # multi-consumer fusion case
  NovaMultiConsumerFusion.cpp
  # horizontal fusion pass for reduction cases
  NovaLinalgFusion.cpp
  # vertical fusion pass for reduction producer and parallel consumer case
  NovaVerticalFusion.cpp
  NovaAccumulationFusion.cpp
  # repsositioning pass to move stores after fusion
  NovaRepositionStore.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include

  DEPENDS
  MLIRNovaOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSCFDialect
  MLIRLinalgDialect
  MLIRVectorDialect
  MLIRGPUDialect
  MLIRAffineDialect
  MLIRMemRefDialect
  MLIRArithDialect
  MLIRTensorDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRSCFTransforms
  MLIRVectorTransforms
  MLIRLinalgTransforms
  MLIRGPUTransforms
  MLIRMemRefTransforms
  MLIRAffineTransforms
  MLIRArithTransforms
  MLIRUBDialect
  MLIRTosaDialect
  CompilerTransforms
  MLIROpenMPDialect
  MLIRAnalysis
  MLIRTensorTransforms
  MLIRTransformDialect
  MLIRTransformDialectTransforms
  MLIRLinalgTransformOps
  MLIRSCFToControlFlow
  MLIRAffineToStandard
  # VectorToGPU: converts vector.transfer ops to gpu.load/store (avoids
  # VectorToSCF loop explosion inside gpu.module kernels).
  MLIRVectorToGPU
  MLIRNVGPUDialect
  MLIRNVGPUUtils
  MLIRNVGPUToNVVM
  # IREE Dependencies (Using existing Nova linkage/vendored paths if available, otherwise adapting)
  # For now, assuming we implement simplified versions or link against IREE libraries if setup.
  # Given previous context, we likely reimplement simplified passes.
)

add_compile_definitions(NOVA_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
