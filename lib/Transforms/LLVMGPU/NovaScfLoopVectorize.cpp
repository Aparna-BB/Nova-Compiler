//===- NovaScfLoopVectorize.cpp - nova-scf-loop-vectorize pass -----------===//
//
// Vectorizes innermost scf.for loops the same way AffineVectorize handles
// affine.for — but working at the scf + memref level that linalg-to-loops
// produces.
//
// For a qualifying innermost loop the pass generates:
//
//   // --- bounds arithmetic ---
//   %range  = arith.subi  ub, lb
//   %vf     = arith.constant VF : index
//   %rem    = arith.remsi %range, %vf
//   %vub    = arith.subi  ub, %rem     // aligned upper bound
//
//   // --- vectorized main loop ---
//   scf.for %i = lb to %vub step VF {
//       // stride-1 loads  → vector.load  (vector<VF x T>)
//       // stride-1 stores → vector.store
//       // loop-invariant scalars used alongside vectors → vector.broadcast
//       // arith compute   → same arith op, operands/result are vector type
//   }
//
//   // --- scalar cleanup loop ---
//   scf.for %i = %vub to ub step 1 {
//       // original body cloned with IV remapped
//   }
//
// The cleanup loop handles the 0 … VF-1 remainder iterations.  CSE and
// canonicalization (run after this pass in the pipeline) fold dead broadcasts
// and constant arithmetic.
//
// Pipeline position:
//   AFTER  LoopInterchange + LoopSplit (clean stride-1 innermost loops,
//          no conditionals to confuse legality)
//   BEFORE ForLoopSpecialization / Peeling / Unroll (we produce our own
//          remainder loop so specialization is not needed for VF alignment)
//
//===----------------------------------------------------------------------===//

#include "Compiler/Transforms/LLVMGPU/NovaScfLoopVectorize.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "nova-scf-loop-vectorize"

using namespace mlir;

namespace {

//===----------------------------------------------------------------------===//
// Legality analysis
//===----------------------------------------------------------------------===//

/// Returns true if \p type is a scalar numeric type that can be widened into
/// a vector element (integer or floating-point of any width).
static bool isVectorizableElemType(Type type) {
  return type.isIntOrFloat();
}

/// Returns true if \p iv appears anywhere in the SSA def-chain of \p v,
/// stopping at ops defined outside the loop body block \p loopBlock.
/// Used to detect pseudo-stride-1 patterns like addi(offset, iv) that the
/// vectorizer cannot currently handle (it would scalar-clone the load and
/// broadcast a single element instead of loading a contiguous vector).
static bool ivUsedInValue(Value v, Value iv, Block *loopBlock) {
  if (v == iv)
    return true;
  Operation *defOp = v.getDefiningOp();
  // Block args (e.g. loop iter_args) or values defined outside the loop body
  // cannot involve the IV.
  if (!defOp || defOp->getBlock() != loopBlock)
    return false;
  for (Value operand : defOp->getOperands())
    if (ivUsedInValue(operand, iv, loopBlock))
      return true;
  return false;
}

/// Returns true if the induction variable \p iv appears anywhere in the
/// operands \p idxs at a position OTHER than the last one.
/// An IV reference in a non-last index means the access is not stride-1 along
/// the loop dimension and cannot be widened with a simple vector.load.
/// Uses transitive def-chain lookup so patterns like addi(iv, c) are caught.
static bool ivInNonLastIdx(ValueRange idxs, Value iv, Block *loopBlock) {
  for (size_t i = 0; i + 1 < idxs.size(); ++i)
    if (ivUsedInValue(idxs[i], iv, loopBlock))
      return true;
  return false;
}

//===----------------------------------------------------------------------===//
// Reduction kind detection helpers (used for iter_arg vectorization)
// NOTE: defined here so isVectorizableLoop (below) can call them.
//===----------------------------------------------------------------------===//

/// Detect the vector::CombiningKind for the reduction driven by iter_arg
/// \p iterArgIdx. Examines the op that defines the corresponding scf.yield
/// operand. Returns nullopt if the pattern is not recognised.
static std::optional<vector::CombiningKind>
detectReductionKind(scf::ForOp loop, unsigned iterArgIdx) {
  auto yieldOp = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  Value yieldVal = yieldOp.getOperand(iterArgIdx);
  Operation *def = yieldVal.getDefiningOp();
  if (!def) return std::nullopt;

  if (isa<arith::AddFOp, arith::AddIOp>(def))  return vector::CombiningKind::ADD;
  if (isa<arith::MulFOp, arith::MulIOp>(def))  return vector::CombiningKind::MUL;
  if (isa<arith::MaximumFOp>(def))              return vector::CombiningKind::MAXIMUMF;
  if (isa<arith::MaxNumFOp>(def))               return vector::CombiningKind::MAXNUMF;
  if (isa<arith::MaxSIOp>(def))                 return vector::CombiningKind::MAXSI;
  if (isa<arith::MaxUIOp>(def))                 return vector::CombiningKind::MAXUI;
  if (isa<arith::MinimumFOp>(def))              return vector::CombiningKind::MINIMUMF;
  if (isa<arith::MinNumFOp>(def))               return vector::CombiningKind::MINNUMF;
  if (isa<arith::MinSIOp>(def))                 return vector::CombiningKind::MINSI;
  if (isa<arith::MinUIOp>(def))                 return vector::CombiningKind::MINUI;
  return std::nullopt;
}

/// Returns a typed attribute holding the neutral element for \p kind over
/// \p elemTy, or nullptr if unsupported.
static TypedAttr getNeutralElement(vector::CombiningKind kind, Type elemTy) {
  if (auto fty = dyn_cast<FloatType>(elemTy)) {
    const llvm::fltSemantics &sem = fty.getFloatSemantics();
    switch (kind) {
      case vector::CombiningKind::ADD:
        return FloatAttr::get(fty, APFloat::getZero(sem, /*negative=*/false));
      case vector::CombiningKind::MUL:
        return FloatAttr::get(fty, APFloat(sem, "1.0"));
      case vector::CombiningKind::MAXIMUMF:
      case vector::CombiningKind::MAXNUMF:
        return FloatAttr::get(fty, APFloat::getInf(sem, /*negative=*/true));
      case vector::CombiningKind::MINIMUMF:
      case vector::CombiningKind::MINNUMF:
        return FloatAttr::get(fty, APFloat::getInf(sem, /*negative=*/false));
      default: return nullptr;
    }
  }
  if (auto ity = dyn_cast<IntegerType>(elemTy)) {
    unsigned w = ity.getWidth();
    switch (kind) {
      case vector::CombiningKind::ADD:
        return IntegerAttr::get(ity, APInt::getZero(w));
      case vector::CombiningKind::MUL:
        return IntegerAttr::get(ity, APInt(w, 1, /*isSigned=*/false));
      case vector::CombiningKind::MAXSI:
        return IntegerAttr::get(ity, APInt::getSignedMinValue(w));
      case vector::CombiningKind::MINSI:
        return IntegerAttr::get(ity, APInt::getSignedMaxValue(w));
      case vector::CombiningKind::MAXUI:
        return IntegerAttr::get(ity, APInt::getMinValue(w));
      case vector::CombiningKind::MINUI:
        return IntegerAttr::get(ity, APInt::getMaxValue(w));
      default: return nullptr;
    }
  }
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Legality analysis (continued)
//===----------------------------------------------------------------------===//

/// Returns true if every iter_arg of \p loop is a scalar numeric type that
/// can be widened to a vector accumulator (int or float, NOT index).
static bool iterArgsAreVectorizable(scf::ForOp loop) {
  for (BlockArgument arg : loop.getRegionIterArgs())
    if (!isVectorizableElemType(arg.getType()))
      return false;
  return true;
}

/// Decide if \p loop qualifies for vectorization.
static bool isVectorizableLoop(scf::ForOp loop) {
  // ── Structural constraints ────────────────────────────────────────────────

  // Step must be the constant 1 so that VF consecutive iterations are a
  // contiguous VF-element slice of each accessed memref.
  auto stepOp = loop.getStep().getDefiningOp<arith::ConstantIndexOp>();
  if (!stepOp || stepOp.value() != 1)
    return false;

  // iter_args are allowed IFF every arg is:
  //   (a) a vectorisable scalar numeric type (int or float, not index), AND
  //   (b) its yield-driving op is a recognised reduction (add/mul/max/min).
  // Loops with index-typed, pointer-typed, or unrecognised-reduction iter_args
  // are rejected — widening them would produce incorrect results.
  if (!loop.getInitArgs().empty()) {
    if (!iterArgsAreVectorizable(loop))
      return false;
    for (unsigned i = 0; i < loop.getNumRegionIterArgs(); ++i) {
      auto kind = detectReductionKind(loop, i);
      if (!kind) return false; // unrecognised reduction pattern
    }
  }

  // Innermost loop: no nested scf.for.
  bool hasNested = false;
  loop.getBody()->walk([&](scf::ForOp nested) {
    if (nested != loop)
      hasNested = true;
  });
  if (hasNested)
    return false;

  // ── Body constraints ──────────────────────────────────────────────────────

  Value iv = loop.getInductionVar();
  Block *loopBlock = loop.getBody();
  bool hasStrideOneAccess = false; // at least one load/store on the IV dim
  bool bodyOk = true;

  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto ld = dyn_cast<memref::LoadOp>(&op)) {
      auto idxs = ld.getIndices();
      if (ivInNonLastIdx(idxs, iv, loopBlock)) { bodyOk = false; break; }
      if (!isVectorizableElemType(
              cast<MemRefType>(ld.getMemRef().getType()).getElementType())) {
        bodyOk = false; break;
      }
      if (!idxs.empty() && idxs.back() == iv) {
        hasStrideOneAccess = true;
      } else if (!idxs.empty() && ivUsedInValue(idxs.back(), iv, loopBlock)) {
        // Last index involves IV via a computation (e.g. addi(offset, iv)).
        // buildVectorizedBody would scalar-clone this load (using newIV which
        // steps by VF) and broadcast the single loaded value to all VF lanes,
        // producing wrong results. Reject the loop.
        bodyOk = false; break;
      }
      continue;
    }

    if (auto st = dyn_cast<memref::StoreOp>(&op)) {
      auto idxs = st.getIndices();
      if (ivInNonLastIdx(idxs, iv, loopBlock)) { bodyOk = false; break; }
      auto memTy = cast<MemRefType>(st.getMemRef().getType());
      if (!isVectorizableElemType(memTy.getElementType())) {
        bodyOk = false; break;
      }
      // Reject stores to GPU non-default address spaces (workgroup/shared,
      // private): vectorized stores to these spaces are not reliably lowered.
      if (auto space = memTy.getMemorySpace()) {
        if (auto as = dyn_cast<gpu::AddressSpaceAttr>(space)) {
          if (as.getValue() != gpu::AddressSpace::Global) {
            bodyOk = false; break;
          }
        } else if (auto iAttr = dyn_cast<IntegerAttr>(space)) {
          // In NVVM/CUDA, 1 is global, 0 is default (often global).
          // We allow 0 and 1.
          if (iAttr.getInt() != 0 && iAttr.getInt() != 1) {
            bodyOk = false; break;
          }
        } else {
          // non-GPU custom space — reject conservatively
          bodyOk = false; break;
        }
      }
      if (!idxs.empty() && idxs.back() == iv) {
        hasStrideOneAccess = true;
      } else if (!idxs.empty() && ivUsedInValue(idxs.back(), iv, loopBlock)) {
        // Same reasoning as for loads: a store to addi(offset, iv) cannot be
        // correctly widened to a contiguous vector.store by this pass.
        bodyOk = false; break;
      }
      continue;
    }

    // All other ops must be pure (memory-effect-free).
    if (!isMemoryEffectFree(&op)) { bodyOk = false; break; }
  }

  return bodyOk && hasStrideOneAccess;
}

//===----------------------------------------------------------------------===//
// Vectorized body builder
//===----------------------------------------------------------------------===//

/// Build the body of the vectorized loop into builder \p b, which is already
/// positioned inside a new scf.for with induction variable \p newIV and
/// (optionally) widened iter_args \p newIterArgs (vector<VF x T> per arg).
///
/// Two bookkeeping maps are maintained:
///   vecMap    – original SSA value → its vector<VF x T> counterpart
///   scalarMap – original SSA value → scalar remapping (IV + invariant loads)
///
/// iter_args handling:
///   Original iter_arg block arguments are pre-seeded into vecMap pointing at
///   the corresponding widened new iter_arg. The scf.yield at the end yields
///   the accumulated widened values back through vecMap / scalarMap.
///
/// Returns the widened iter_arg values that should be yielded by the new loop.
static void buildVectorizedBody(OpBuilder &b, Location loc,
                                 scf::ForOp orig, int64_t vf,
                                 Value newIV,
                                 ValueRange newIterArgs) {
  // ── Bookkeeping ──────────────────────────────────────────────────────────
  llvm::DenseMap<Value, Value> vecMap;
  IRMapping scalarMap;
  scalarMap.map(orig.getInductionVar(), newIV);

  // Pre-seed iter_args: original block arg → widened new iter_arg.
  for (auto [origArg, newArg] :
       llvm::zip(orig.getRegionIterArgs(), newIterArgs)) {
    vecMap[origArg] = newArg;
  }

  Value iv = orig.getInductionVar();

  // Return the vector-typed version of `v`.
  // If already in vecMap: return as-is.
  // Otherwise: fetch the scalar through scalarMap, broadcast to `vt`.
  // The broadcast is cached in vecMap to avoid duplicating the broadcast op.
  auto getVec = [&](Value v, VectorType vt) -> Value {
    auto it = vecMap.find(v);
    if (it != vecMap.end() && it->second.getType() == vt)
      return it->second;
    Value scalar = scalarMap.lookupOrDefault(v);
    Value bc = b.create<vector::BroadcastOp>(loc, vt, scalar);
    vecMap[v] = bc; // cache so repeated uses don't re-emit the broadcast
    return bc;
  };

  // ── Scan original body ───────────────────────────────────────────────────
  for (Operation &op : orig.getBody()->without_terminator()) {

    // ── memref.load ─────────────────────────────────────────────────────────
    if (auto ld = dyn_cast<memref::LoadOp>(&op)) {
      SmallVector<Value> newIdxs;
      for (Value idx : ld.getIndices())
        newIdxs.push_back(scalarMap.lookupOrDefault(idx));

      if (!ld.getIndices().empty() && ld.getIndices().back() == iv) {
        // Stride-1 load → widen to vector.load
        Type elemTy =
            cast<MemRefType>(ld.getMemRef().getType()).getElementType();
        VectorType vt = VectorType::get({vf}, elemTy);
        Value vec =
            b.create<vector::LoadOp>(loc, vt, ld.getMemRef(), newIdxs);
        vecMap[ld.getResult()] = vec;
      } else {
        // Loop-invariant load → keep scalar, record in scalarMap
        auto *cloned = b.clone(op, scalarMap);
        scalarMap.map(ld.getResult(), cloned->getResult(0));
      }
      continue;
    }

    // ── memref.store ─────────────────────────────────────────────────────────
    if (auto st = dyn_cast<memref::StoreOp>(&op)) {
      SmallVector<Value> newIdxs;
      for (Value idx : st.getIndices())
        newIdxs.push_back(scalarMap.lookupOrDefault(idx));

      if (!st.getIndices().empty() && st.getIndices().back() == iv) {
        // Stride-1 store → widen to vector.store
        Value stVal = st.getValueToStore();
        Type elemTy =
            cast<MemRefType>(st.getMemRef().getType()).getElementType();
        VectorType vt = VectorType::get({vf}, elemTy);
        // Stored value may already be vectorized or may need broadcast.
        Value vecStVal = vecMap.count(stVal) ? vecMap[stVal]
                                             : getVec(stVal, vt);
        b.create<vector::StoreOp>(loc, vecStVal, st.getMemRef(), newIdxs);
      } else {
        b.clone(op, scalarMap);
      }
      continue;
    }

    // ── Pure compute op ──────────────────────────────────────────────────────
    // Determine whether any operand has already been vectorized.
    VectorType vecTy;
    bool hasVecOperand = false;
    for (Value operand : op.getOperands()) {
      auto it = vecMap.find(operand);
      if (it != vecMap.end() && isa<VectorType>(it->second.getType())) {
        hasVecOperand = true;
        vecTy = cast<VectorType>(it->second.getType());
        break;
      }
    }

    if (hasVecOperand) {
      // Emit the same op with all operands widened to `vecTy`.
      // Scalar operands are broadcast first (cached by getVec).
      SmallVector<Value> newOperands;
      newOperands.reserve(op.getNumOperands());
      for (Value operand : op.getOperands())
        newOperands.push_back(getVec(operand, vecTy));

      // Build the vectorized op via OperationState so we can set the
      // result types explicitly.  All arith compute ops in a matmul body
      // satisfy SameOperandsAndResultType, so setting every result to vecTy
      // is correct.
      OperationState state(op.getLoc(), op.getName());
      state.addOperands(newOperands);
      for (unsigned i = 0; i < op.getNumResults(); ++i)
        state.addTypes(vecTy);
      state.addAttributes(op.getAttrs());

      Operation *newOp = b.create(state);
      for (auto [origRes, newRes] :
           llvm::zip(op.getResults(), newOp->getResults()))
        vecMap[origRes] = newRes;
    } else {
      // All-scalar op: clone with IV remapping, record scalar results.
      auto *cloned = b.clone(op, scalarMap);
      for (auto [origRes, newRes] :
           llvm::zip(op.getResults(), cloned->getResults()))
        scalarMap.map(origRes, newRes);
    }
  }

  // ── Yield ────────────────────────────────────────────────────────────────
  // For loops with iter_args: yield the final widened accumulator values.
  // We look up each original yield operand in vecMap (widened) or scalarMap
  // (scalar, broadcast to the expected vector type).
  auto yieldOp = cast<scf::YieldOp>(orig.getBody()->getTerminator());
  if (yieldOp.getNumOperands() == 0) {
    b.create<scf::YieldOp>(loc);
    return;
  }

  SmallVector<Value> yieldVals;
  yieldVals.reserve(yieldOp.getNumOperands());
  for (auto [origYield, newIterArg] :
       llvm::zip(yieldOp.getOperands(), newIterArgs)) {
    VectorType vt = cast<VectorType>(newIterArg.getType());
    auto it = vecMap.find(origYield);
    if (it != vecMap.end() && it->second.getType() == vt) {
      yieldVals.push_back(it->second);
    } else {
      // Fell back to a scalar result — broadcast to match the vector type.
      Value scalar = scalarMap.lookupOrDefault(origYield);
      yieldVals.push_back(b.create<vector::BroadcastOp>(loc, vt, scalar));
    }
  }
  b.create<scf::YieldOp>(loc, yieldVals);
}

//===----------------------------------------------------------------------===//
// Transformation driver
//===----------------------------------------------------------------------===//

/// Replace \p loop with a vectorized main loop + scalar cleanup loop.
/// Handles both no-iter_arg loops (pure memref side-effect loops) and
/// iter_arg accumulator loops (reduction patterns).
static void vectorizeLoop(scf::ForOp loop, int64_t vf) {
  OpBuilder b(loop);
  Location loc = loop.getLoc();

  Value lb   = loop.getLowerBound();
  Value ub   = loop.getUpperBound();
  Value step = loop.getStep();

  // ── Compute aligned upper bound: vub = ub - ((ub - lb) % VF) ────────────
  Value vfConst = b.create<arith::ConstantIndexOp>(loc, vf);
  Value range   = b.create<arith::SubIOp>(loc, ub, lb);
  Value rem     = b.create<arith::RemSIOp>(loc, range, vfConst);
  Value vub     = b.create<arith::SubIOp>(loc, ub, rem);
  Value vStep   = b.create<arith::ConstantIndexOp>(loc, vf);

  LLVM_DEBUG(llvm::dbgs() << "[nova-scf-loop-vectorize] vectorizing loop "
                           << "with VF=" << vf
                           << " iter_args=" << loop.getNumRegionIterArgs()
                           << "\n");

  const bool hasIterArgs = !loop.getInitArgs().empty();

  // ── Build widened iter_arg init values ───────────────────────────────────
  // For each iter_arg of scalar type T, the vectorized loop carries
  // vector<VF x T> initialised to the reduction neutral element so that the
  // horizontal reduction at the end can simply combine all lanes.
  SmallVector<Value> wideInits;         // vector<VF x T> neutral-element inits
  SmallVector<vector::CombiningKind> reductionKinds; // per iter_arg

  if (hasIterArgs) {
    for (unsigned i = 0; i < loop.getNumRegionIterArgs(); ++i) {
      Value initVal = loop.getInitArgs()[i];
      Type elemTy   = initVal.getType();
      VectorType vt = VectorType::get({vf}, elemTy);

      auto kind = detectReductionKind(loop, i);
      // If we can't detect the kind, initialise with a broadcast of the
      // original init. The horizontal reduction at the end will not apply
      // a correction — this is valid only for trivial (parallel) accumulations.
      if (!kind || !getNeutralElement(*kind, elemTy)) {
        // Fall back: broadcast original init; reduction = identity-like sum.
        // Correctness only guaranteed for ADD starting from 0.
        wideInits.push_back(b.create<vector::BroadcastOp>(loc, vt, initVal));
        reductionKinds.push_back(vector::CombiningKind::ADD);
      } else {
        TypedAttr neutralAttr = getNeutralElement(*kind, elemTy);
        Value neutralCst      = b.create<arith::ConstantOp>(loc, neutralAttr);
        wideInits.push_back(b.create<vector::BroadcastOp>(loc, vt, neutralCst));
        reductionKinds.push_back(*kind);
      }
    }
  }

  // ── Vectorized main loop: [lb, vub, VF) ──────────────────────────────────
  scf::ForOp vecLoop = b.create<scf::ForOp>(
      loc, lb, vub, vStep,
      /*iterArgs=*/ValueRange{wideInits},
      [&](OpBuilder &ib, Location il, Value newIV, ValueRange args) {
        buildVectorizedBody(ib, il, loop, vf, newIV, args);
      });

  // ── Reduce vector accumulators → scalar ──────────────────────────────────
  // After the vectorized loop each iter_arg result is a vector<VF x T>.
  // Reduce across lanes and combine with the original (scalar) initial value.
  SmallVector<Value> scalarAfterVec;
  if (hasIterArgs) {
    for (unsigned i = 0; i < loop.getNumRegionIterArgs(); ++i) {
      Value vecResult = vecLoop.getResult(i);
      Value reduced   = b.create<vector::ReductionOp>(
          loc, reductionKinds[i], vecResult);
      // Combine the reduced value with the original init using the same op.
      // For ADD:  result = reduce(vecResult) + orig_init
      // For MUL:  result = reduce(vecResult) * orig_init
      // For MAX/MIN: result = max/min(reduce, orig_init) — handled by combineScalar
      Value origInit = loop.getInitArgs()[i];
      Value combined;
      Type  elemTy   = origInit.getType();
      switch (reductionKinds[i]) {
        case vector::CombiningKind::ADD:
          combined = isa<FloatType>(elemTy)
              ? b.create<arith::AddFOp>(loc, reduced, origInit).getResult()
              : b.create<arith::AddIOp>(loc, reduced, origInit).getResult();
          break;
        case vector::CombiningKind::MUL:
          combined = isa<FloatType>(elemTy)
              ? b.create<arith::MulFOp>(loc, reduced, origInit).getResult()
              : b.create<arith::MulIOp>(loc, reduced, origInit).getResult();
          break;
        case vector::CombiningKind::MAXIMUMF:
          combined = b.create<arith::MaximumFOp>(loc, reduced, origInit);
          break;
        case vector::CombiningKind::MAXNUMF:
          combined = b.create<arith::MaxNumFOp>(loc, reduced, origInit);
          break;
        case vector::CombiningKind::MAXSI:
          combined = b.create<arith::MaxSIOp>(loc, reduced, origInit);
          break;
        case vector::CombiningKind::MAXUI:
          combined = b.create<arith::MaxUIOp>(loc, reduced, origInit);
          break;
        case vector::CombiningKind::MINIMUMF:
          combined = b.create<arith::MinimumFOp>(loc, reduced, origInit);
          break;
        case vector::CombiningKind::MINNUMF:
          combined = b.create<arith::MinNumFOp>(loc, reduced, origInit);
          break;
        case vector::CombiningKind::MINSI:
          combined = b.create<arith::MinSIOp>(loc, reduced, origInit);
          break;
        case vector::CombiningKind::MINUI:
          combined = b.create<arith::MinUIOp>(loc, reduced, origInit);
          break;
        default:
          combined = reduced; // best-effort
      }
      scalarAfterVec.push_back(combined);
    }
  }

  // ── Scalar cleanup loop: [vub, ub, 1) ────────────────────────────────────
  scf::ForOp cleanupLoop = b.create<scf::ForOp>(
      loc, vub, ub, step,
      /*iterArgs=*/ValueRange{scalarAfterVec},
      [&](OpBuilder &ib, Location il, Value newIV, ValueRange args) {
        IRMapping mp;
        mp.map(loop.getInductionVar(), newIV);
        // Map original iter_args to the cleanup loop's block args.
        for (auto [origArg, cleanupArg] :
             llvm::zip(loop.getRegionIterArgs(), args))
          mp.map(origArg, cleanupArg);
        for (Operation &op : loop.getBody()->without_terminator())
          ib.clone(op, mp);
        // Re-emit yield with remapped operands.
        auto origYield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
        SmallVector<Value> yv;
        for (Value v : origYield.getOperands())
          yv.push_back(mp.lookupOrDefault(v));
        ib.create<scf::YieldOp>(il, yv);
      });

  // Replace the original loop's results with the cleanup loop's results.
  // For no-iter_arg loops, both loops have no results — erase is safe.
  loop.replaceAllUsesWith(cleanupLoop.getResults());
  loop->erase();
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

struct NovaScfLoopVectorizePass
    : public PassWrapper<NovaScfLoopVectorizePass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NovaScfLoopVectorizePass)

  StringRef getArgument()    const final { return "nova-scf-loop-vectorize"; }
  StringRef getDescription() const final {
    return "Vectorize innermost scf.for loops (stride-1 memref accesses) "
           "using vector.load / vector.store / vector.broadcast";
  }

  explicit NovaScfLoopVectorizePass(int64_t vf = 4) : vectorFactor(vf) {}

  void runOnOperation() override {
    if (vectorFactor <= 0)
      return;

    func::FuncOp func = getOperation();

    // Collect candidates in a snapshot — vectorizeLoop erases the original op
    // so we cannot walk while mutating.
    SmallVector<scf::ForOp, 16> candidates;
    func.walk([&](scf::ForOp loop) {
      if (isVectorizableLoop(loop))
        candidates.push_back(loop);
    });

    // Process in post-order (inner loops first): after an innermost loop is
    // vectorized its parent is no longer innermost, which prevents spurious
    // re-vectorization of already-widened loops.
    for (scf::ForOp loop : llvm::reverse(candidates))
      vectorizeLoop(loop, vectorFactor);
  }

  int64_t vectorFactor;
};

} // namespace

//===----------------------------------------------------------------------===//
// Factory
//===----------------------------------------------------------------------===//

namespace mlir {
namespace nova {

std::unique_ptr<Pass> createNovaScfLoopVectorizePass(int64_t vectorFactor) {
  return std::make_unique<NovaScfLoopVectorizePass>(vectorFactor);
}

} // namespace nova
} // namespace mlir
