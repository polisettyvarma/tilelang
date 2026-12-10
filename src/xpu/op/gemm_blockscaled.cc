/*!
 * \file tl/xpu/op/gemm_blockscaled.cc
 * \brief Intel XPU instruction selection for tl.gemm_blockscaled.
 *
 * "xpu.dpas.blockscaled" (tilelang/xpu/op/gemm/gemm_dpas_blockscaled.py) runs
 * the GEMM on the fp8 / fp4 DPAS path of "xpu.dpas": the DPAS accumulate
 * each scale segment of K into an fp32 partial, which is then added to C
 * times the rows' A scale and the columns' B scale. BMG has no scaled DPAS.
 * nvfp4 (fp4 with an e4m3 scale per 16 K) scales the converted fp16
 * operands instead, which is exact.
 */

#include "op/gemm_blockscaled.h"

#include <numeric>
#include <sstream>
#include <string>

#include <tvm/arith/analyzer.h>

#include "op/utils.h"
#include "span_utils.h"
#include "support/check.h"
#include "xpu/op/gemm.h"
#include "xpu/target_utils.h"

namespace tvm {
namespace tl {
namespace xpu {

namespace {

// K per DPAS step of the fp8 / fp4 path.
constexpr int kStepK = 32;

int64_t Granularity(const GemmBlockScaledNode &op, const char *key) {
  auto value = op.annotations_.Get(key);
  CHECK(value.has_value(), ValueError)
      << "T.gemm_blockscaled needs the " << key << " annotation";
  const auto *imm = value.value().as<IntImmNode>();
  CHECK(imm != nullptr, ValueError) << key << " must be an integer";
  return imm->value;
}

bool IsScaleDtype(DataType t) {
  return t.lanes() == 1 && (t == DataType::UInt(32) || t == DataType::UInt(8) ||
                            t.is_float8_e8m0fnu() || t == DataType::Float(32) ||
                            t == DataType::Float(16) ||
                            t == DataType::BFloat(16) || t.is_float8_e4m3fn());
}

// nvfp4: fp4 with one e4m3 scale per 16 K, as CUDA's SM120 mxf4nvf4 MMA
// takes them: uint32 words of four ue4m3 bytes (or one byte per scale, or
// float8_e4m3fn). The scaled operands are exact in fp16 (|e2m1| <= 6, e4m3
// <= 448, at most 5 significant bits), so they are scaled before the DPAS.
constexpr int kNvfp4Granularity = 16;
bool IsNvfp4ScaleDtype(DataType t) {
  return t.lanes() == 1 && (t == DataType::UInt(32) || t == DataType::UInt(8) ||
                            t.is_float8_e4m3fn());
}

ffi::String SelectBlockScaledInst(const GemmBlockScaled &gemm, int block_size,
                                  const Target &target) {
  const GemmBlockScaledNode &op = *gemm.get();
  const std::string hint = SpanHintSuffix({op.a_->span, op.b_->span});
  const DataType in = op.a_->dtype;
  const bool low_precision = in.is_float8_e4m3fn() || in.is_float8_e4m3() ||
                             in.is_float8_e5m2() || in.is_float4_e2m1fn();
  CHECK(low_precision && in == op.b_->dtype, ValueError)
      << "T.gemm_blockscaled on XPU needs A and B of one fp8 (float8_e4m3fn, "
         "float8_e5m2) or fp4 (float4_e2m1fn) type, got "
      << in << " and " << op.b_->dtype << hint;
  const std::string why = DpasRejection(op, block_size, target);
  CHECK(why.empty(), ValueError)
      << "T.gemm_blockscaled " << op.m_ << "x" << op.n_ << "x" << op.k_
      << " cannot run on XPU DPAS because " << why
      << " (it has no FMA fallback)" << hint;

  // sf_layout ('rowmajor', or 'blockscaled_chunk_kmajor' for nvfp4) is
  // checked by the Python implementation.
  for (const auto &[name, region] :
       {std::pair<const char *, BufferRegion>{"SFA", op.sfaRegion_},
        std::pair<const char *, BufferRegion>{"SFB", op.sfbRegion_}}) {
    const Buffer &buf = region->buffer;
    CHECK(IsSharedBuffer(buf) || IsGlobalBuffer(buf), ValueError)
        << "T.gemm_blockscaled on XPU reads " << name
        << " from shared or global memory, got " << buf.scope() << hint;
    CHECK(IsScaleDtype(buf->dtype), ValueError)
        << "T.gemm_blockscaled on XPU takes " << name
        << " as uint32 (four e8m0 exponents, the lowest byte first; ue4m3 "
           "scales at 16 K per scale), uint8 or float8_e8m0fnu (one e8m0 "
           "exponent), or float32 / float16 / bfloat16 / float8_e4m3fn "
           "values, got "
        << buf->dtype << hint;
    CHECK_GE(region->region.size(), 2, ValueError)
        << name << " needs a row and a K dimension" << hint;
  }

  const int64_t gran_a = Granularity(op, "sf_a_granularity_k");
  const int64_t gran_b = Granularity(op, "sf_b_granularity_k");
  arith::Analyzer analyzer;
  if (gran_a == kNvfp4Granularity || gran_b == kNvfp4Granularity) {
    CHECK(in.is_float4_e2m1fn() && gran_a == gran_b, ValueError)
        << "T.gemm_blockscaled on XPU takes 16 K per scale only for nvfp4: "
           "float4_e2m1fn A and B, both with sf_*_granularity_k=16, got "
        << in << ", " << gran_a << " and " << gran_b << hint;
    for (const auto &[name, region] :
         {std::pair<const char *, BufferRegion>{"SFA", op.sfaRegion_},
          std::pair<const char *, BufferRegion>{"SFB", op.sfbRegion_}}) {
      CHECK(IsNvfp4ScaleDtype(region->buffer->dtype), ValueError)
          << "nvfp4 T.gemm_blockscaled takes " << name
          << " as uint32 (four ue4m3 bytes, the lowest first), uint8 (one "
             "ue4m3 byte) or float8_e4m3fn, got "
          << region->buffer->dtype << hint;
    }
    CHECK(analyzer.CanProveEqual(
              floormod(op.sfKStart_,
                       IntImm(op.sfKStart_.dtype(), kNvfp4Granularity)),
              0),
          ValueError)
        << "T.gemm_blockscaled on XPU needs k_start (" << op.sfKStart_
        << ") to be a multiple of " << kNvfp4Granularity << hint;
    return ffi::String(kXPUDPASBlockScaled);
  }
  CHECK(gran_a > 0 && gran_b > 0 && gran_a % kStepK == 0 &&
            gran_b % kStepK == 0,
        ValueError)
      << "T.gemm_blockscaled on XPU needs scale granularities that are "
         "multiples of "
      << kStepK
      << " (the DPAS K step), or 16 for nvfp4, got "
         "sf_a_granularity_k="
      << gran_a << ", sf_b_granularity_k=" << gran_b << hint;
  // The partial accumulator covers K ranges inside one A and one B scale
  // block: segments of `segment` K, starting at multiples of it.
  const int64_t segment = std::gcd(std::gcd(gran_a, gran_b), op.k_);
  CHECK(segment % kStepK == 0, ValueError)
      << "T.gemm_blockscaled on XPU needs K (" << op.k_
      << ") and the scale granularities to share a multiple of " << kStepK
      << hint;
  CHECK(analyzer.CanProveEqual(
            floormod(op.sfKStart_, IntImm(op.sfKStart_.dtype(), segment)), 0),
        ValueError)
      << "T.gemm_blockscaled on XPU needs k_start (" << op.sfKStart_
      << ") to be a multiple of " << segment
      << ", so that no DPAS step spans two scale blocks" << hint;
  return ffi::String(kXPUDPASBlockScaled);
}

bool RegisterXPUGemmBlockScaled() {
  RegisterGemmBlockScaledImpl(GemmBlockScaledImpl{
      "xpu.GemmBlockScaled",
      TargetIsXPU,
      SelectBlockScaledInst,
  });
  return true;
}

const bool xpu_gemm_blockscaled_registered = RegisterXPUGemmBlockScaled();

} // namespace

} // namespace xpu
} // namespace tl
} // namespace tvm
