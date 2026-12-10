/*!
 * \file tl/xpu/codegen/intrin_rule_xpu.cc
 * \brief Intrinsic lowering rules for Intel XPU.
 *
 * Device-only SPIR-V builds cannot link the SYCL device libraries that back
 * the C math functions (expf, ...), so every math intrinsic is mapped onto a
 * tl:: wrapper from tl_templates/xpu/common.h, which calls the SPIR-V
 * built-ins (sycl::exp, ...). The wrappers are scalar; vector calls are
 * emitted lane by lane by CodeGenTileLangXPU::PrintCallExtern.
 */
#include <tvm/ir/cast.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/op_attr_types.h>

#include <string>

#include "support/check.h"

namespace tvm {
namespace codegen {
namespace intrin {

using tirx::FLowerIntrinsic;
using namespace tirx;

namespace {

bool IsXPUMathType(DataType t) {
  return t.is_float() || t.is_bfloat16() || t.is_int() || t.is_uint();
}

PrimExpr MakeExternCall(const CallNode *call, const std::string &name) {
  ffi::Array<PrimExpr> args = {StringImm(name)};
  for (const auto &arg : call->args) {
    args.push_back(arg);
  }
  return Call(call->dtype, builtin::call_pure_extern(), args,
              call->annotations);
}

/*! \brief Lower tirx.<name> to tl::<name>. */
template <bool dtype_from_arg> PrimExpr DispatchXPUMath(const PrimExpr &e) {
  const CallNode *call = e.as<CallNode>();
  TVM_FFI_ICHECK(call != nullptr);
  DataType t = dtype_from_arg ? call->args[0].dtype() : call->dtype;
  if (!IsXPUMathType(t.element_of())) {
    return e;
  }
  const OpNode *op = call->op.as<OpNode>();
  TVM_FFI_ICHECK(op != nullptr);
  return MakeExternCall(call, "tl::" + std::string(op->name.substr(5)));
}

/*! \brief Lower tl.__<name> to tl::fast_<name> (sycl::native::<name>). */
PrimExpr DispatchXPUFastMath(const PrimExpr &e) {
  const CallNode *call = e.as<CallNode>();
  TVM_FFI_ICHECK(call != nullptr);
  const OpNode *op = call->op.as<OpNode>();
  TVM_FFI_ICHECK(op != nullptr);
  TVM_FFI_ICHECK_EQ(op->name.substr(0, 5), "tl.__");
  return MakeExternCall(call, "tl::fast_" + std::string(op->name.substr(5)));
}

/*! \brief Lower tl.ieee_<op>(args..., mode), tl.fma and tl.fmul to
 * tl::ieee_<op><tl::Round::mode>(args...) (tl_templates/xpu/common.h).
 * float32 and float64 take every rounding mode, float16 and bfloat16 only
 * round-to-nearest, as on CUDA.
 */
PrimExpr DispatchXPUIEEE(const PrimExpr &e) {
  const CallNode *call = e.as<CallNode>();
  TVM_FFI_ICHECK(call != nullptr);
  const OpNode *op = call->op.as<OpNode>();
  TVM_FFI_ICHECK(op != nullptr);
  std::string name = std::string(op->name);
  ffi::Array<PrimExpr> operands(call->args.begin(), call->args.end());
  std::string mode = "rn";
  if (name == "tl.fma") {
    name = "ieee_fmaf";
  } else if (name == "tl.fmul") {
    name = "ieee_mul";
  } else {
    name = name.substr(3);
    if (name != "ieee_frsqrt") {
      const auto *imm = operands.back().as<StringImmNode>();
      TVM_FFI_ICHECK(imm != nullptr)
          << name << " takes a constant rounding mode";
      mode = imm->value;
      operands.pop_back();
    }
  }
  const DataType t = call->dtype.element_of();
  TVM_FFI_CHECK(t.is_float() || t.is_bfloat16(), ValueError)
      << "T." << name << " needs floating-point operands, got " << call->dtype;
  const bool narrow = t.is_float16() || t.is_bfloat16();
  TVM_FFI_CHECK(mode == "rn" || !narrow, ValueError)
      << "IEEE " << name << " with rounding mode '" << mode
      << "' is not supported for float16/bfloat16. Only rounding mode 'rn' "
         "is available for half precision.";
  TVM_FFI_CHECK(!(name == "ieee_frsqrt" && t.bits() == 64), ValueError)
      << "IEEE frsqrt is not supported for float64. Use ieee_fsqrt followed "
         "by ieee_frcp as a workaround.";
  ffi::Array<PrimExpr> args = {
      StringImm("tl::" + name + "<tl::Round::" + mode + ">")};
  for (const PrimExpr &operand : operands) {
    args.push_back(operand);
  }
  return Call(call->dtype, builtin::call_pure_extern(), args,
              call->annotations);
}

/*! \brief Lower tl.round_ties_away_from_zero(x) to tl::round_ties_away(x);
 * integers are already integral. */
PrimExpr DispatchXPURoundTiesAway(const PrimExpr &e) {
  const CallNode *call = e.as<CallNode>();
  TVM_FFI_ICHECK(call != nullptr && call->args.size() == 1U);
  const DataType t = call->dtype;
  if (t.is_int() || t.is_uint() || t.is_bool()) {
    return call->args[0];
  }
  return MakeExternCall(call, "tl::round_ties_away");
}

/*! \brief Lower tl.pow_of_int(x, n) to tl::pow_of_int<n>(x). */
PrimExpr DispatchXPUPowOfInt(const PrimExpr &e) {
  const CallNode *call = e.as<CallNode>();
  TVM_FFI_ICHECK(call != nullptr && call->args.size() == 2U);
  const auto *n = call->args[1].as<IntImmNode>();
  TVM_FFI_CHECK(n != nullptr, ValueError)
      << "T.pow_of_int needs a constant integer exponent";
  return Call(call->dtype, builtin::call_pure_extern(),
              {StringImm("tl::pow_of_int<" + std::to_string(n->value) + ">"),
               call->args[0]});
}

/*! \brief Lower tl.any_of / tl.all_of(ptr, n) to tl::Any / tl::All(ptr, n). */
template <bool all> PrimExpr DispatchXPUAnyAll(const PrimExpr &e) {
  const CallNode *call = e.as<CallNode>();
  TVM_FFI_ICHECK(call != nullptr && call->args.size() == 2U)
      << "tl.any_of / tl.all_of expects (buffer pointer, element count)";
  return Call(
      DataType::Bool(), builtin::call_extern(),
      {StringImm(all ? "tl::All" : "tl::Any"), call->args[0], call->args[1]});
}

/*! \brief Lower tirx.tvm_warp_shuffle{,_down,_up}(mask, value, lane or
 * delta, width, warp_size) to tl::shfl{,_down,_up}(value, lane or delta,
 * width). Sub-group shuffles take no lane mask.
 */
PrimExpr DispatchXPUWarpShuffle(const PrimExpr &e) {
  const CallNode *call = e.as<CallNode>();
  TVM_FFI_ICHECK(call != nullptr && call->args.size() == 5U);
  const char *name = "tl::shfl";
  if (call->op.same_as(builtin::tvm_warp_shuffle_down())) {
    name = "tl::shfl_down";
  } else if (call->op.same_as(builtin::tvm_warp_shuffle_up())) {
    name = "tl::shfl_up";
  } else {
    TVM_FFI_ICHECK(call->op.same_as(builtin::tvm_warp_shuffle()));
  }
  return Call(call->dtype, builtin::call_extern(),
              {StringImm(name), call->args[1], call->args[2], call->args[3]});
}

PrimExpr DispatchXPUWarpActiveMask(const PrimExpr &e) {
  const CallNode *call = e.as<CallNode>();
  TVM_FFI_ICHECK(call != nullptr);
  return Cast(call->dtype, Call(DataType::UInt(64), builtin::call_extern(),
                                {StringImm("tl::activemask")}));
}

} // namespace

TVM_REGISTER_OP("tirx.tvm_warp_shuffle")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUWarpShuffle);

TVM_REGISTER_OP("tirx.tvm_warp_shuffle_down")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUWarpShuffle);

TVM_REGISTER_OP("tirx.tvm_warp_shuffle_up")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUWarpShuffle);

TVM_REGISTER_OP("tirx.tvm_warp_activemask")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic",
                               DispatchXPUWarpActiveMask);

TVM_REGISTER_OP("tl.any_of")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUAnyAll<false>);

TVM_REGISTER_OP("tl.all_of")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUAnyAll<true>);

TVM_REGISTER_OP("tirx.exp")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.exp2")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.exp10")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.erf")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.log")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.log2")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.log10")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.log1p")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.tanh")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.tan")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.trunc")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.atan")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.atanh")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.atan2")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.cos")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.acos")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.cosh")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.acosh")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.sin")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.asin")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.sinh")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.asinh")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.hypot")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.nextafter")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.copysign")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.ldexp")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.sqrt")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.floor")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.ceil")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.round")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.nearbyint")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.pow")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.rsqrt")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.fabs")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.fmod")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<false>);

TVM_REGISTER_OP("tirx.isnan")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<true>);

TVM_REGISTER_OP("tirx.isinf")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<true>);

TVM_REGISTER_OP("tirx.isfinite")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<true>);

TVM_REGISTER_OP("tirx.clz")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<true>);

TVM_REGISTER_OP("tirx.popcount")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUMath<true>);

TVM_REGISTER_OP("tl.__exp")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUFastMath);

TVM_REGISTER_OP("tl.__exp10")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUFastMath);

TVM_REGISTER_OP("tl.__log")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUFastMath);

TVM_REGISTER_OP("tl.__log2")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUFastMath);

TVM_REGISTER_OP("tl.__log10")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUFastMath);

TVM_REGISTER_OP("tl.__tan")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUFastMath);

TVM_REGISTER_OP("tl.__cos")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUFastMath);

TVM_REGISTER_OP("tl.__sin")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUFastMath);

TVM_REGISTER_OP("tl.fast_rcp")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", [](const PrimExpr &e) {
      // As on CUDA, an approximate float32 reciprocal only.
      TVM_FFI_CHECK(e.dtype().element_of() == DataType::Float(32), ValueError)
          << "T.fast_rcp supports float32 only, not " << e.dtype();
      return MakeExternCall(e.as<CallNode>(), "tl::fast_rcp");
    });

TVM_REGISTER_OP("tl.clamp_symmetric")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", [](const PrimExpr &e) {
      const DataType t = e.dtype().element_of();
      TVM_FFI_CHECK(t == DataType::Float(32) || t.is_float16() ||
                        t.is_bfloat16(),
                    ValueError)
          << "T.clamp_symmetric requires float16, bfloat16, or float32 "
             "operands, not "
          << e.dtype();
      return MakeExternCall(e.as<CallNode>(), "tl::clamp_symmetric");
    });

TVM_REGISTER_OP("tl.round_ties_away_from_zero")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPURoundTiesAway);

TVM_REGISTER_OP("tl.pow_of_int")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUPowOfInt);

TVM_REGISTER_OP("tl.fma").set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic",
                                                    DispatchXPUIEEE);

TVM_REGISTER_OP("tl.fmul").set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic",
                                                     DispatchXPUIEEE);

TVM_REGISTER_OP("tl.ieee_add")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUIEEE);

TVM_REGISTER_OP("tl.ieee_sub")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUIEEE);

TVM_REGISTER_OP("tl.ieee_mul")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUIEEE);

TVM_REGISTER_OP("tl.ieee_fmaf")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUIEEE);

TVM_REGISTER_OP("tl.ieee_frcp")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUIEEE);

TVM_REGISTER_OP("tl.ieee_fsqrt")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUIEEE);

TVM_REGISTER_OP("tl.ieee_frsqrt")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUIEEE);

TVM_REGISTER_OP("tl.ieee_fdiv")
    .set_attr<FLowerIntrinsic>("xpu.FLowerIntrinsic", DispatchXPUIEEE);

} // namespace intrin
} // namespace codegen
} // namespace tvm
