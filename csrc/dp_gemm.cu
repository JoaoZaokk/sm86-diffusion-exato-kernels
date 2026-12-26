// Fase 2 (30/10/2026): GEMM INT8 data-parallel (CUTLASS 2.x, Sm80, IMMA 16x8x32) com o MESMO epilogo do comfy_kitchen
// 0.2.35 (bf16( (acc_i32 * x_scale[m]) * w_scale[n] )), mas com swizzle Identity em vez de LeanStreamK.
// Compilar isolado (so este kernel), carregar via ctypes. Sem torch.
#include <cstdio>
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"

using namespace cute;
using EA = int8_t; using EB = int8_t; using EC = cutlass::bfloat16_t; using Acc = int32_t; using Cmp = float;
using LA = cutlass::layout::RowMajor; using LB = cutlass::layout::ColumnMajor; using LC = cutlass::layout::RowMajor;
constexpr int AlA = 16, AlB = 16, AlC = 8;

template <int TBM, int TBN, int TBK, int WM, int WN, int ST, int SW, int ORDER, int MINBLK>
struct Cfg {
  using TB = cutlass::gemm::GemmShape<TBM, TBN, TBK>;
  using WP = cutlass::gemm::GemmShape<WM, WN, TBK>;
  using IS = cutlass::gemm::GemmShape<16, 8, 32>;
  using Map = cutlass::epilogue::threadblock::OutputTileThreadLayout<TB, WP, EC, AlC, 1>;
  using AccF = cutlass::epilogue::threadblock::VisitorAccFetch;
  using ColB = cutlass::epilogue::threadblock::VisitorColBroadcast<Map, float, cute::Stride<_1, _0, int32_t>>;
  using RowB = cutlass::epilogue::threadblock::VisitorRowBroadcast<Map, float, cute::Stride<_0, _1, int32_t>>;
  using Mul = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using E0 = cutlass::epilogue::threadblock::Sm80EVT<Mul, AccF, typename std::conditional<ORDER == 0, ColB, RowB>::type>;
  using E1 = cutlass::epilogue::threadblock::Sm80EVT<Mul, E0, typename std::conditional<ORDER == 0, RowB, ColB>::type>;
  using D = cutlass::epilogue::threadblock::VisitorAuxStore<Map, EC, cutlass::FloatRoundStyle::round_to_nearest, cute::Stride<int64_t, _1, int64_t>>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<D, E1>;
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      EA, LA, cutlass::ComplexTransform::kNone, AlA, EB, LB, cutlass::ComplexTransform::kNone, AlB, EC, LC, AlC, Acc, Cmp,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WP, IS, EVT,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SW>, ST, cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  static int fill_and_run(const void* A, const void* B, const float* xs, const float* ws, void* Dp, int M, int N, int K, void* stream) {
    typename ColB::Arguments colA{xs, 0.f, {_1{}, _0{}, int32_t(M)}};
    typename RowB::Arguments rowA{ws, 0.f, {_0{}, _1{}, int32_t(N)}};
    typename D::Arguments dA{reinterpret_cast<EC*>(Dp), {int64_t(N), _1{}, int64_t(M) * N}};
    auto mk = [&]() {
      if constexpr (ORDER == 0) return typename EVT::Arguments{{{{}, colA, {}}, rowA, {}}, dA};
      else return typename EVT::Arguments{{{{}, rowA, {}}, colA, {}}, dA};
    };
    typename EVT::Arguments cb = mk();
    typename Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K}, 1, cb, A, B, nullptr, nullptr,
                                  int64_t(M) * K, int64_t(N) * K, 0, 0, int64_t(K), int64_t(K), 0, 0);
    Gemm op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return 2;
    if (op.initialize(args, nullptr, (cudaStream_t)stream) != cutlass::Status::kSuccess) return 3;
    return op.run((cudaStream_t)stream) == cutlass::Status::kSuccess ? 0 : 4;
  }
};

#define ENTRY(name, ...) extern "C" int name(const void* A, const void* B, const float* xs, const float* ws, void* D, int M, int N, int K, void* s) { return Cfg<__VA_ARGS__>::fill_and_run(A, B, xs, ws, D, M, N, K, s); }
// TBM TBN TBK WM WN ST SW ORDER
ENTRY(dp_128x256x64_s3_sw1, 128, 256, 64, 64, 64, 3, 1, 0, 1)
ENTRY(dp_128x256x64_s3_sw2, 128, 256, 64, 64, 64, 3, 2, 0, 1)
ENTRY(dp_128x256x64_s3_sw4, 128, 256, 64, 64, 64, 3, 4, 0, 1)
ENTRY(dp_128x256x64_s3_sw8, 128, 256, 64, 64, 64, 3, 8, 0, 1)
ENTRY(dp_128x256x64_s4_sw4, 128, 256, 64, 64, 64, 4, 4, 0, 1)
ENTRY(dp_128x128x64_s4_sw4, 128, 128, 64, 64, 64, 4, 4, 0, 1)
ENTRY(dp_128x256x64_s3_sw4_o1, 128, 256, 64, 64, 64, 3, 4, 1, 1)

// ---- variante com residual fundido: out = bf16( res + rs[n] * bf16( (acc*xs[m]) * ws[n] ) )  (== torch.addcmul eager; medido
// bit a bit contra cutlass_int8_dequant_residual do ck em formula_res.py)
template <int TBM, int TBN, int TBK, int WM, int WN, int ST, int SW>
struct CfgR {
  using TB = cutlass::gemm::GemmShape<TBM, TBN, TBK>;
  using WP = cutlass::gemm::GemmShape<WM, WN, TBK>;
  using IS = cutlass::gemm::GemmShape<16, 8, 32>;
  using Map = cutlass::epilogue::threadblock::OutputTileThreadLayout<TB, WP, EC, AlC, 1>;
  using AccF = cutlass::epilogue::threadblock::VisitorAccFetch;
  using ColB = cutlass::epilogue::threadblock::VisitorColBroadcast<Map, float, cute::Stride<_1, _0, int32_t>>;
  using RowB = cutlass::epilogue::threadblock::VisitorRowBroadcast<Map, float, cute::Stride<_0, _1, int32_t>>;
  using RowS = cutlass::epilogue::threadblock::VisitorRowBroadcast<Map, EC, cute::Stride<_0, _1, int32_t>>;
  using Res = cutlass::epilogue::threadblock::VisitorAuxLoad<Map, EC, cute::Stride<int64_t, _1, int64_t>>;
  using Mul = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using MulB = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, EC, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Fma = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiply_add, EC, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using E0 = cutlass::epilogue::threadblock::Sm80EVT<Mul, AccF, ColB>;
  using Y = cutlass::epilogue::threadblock::Sm80EVT<MulB, E0, RowB>;       // bf16(y)
  using E2 = cutlass::epilogue::threadblock::Sm80EVT<Fma, RowS, Y, Res>;    // rs * y16 + res
  using D = cutlass::epilogue::threadblock::VisitorAuxStore<Map, EC, cutlass::FloatRoundStyle::round_to_nearest, cute::Stride<int64_t, _1, int64_t>>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<D, E2>;
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      EA, LA, cutlass::ComplexTransform::kNone, AlA, EB, LB, cutlass::ComplexTransform::kNone, AlB, EC, LC, AlC, Acc, Cmp,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WP, IS, EVT,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SW>, ST, cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  static int run(const void* A, const void* B, const float* xs, const float* ws, const void* rs, const void* res, void* Dp,
                 int M, int N, int K, void* stream) {
    typename ColB::Arguments colA{xs, 0.f, {_1{}, _0{}, int32_t(M)}};
    typename RowB::Arguments rowA{ws, 0.f, {_0{}, _1{}, int32_t(N)}};
    typename RowS::Arguments rsA{reinterpret_cast<EC const*>(rs), EC(0.f), {_0{}, _1{}, int32_t(N)}};
    typename Res::Arguments resA{reinterpret_cast<EC*>(const_cast<void*>(res)), EC(0.f), {int64_t(N), _1{}, int64_t(M) * N}};
    typename D::Arguments dA{reinterpret_cast<EC*>(Dp), {int64_t(N), _1{}, int64_t(M) * N}};
    typename EVT::Arguments cb{{rsA, {{{}, colA, {}}, rowA, {}}, resA, {}}, dA};
    typename Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K}, 1, cb, A, B, nullptr, nullptr,
                                  int64_t(M) * K, int64_t(N) * K, 0, 0, int64_t(K), int64_t(K), 0, 0);
    Gemm op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return 2;
    if (op.initialize(args, nullptr, (cudaStream_t)stream) != cutlass::Status::kSuccess) return 3;
    return op.run((cudaStream_t)stream) == cutlass::Status::kSuccess ? 0 : 4;
  }
};
#define ENTRYR(name, ...) extern "C" int name(const void* A, const void* B, const float* xs, const float* ws, const void* rs, const void* res, void* D, int M, int N, int K, void* s) { return CfgR<__VA_ARGS__>::run(A, B, xs, ws, rs, res, D, M, N, K, s); }
ENTRYR(dpr_128x256x64_s3_sw8, 128, 256, 64, 64, 64, 3, 8)
ENTRYR(dpr_128x256x64_s3_sw4, 128, 256, 64, 64, 64, 3, 4)
ENTRYR(dpr_128x256x64_s3_sw16, 128, 256, 64, 64, 64, 3, 16)
ENTRY(dp_128x256x64_s3_sw16, 128, 256, 64, 64, 64, 3, 16, 0, 1)
