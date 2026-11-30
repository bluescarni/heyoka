// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#ifndef HEYOKA_DETAIL_LLVM_HELPERS_HPP
#define HEYOKA_DETAIL_LLVM_HELPERS_HPP

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <source_location>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include <heyoka/config.hpp>
#include <heyoka/detail/fwd_decl.hpp>
#include <heyoka/detail/llvm_fwd.hpp>
#include <heyoka/detail/visibility.hpp>

HEYOKA_BEGIN_NAMESPACE

namespace detail
{

// Type-related helpers.
HEYOKA_DLL_PUBLIC llvm::Type *to_external_llvm_type_impl(llvm::LLVMContext &, const std::type_info &, bool);
template <typename T>
HEYOKA_DLL_PUBLIC llvm::Type *to_internal_llvm_type(llvm_state &, long long = 0);
template <typename T>
HEYOKA_DLL_PUBLIC llvm::Type *internal_llvm_type_like(llvm_state &, const T &);
HEYOKA_DLL_PUBLIC llvm::Type *make_external_llvm_type(llvm::Type *);
HEYOKA_DLL_PUBLIC llvm::Type *make_vector_type(llvm::Type *, std::uint32_t);
HEYOKA_DLL_PUBLIC std::string llvm_mangle_type(llvm::Type *);
HEYOKA_DLL_PUBLIC llvm::Type *llvm_clone_type(llvm_state &, llvm::Type *);
HEYOKA_DLL_PUBLIC std::uint32_t get_vector_size(const llvm::Value *);
HEYOKA_DLL_PUBLIC std::uint32_t get_vector_size(const llvm::Type *);
HEYOKA_DLL_PUBLIC std::uint64_t get_alignment(const llvm::Module &, llvm::Type *);
std::uint32_t gl_arr_size(llvm::Value *);
HEYOKA_DLL_PUBLIC std::uint64_t get_size(const llvm::Module &, llvm::Type *);
HEYOKA_DLL_PUBLIC llvm::Value *to_size_t(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC std::string llvm_type_name(const llvm::Type *);
bool llvm_is_ieee_like_fp(const llvm::Type *);

// Helper to fetch the external llvm type corresponding to the C++ type T.
//
// The external type is the type to be used in llvm when interfacing with the world
// outside JIT compiled code (e.g., when accessing in JITted code data which
// was created in C++). The external type must be identical (in terms
// of size, alignment and, for structures, layout) to the corresponding C++ type.
//
// In case no llvm type can be associated to T, if err_throw is true, an exception
// will be thrown, otherwise nullptr will be returned.
template <typename T>
llvm::Type *to_external_llvm_type(llvm::LLVMContext &c, bool err_throw = true)
{
    return to_external_llvm_type_impl(c, typeid(T), err_throw);
}

[[nodiscard]] HEYOKA_DLL_PUBLIC llvm::Value *llvm_unsigned_gep(ir_builder &, llvm::Type *, llvm::Value *,
                                                               llvm::ArrayRef<llvm::Value *>);

HEYOKA_DLL_PUBLIC llvm::Value *load_vector_from_memory(ir_builder &, llvm::Type *, llvm::Value *, std::uint32_t);
HEYOKA_DLL_PUBLIC llvm::Value *ext_load_vector_from_memory(llvm_state &, llvm::Type *, llvm::Value *, std::uint32_t);

llvm::Value *gather_vector_from_memory(ir_builder &, llvm::Type *, llvm::Value *);
llvm::Value *ext_gather_vector_from_memory(llvm_state &, llvm::Type *, llvm::Value *);

HEYOKA_DLL_PUBLIC void store_vector_to_memory(ir_builder &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC void ext_store_vector_to_memory(llvm_state &, llvm::Value *, llvm::Value *);

HEYOKA_DLL_PUBLIC llvm::Value *vector_splat(ir_builder &, llvm::Value *, std::uint32_t);

HEYOKA_DLL_PUBLIC std::vector<llvm::Value *> vector_to_scalars(ir_builder &, llvm::Value *);

HEYOKA_DLL_PUBLIC llvm::Value *scalars_to_vector(ir_builder &, const std::vector<llvm::Value *> &);

HEYOKA_DLL_PUBLIC llvm::CallInst *llvm_invoke_external(llvm_state &, const std::string &, llvm::Type *,
                                                       const std::vector<llvm::Value *> &);
HEYOKA_DLL_PUBLIC llvm::CallInst *llvm_invoke_external(llvm_state &, const std::string &, llvm::Type *,
                                                       const std::vector<llvm::Value *> &, const llvm::AttributeList &);
llvm::CallInst *llvm_invoke_intrinsic(ir_builder &, const std::string &, const std::vector<llvm::Type *> &,
                                      const std::vector<llvm::Value *> &);

HEYOKA_DLL_PUBLIC void llvm_assert(llvm_state &, llvm::Value *, std::source_location = std::source_location::current());

HEYOKA_DLL_PUBLIC llvm::Value *llvm_entry_alloca(llvm_state &, llvm::Type *);

void llvm_add_no_capture_argattr(llvm_state &, llvm::Argument *);

HEYOKA_DLL_PUBLIC llvm::Value *llvm_ui_to_fp(llvm_state &, llvm::Value *, llvm::Type *);

llvm::Value *llvm_math_intr(llvm_state &, const std::string &,
#if defined(HEYOKA_HAVE_REAL128)
                            const std::string &,
#endif
                            const std::string &, const std::vector<llvm::Value *> &);
llvm::Value *llvm_math_cmath(llvm_state &, const std::string &, const std::vector<llvm::Value *> &);
llvm::Value *llvm_math_ir_defined(llvm_state &, const std::string &, const std::vector<llvm::Value *> &);

HEYOKA_DLL_PUBLIC llvm::Constant *llvm_constantfp(llvm_state &, llvm::Type *, double);

// Arithmetic.
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fadd(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fsub(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fmul(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fdiv(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fneg(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fma(llvm_state &, llvm::Value *, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_square(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_abs(llvm_state &, llvm::Value *);

// Comparisons.
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_ult(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_uge(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_ule(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_oge(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_ole(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_olt(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_ogt(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_oeq(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_one(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_une(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fcmp_ord(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_fnz(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_min(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_max(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_min_nan(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_max_nan(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_sgn(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_is_finite(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_is_natural(llvm_state &, llvm::Value *);

// Math functions.
HEYOKA_DLL_PUBLIC llvm::Value *llvm_floor(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_trunc(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_atan2(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_exp(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_expm1(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_acos(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_acosh(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_asin(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_asinh(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_atan(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_atanh(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_cos(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_sin(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_cosh(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_erf(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_erfc(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_log(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_log1p(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_sigmoid(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_sinh(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_sqrt(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_tan(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_tanh(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_pow(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_combined_sin(llvm_state &, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_combined_cos(llvm_state &, llvm::Value *);

// Primitives for double-length arithmetic.
HEYOKA_DLL_PUBLIC std::pair<llvm::Value *, llvm::Value *> llvm_eft_product(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC std::pair<llvm::Value *, llvm::Value *> llvm_dl_add(llvm_state &, llvm::Value *, llvm::Value *,
                                                                      llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC std::pair<llvm::Value *, llvm::Value *> llvm_dl_sub(llvm_state &, llvm::Value *, llvm::Value *,
                                                                      llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC std::pair<llvm::Value *, llvm::Value *> llvm_dl_mul(llvm_state &, llvm::Value *, llvm::Value *,
                                                                      llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC std::pair<llvm::Value *, llvm::Value *> llvm_dl_div(llvm_state &, llvm::Value *, llvm::Value *,
                                                                      llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC std::pair<llvm::Value *, llvm::Value *> llvm_dl_floor(llvm_state &, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC std::pair<llvm::Value *, llvm::Value *> llvm_dl_modulus(llvm_state &, llvm::Value *, llvm::Value *,
                                                                          llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_dl_lt(llvm_state &, llvm::Value *, llvm::Value *, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *llvm_dl_gt(llvm_state &, llvm::Value *, llvm::Value *, llvm::Value *, llvm::Value *);

// RAII guard for interval arithmetic functions.
//
// Interval arithmetic requires using non-default rounding modes for floating-point operations. In LLVM this can be
// achieved portably for builtin floating-point types via constrained floating-point intrinsics combined with rounding
// mode switching at runtime. See:
//
// https://llvm.org/docs/LangRef.html#constrainedfp
//
// Due to the way LLVM's constrained floating-point intrinsics work, algorithms employing interval arithmetic must be
// implemented in separate functions with a specific setup for the function attributes and the floating-point
// environment. This class encapsulates the details of such setup, and offers a set of functions implementing basic
// building blocks for interval arithmetic.
//
// A guard must be created before adding any code to the function, right after the creation of the entry block. The
// constructor takes care of setting up the function attributes, the IR builder's floating-point settings and the
// rounding mode. The finalise() function takes care of restoring the original rounding mode at function exit and it
// must thus be called before *every* return statement. The guard itself must be destroyed immediately after code
// generation for the function has finished, with the destructor taking care of restoring the IR builder's original
// floating-point settings. No code for other functions may be generated while the guard is alive (i.e., any function
// invoked from the function must be created before the guard). There are exceptions to this rule, e.g., the wrapper
// functions generated internally by the mppp::real helpers, which contain no floating-point instructions and are thus
// unaffected by the guard's settings. In general, all floating-point operations in an interval arithmetic function
// (including the non-rounding ones, such as comparisons, negation and absolute value) should be performed via the
// member functions of this class, in order to minimise the risk that the guard's settings leak into non-interval
// functions.
class HEYOKA_DLL_PUBLIC [[nodiscard]] llvm_ival_guard
{
    struct impl;
    std::unique_ptr<impl> m_impl;

public:
    explicit llvm_ival_guard(llvm_state &, llvm::Function *, llvm::Type *);
    llvm_ival_guard(const llvm_ival_guard &) = delete;
    llvm_ival_guard(llvm_ival_guard &&) noexcept = delete;
    llvm_ival_guard &operator=(const llvm_ival_guard &) = delete;
    llvm_ival_guard &operator=(llvm_ival_guard &&) noexcept = delete;
    ~llvm_ival_guard();

    [[nodiscard]] llvm::Type *get_val_t() const;
    [[nodiscard]] llvm::Type *get_ival_t() const;
    [[nodiscard]] llvm_state &get_state() const;

    void finalise() const;

    // NOTE: the following functions assume that input interval arguments are always valid intervals, that is, no NaN
    // bounds, not [-inf, -inf] or [+inf, +inf], and with the lower bound not greater than the upper bound. The interval
    // return values are also guaranteed to be valid, provided that the preconditions of the functions are satisfied.
    [[nodiscard]] llvm::Value *ival_construct(llvm::Value *, llvm::Value *) const;
    [[nodiscard]] std::pair<llvm::Value *, llvm::Value *> ival_extract(llvm::Value *) const;

    [[nodiscard]] llvm::Value *val_neg(llvm::Value *) const;
    [[nodiscard]] llvm::Value *val_abs(llvm::Value *) const;
    [[nodiscard]] llvm::Value *val_fma_up(llvm::Value *, llvm::Value *, llvm::Value *) const;
    [[nodiscard]] llvm::Value *ival_add(llvm::Value *, llvm::Value *) const;
    [[nodiscard]] llvm::Value *ival_mul_nn_val(llvm::Value *, llvm::Value *) const;
    [[nodiscard]] llvm::Value *ival_mul_nn_val_add(llvm::Value *, llvm::Value *, llvm::Value *) const;
    [[nodiscard]] llvm::Value *ival_mul_nn_ival_add(llvm::Value *, llvm::Value *, llvm::Value *) const;
    [[nodiscard]] llvm::Value *ival_mul_zlb_add_val(llvm::Value *, llvm::Value *, llvm::Value *) const;
    [[nodiscard]] llvm::Value *val_mul_nn_ival(llvm::Value *, llvm::Value *) const;
    [[nodiscard]] llvm::Value *ival_div_pos_val(llvm::Value *, llvm::Value *) const;
    [[nodiscard]] llvm::Value *ival_div_pos_ival(llvm::Value *, llvm::Value *) const;

    [[nodiscard]] llvm::Value *val_lt(llvm::Value *, llvm::Value *) const;
    [[nodiscard]] llvm::Value *ival_nz(llvm::Value *) const;
};

// Flow control.
HEYOKA_DLL_PUBLIC void llvm_loop_u32(llvm_state &, llvm::Value *, llvm::Value *,
                                     const std::function<void(llvm::Value *)> &,
                                     const std::function<llvm::Value *(llvm::Value *)> & = {});
HEYOKA_DLL_PUBLIC void llvm_while_loop(llvm_state &, const std::function<llvm::Value *()> &,
                                       const std::function<void()> &);
HEYOKA_DLL_PUBLIC void llvm_if_then_else(llvm_state &, llvm::Value *, const std::function<void()> &,
                                         const std::function<void()> &);
HEYOKA_DLL_PUBLIC void llvm_switch_u32(llvm_state &, llvm::Value *, const std::function<void()> &,
                                       const std::map<std::uint32_t, std::function<void()>> &);

// Celestial mechanics.
llvm::Function *llvm_add_inv_kep_E(llvm_state &, llvm::Type *, std::uint32_t);
HEYOKA_DLL_PUBLIC void llvm_add_inv_kep_E_wrapper(llvm_state &, llvm::Type *, std::uint32_t, const std::string &);
llvm::Function *llvm_add_inv_kep_F(llvm_state &, llvm::Type *, std::uint32_t);
llvm::Function *llvm_add_inv_kep_DE(llvm_state &, llvm::Type *, std::uint32_t);

// Algorithms.
HEYOKA_DLL_PUBLIC llvm::Value *llvm_upper_bound(llvm_state &, llvm::Value *, llvm::Value *, llvm::Value *);
HEYOKA_DLL_PUBLIC llvm::Value *pairwise_reduce(std::vector<llvm::Value *> &,
                                               const std::function<llvm::Value *(llvm::Value *, llvm::Value *)> &);
HEYOKA_DLL_PUBLIC llvm::Value *pairwise_sum(llvm_state &, std::vector<llvm::Value *> &);
HEYOKA_DLL_PUBLIC llvm::Value *pairwise_prod(llvm_state &, std::vector<llvm::Value *> &);

// Small RAII helper to automatically restore an LLVM builder to the original insertion point.
class ip_restorer
{
    ir_builder &m_bld;
    llvm::BasicBlock *m_orig_bb = nullptr;

public:
    explicit ip_restorer(ir_builder &);
    ip_restorer(const ip_restorer &) = delete;
    ip_restorer(ip_restorer &&) noexcept = delete;
    ip_restorer &operator=(const ip_restorer &) = delete;
    ip_restorer &operator=(ip_restorer &&) noexcept = delete;
    ~ip_restorer();
};

} // namespace detail

HEYOKA_END_NAMESPACE

#if !defined(NDEBUG)

#define HEYOKA_LLVM_ASSERT(s, val) heyoka::detail::llvm_assert(s, val)

#else

#define HEYOKA_LLVM_ASSERT(s, val)

#endif

#endif
