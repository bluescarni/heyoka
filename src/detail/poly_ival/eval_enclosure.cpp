// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include <array>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <llvm/IR/Attributes.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Value.h>

#include <heyoka/config.hpp>
#include <heyoka/detail/llvm_func_create.hpp>
#include <heyoka/detail/llvm_helpers.hpp>
#include <heyoka/detail/poly_ival.hpp>
#include <heyoka/detail/safe_integer.hpp>
#include <heyoka/llvm_state.hpp>

HEYOKA_BEGIN_NAMESPACE

namespace detail
{

// Helper to add a function to evaluate a polynomial at a point, producing a rigorous enclosure for the result.
//
// The function, to be invoked from C++, will compute a rigorous enclosure of the value of the input polynomial at the
// point h using interval arithmetic. The signature of the function is:
//
// void fname(const ext_fp_t *cf_ptr, const ext_fp_t *h_ptr, ext_fp_t *enc_ptr)
//
// fname is the name of the LLVM function that will be added. fp_t is the scalar floating-point LLVM type used in the
// computation (vector types are not supported), and ext_fp_t is the corresponding C++ type. n is the degree of the
// polynomial. The coefficient of degree i of the polynomial is stored in cf_ptr[i * stride], for i = 0, ..., n. That
// is, cf_ptr must point to an array of at least n * stride + 1 values, of which only those at multiples of stride are
// read. h_ptr points to the evaluation point h. enc_ptr points to an output array of size 2 into which the [lo, hi]
// enclosure will be written (enc_ptr[0] holds lo and enc_ptr[1] holds hi). No overlap is allowed between the arrays.
// For mppp::real, all the values passed to the function (inputs and outputs) must have the precision of fp_t.
//
// The polynomial coefficients and h are regarded as exact real numbers, and the enclosure is guaranteed to contain the
// exact value of the polynomial at h. For finite inputs, the bounds of the enclosure are never NaN. They may be
// infinite in case of overflow, but the enclosure is never in the invalid forms [-inf, -inf] and [+inf, +inf].
//
// If a global value with the same name exists already in the module, an error will be raised.
//
// NOTE: this implementation assumes that all input values (i.e., the polynomial coefficients and h) are finite.
// Invoking it with non-finite values may produce incorrect results. The stride value must be strictly positive.
llvm::Function *llvm_add_poly_eval_enclosure(llvm_state &s, const std::string &fname, llvm::Type *const fp_t,
                                             // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                                             const std::uint32_t n, const std::uint32_t stride)
{
    assert(fp_t != nullptr);
    assert(!fp_t->isVectorTy());
    assert(stride > 0u);

    // Overflow check: we need to be able to index into cf_ptr via std::uint32_t, accounting for the stride.
    try {
        using safe_uint32_t = boost::safe_numerics::safe<std::uint32_t>;
        static_cast<void>(static_cast<std::uint32_t>(safe_uint32_t(n) * stride));
        // LCOV_EXCL_START
    } catch (...) {
        throw std::overflow_error("Overflow detected in llvm_add_poly_eval_enclosure()");
    }
    // LCOV_EXCL_STOP

    auto &md = s.module();
    auto &builder = s.builder();
    auto &context = s.context();

    // Remember and restore the current insertion point.
    const llvm::IRBuilderBase::InsertPointGuard ipg(builder);

    // The function arguments:
    //
    // - pointer to the array of poly coefficients (read-only),
    // - pointer to the value of h (read-only),
    // - enclosure pointer (write-only).
    //
    // No overlap is allowed. All pointers are to external floating-point types.
    auto *const ptr_t = llvm::PointerType::getUnqual(context);
    const std::array<llvm::Type *, 3> fargs = {ptr_t, ptr_t, ptr_t};
    // The function does not return anything.
    auto *const ft = llvm::FunctionType::get(builder.getVoidTy(), fargs, false);
    assert(ft != nullptr);
    // Now create the function.
    auto *const f = llvm_func_create(ft, llvm::Function::ExternalLinkage, fname, &md);

    // Set the names/attributes of the function arguments.
    auto *const cf_ptr = f->args().begin();
    cf_ptr->setName("cf_ptr");
    llvm_add_no_capture_argattr(s, cf_ptr);
    cf_ptr->addAttr(llvm::Attribute::NoAlias);
    cf_ptr->addAttr(llvm::Attribute::ReadOnly);

    auto *const h_ptr = f->args().begin() + 1;
    h_ptr->setName("h_ptr");
    llvm_add_no_capture_argattr(s, h_ptr);
    h_ptr->addAttr(llvm::Attribute::NoAlias);
    h_ptr->addAttr(llvm::Attribute::ReadOnly);

    auto *const enc_ptr = f->args().begin() + 2;
    enc_ptr->setName("enc_ptr");
    llvm_add_no_capture_argattr(s, enc_ptr);
    enc_ptr->addAttr(llvm::Attribute::NoAlias);

    // Create a new basic block to start insertion into.
    auto *const bb = llvm::BasicBlock::Create(context, "entry", f);
    assert(bb != nullptr);
    builder.SetInsertPoint(bb);

    // Setup the interval arithmetic guard.
    const auto ivg = llvm_ival_guard(s, f, fp_t);

    // Load h.
    auto *const h = ext_load_vector_from_memory(s, fp_t, h_ptr, 1);

    // The zero constant.
    auto *const zero = llvm_constantfp(s, fp_t, 0.);

    // Determine the back flag. True if h < 0, false otherwise.
    auto *const back_flag = ivg.val_lt(h, zero);

    // Helper to load the coefficient of order i of the polynomial.
    //
    // NOTE: i * stride cannot overflow, as checked at the beginning of the function.
    auto *const ext_fp_t = make_external_llvm_type(fp_t);
    const auto load_cf = [&](const std::uint32_t i) {
        auto *const ptr = llvm_unsigned_gep(builder, ext_fp_t, cf_ptr, builder.getInt32(i * stride));
        return ext_load_vector_from_memory(s, fp_t, ptr, 1);
    };

    // Run the Horner scheme.
    //
    // At each iteration, the accumulator is multiplied by h and then the current coefficient c is added to it. Both
    // steps are performed by a single interval operation, ival_mul_nn_val_add(), which uses FMA primitives if
    // available. In order to accommodate h<0, we run the evaluation with |h| instead of h, after negating the
    // odd-degree coefficients of the input polynomial: for h<0, p(h) = q(|h|), where q is p with its odd-degree
    // coefficients negated, hence the result is an enclosure of p(h) for any sign of h.
    //
    // NOTE: the input values are required to be finite. Non-finite values in the accumulator can still arise for h!=0
    // (for h==0, the enclosure is trivially the [c0, c0] interval, where c0 is the constant coefficient of the
    // polynomial): the multiply-adds in the accumulation are rounded up, and they can thus overflow to +inf, but never
    // to -inf. Hence, mlo and hi may become +inf, but never -inf. Once a component of the accumulator is +inf, the only
    // operations it goes through are the multiply-add with |h| (which is finite and nonzero, because an overflow
    // requires h!=0) and a finite (possibly negated) coefficient, both of which leave +inf unchanged. Thus, the
    // accumulation never produces NaN. Moreover, because mlo and hi are never -inf, the lower bound -mlo is never +inf
    // and the upper bound hi is never -inf, and the enclosure can never be in the invalid forms [-inf, -inf] and
    // [+inf, +inf]. In particular, the preconditions of ival_mul_nn_val_add() are satisfied at every iteration: |h| is
    // finite and, for h==0, the accumulator is always the finite interval [c, c], where c is the most recent
    // coefficient.

    // Compute |h|.
    auto *const abs_h = ivg.val_abs(h);

    // Init the accumulator (mlo, hi) with the highest-order coefficient.
    auto *cf_n = load_cf(n);
    // If the poly degree is odd, negate the coefficient for h < 0.
    if (n % 2u != 0u) {
        cf_n = builder.CreateSelect(back_flag, ivg.val_neg(cf_n), cf_n);
    }
    auto *acc = ivg.ival_construct(ivg.val_neg(cf_n), cf_n);

    for (auto i = n; i > 0u; --i) {
        // Load the current coefficient.
        //
        // NOTE: we are iterating backwards from the high-order coefficients to the low-order ones.
        const auto cur_degree = i - 1u;
        auto *cf = load_cf(cur_degree);

        // Negate odd-degree coefficients for h < 0.
        if (cur_degree % 2u != 0u) {
            cf = builder.CreateSelect(back_flag, ivg.val_neg(cf), cf);
        }

        // Create the interval version of the coefficient.
        auto *const cf_ival = ivg.ival_construct(ivg.val_neg(cf), cf);

        // Update the accumulator.
        acc = ivg.ival_mul_nn_val_add(acc, abs_h, cf_ival);
    }

    // Store the enclosure.
    const auto [acc_mlo, acc_hi] = ivg.ival_extract(acc);
    ext_store_vector_to_memory(s, enc_ptr, ivg.val_neg(acc_mlo));
    auto *const enc_hi_ptr = llvm_unsigned_gep(builder, ext_fp_t, enc_ptr, builder.getInt32(1));
    ext_store_vector_to_memory(s, enc_hi_ptr, acc_hi);

    // Finalise the guard before emitting the return statement.
    ivg.finalise();

    // Exit.
    builder.CreateRetVoid();

    return f;
}

} // namespace detail

HEYOKA_END_NAMESPACE
