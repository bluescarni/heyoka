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
#include <tuple>
#include <variant>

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
#include <heyoka/number.hpp>

HEYOKA_BEGIN_NAMESPACE

namespace detail
{

// Helper to add a function to evaluate the derivative of a polynomial with interval coefficients over an interval,
// producing a rigorous enclosure for the result.
//
// The function, to be invoked from C++, operates on a polynomial q(x) of degree n whose coefficients are intervals
// [c_k] (k = 0, ..., n). It will compute an enclosure of the values of the derivative
//
// q'(x) = sum_{k = 1}^n k * c_k * x**(k-1)
//
// for all x in the input range [x_lo, x_hi] and for all the choices of the coefficients c_k within their intervals. The
// signature of the function is:
//
// void fname(const ext_fp_t *cf_ptr, const ext_fp_t *bounds_ptr, ext_fp_t *enc_ptr)
//
// fname is the name of the LLVM function that will be added. fp_t is the scalar floating-point LLVM type used in the
// computation (vector types are not supported), and ext_fp_t is the corresponding C++ type. n is the degree of the
// polynomial. cf_ptr points to the 2 * (n + 1) values of the interval coefficients, stored in ascending degree order in
// the usual flattened lo-negated format:
//
// [-c0_lo, c0_hi, -c1_lo, c1_hi, -c2_lo, c2_hi, ...]
//
// bounds_ptr points to the two values (x_lo, x_hi). enc_ptr points to an output array of size 2 into which the [lo, hi]
// enclosure will be written (enc_ptr[0] holds lo and enc_ptr[1] holds hi). No overlap is allowed between the arrays.
// For mppp::real, all the values passed to the function (inputs and outputs) must have the precision of fp_t.
//
// The following preconditions must hold:
//
// - the interval coefficients are valid intervals (in the sense of llvm_ival_guard), possibly with infinite bounds,
// - x_lo and x_hi are finite, 0 <= x_lo <= x_hi and x_hi > 0.
//
// Under these preconditions, the bounds of the enclosure are never NaN. They may be infinite, but the enclosure is
// never in the invalid forms [-inf, -inf] and [+inf, +inf].
//
// If a global value with the same name exists already in the module, an error will be raised.
llvm::Function *llvm_add_poly_deriv_enclosure(llvm_state &s, const std::string &fname, llvm::Type *const fp_t,
                                              const std::uint32_t n)
{
    assert(fp_t != nullptr);
    assert(!fp_t->isVectorTy());

    // Overflow check: we need to be able to index into cf_ptr via std::uint32_t.
    try {
        using safe_uint32_t = boost::safe_numerics::safe<std::uint32_t>;
        static_cast<void>(static_cast<std::uint32_t>((safe_uint32_t(n) + 1) * 2));
        // LCOV_EXCL_START
    } catch (...) {
        throw std::overflow_error("Overflow detected in llvm_add_poly_deriv_enclosure()");
    }
    // LCOV_EXCL_STOP

    auto &md = s.module();
    auto &builder = s.builder();
    auto &context = s.context();

    // Remember and restore the current insertion point.
    const llvm::IRBuilderBase::InsertPointGuard ipg(builder);

    // The function arguments:
    //
    // - pointer to the array of interval coefficients (read-only),
    // - pointer to the (x_lo, x_hi) bounds (read-only),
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

    auto *const bounds_ptr = f->args().begin() + 1;
    bounds_ptr->setName("bounds_ptr");
    llvm_add_no_capture_argattr(s, bounds_ptr);
    bounds_ptr->addAttr(llvm::Attribute::NoAlias);
    bounds_ptr->addAttr(llvm::Attribute::ReadOnly);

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

    // Fetch the external type.
    auto *const ext_fp_t = make_external_llvm_type(fp_t);

    // Helper to load the value at index idx from ptr.
    const auto load_val = [&](llvm::Value *const ptr, const std::uint32_t idx) {
        auto *const val_ptr = llvm_unsigned_gep(builder, ext_fp_t, ptr, builder.getInt32(idx));
        return ext_load_vector_from_memory(s, fp_t, val_ptr, 1);
    };

    // The zero interval.
    auto *const zero = llvm_constantfp(s, fp_t, 0.);
    auto *const zero_ival = ivg.ival_construct(zero, zero);

    // Load the bounds and construct the interval [x_lo, x_hi].
    auto *const x_ival = ivg.ival_construct(ivg.val_neg(load_val(bounds_ptr, 0)), load_val(bounds_ptr, 1));

    // Create a number whose internal value is of the C++ type corresponding to fp_t. We will use this to create
    // interval enclosures of the degrees of the correct target type.
    const auto fp_x = number_like(s, fp_t, 0.);

    // Helper to compute the interval coefficient k * [c_k] of the derivative.
    //
    // NOTE: 2 * k + 1 cannot overflow, as checked at the beginning of the function.
    const auto deriv_cf = [&](const std::uint32_t k) {
        assert(k > 0u);

        // Load [c_k].
        auto *const c_ival = ivg.ival_construct(load_val(cf_ptr, 2u * k), load_val(cf_ptr, (2u * k) + 1u));

        // Compute an enclosure for k, checking if it is exact.
        //
        // NOTE: C(k, 1) = k, hence make_ival_binomial_cf_like(k, 1) produces an enclosure for k. The enclosure is exact
        // unless k has too many digits for fp_t, which in practice may happen only for mppp::real with very low
        // precision. The bounds are finite and strictly positive.
        const auto [k_lo, k_hi, exact] = std::visit(
            [k](const auto &v) {
                const auto [lo, hi] = make_ival_binomial_cf_like(k, 1, v);
                return std::tuple{number{lo}, number{hi}, lo == hi};
            },
            fp_x.value());

        auto *const k_lo_val = llvm_codegen(s, fp_t, k_lo);

        if (exact) {
            return ivg.ival_mul_nn_val(c_ival, k_lo_val);
        } else {
            auto *const k_ival = ivg.ival_construct(ivg.val_neg(k_lo_val), llvm_codegen(s, fp_t, k_hi));

            // NOTE: adding the zero interval does not alter the result of the multiplication.
            return ivg.ival_mul_nn_ival_add(c_ival, k_ival, zero_ival);
        }
    };

    // Run the Horner scheme on the derivative.
    //
    // At each iteration, the accumulator is multiplied by [x_lo, x_hi] and then the current coefficient of the
    // derivative is added to it. Both steps are performed by a single interval operation, ival_mul_nn_ival_add(), which
    // uses FMA primitives if available. If n is zero, the derivative is identically zero.
    //
    // NOTE: the preconditions of ival_mul_nn_ival_add() and ival_mul_nn_val() are satisfied. [x_lo, x_hi] is a
    // non-negative interval with finite bounds and nonzero x_hi, and the degree k is finite and strictly positive. The
    // accumulator may have infinite bounds, either because some coefficients do or because of overflow.
    auto *acc = (n == 0u) ? zero_ival : deriv_cf(n);
    for (auto k = n; k > 1u; --k) {
        // NOTE: we are iterating backwards from the high-order coefficients to the low-order ones.
        acc = ivg.ival_mul_nn_ival_add(acc, x_ival, deriv_cf(k - 1u));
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
