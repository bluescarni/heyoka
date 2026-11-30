// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include <heyoka/config.hpp>

#include <cassert>
#include <cstddef>

#if defined(HEYOKA_HAVE_REAL128)

#include <mp++/real128.hpp>

#endif

#include <mp++/rational.hpp>
#include <mp++/real.hpp>

#include <heyoka/detail/poly_ival.hpp>
#include <heyoka/detail/visibility.hpp>

HEYOKA_BEGIN_NAMESPACE

namespace detail
{

// Helper to evaluate the sign of a polynomial at a point using exact rational arithmetic.
//
// 'degree' is the degree of the polynomial and h is the evaluation point. The polynomial coefficients are expected to
// be stored in ascending degree order, with the coefficient of degree i stored in cfs[i * stride], for i = 0, ...,
// degree. That is, cfs must point to an array of at least degree * stride + 1 values, of which only those at multiples
// of stride are read. E.g., if the degree is 3, the stride is 2 and cfs points to
//
// [c0, x, c1, x, c2, x, c3]
//
// then the coefficients are [c0, c1, c2, c3] (the values marked with x are ignored). The stride must be strictly
// positive.
//
// The result is -1, 0 or 1 if the exact value of the polynomial at h is negative, zero or positive, respectively.
//
// The coefficients used in the evaluation and the evaluation point h are all assumed to be finite. It is assumed that
// indexing into cfs to fetch the coefficients never overflows std::size_t.
template <typename T>
int poly_exact_sign(const T *const cfs, const std::size_t degree, const T &h, const std::size_t stride)
{
    assert(stride > 0u);

    using rat_t = mppp::rational<1>;

    // NOTE: the conversion of a finite floating-point value to a rational is exact. The conversions must be explicit,
    // because mixed operations between rationals and floating-point values produce floating-point results.
    const auto h_rat = static_cast<rat_t>(h);

    // Small helper to fetch the coefficient of the given input degree from cfs.
    const auto fetch_cf = [cfs, stride](const auto deg) -> const T & { return cfs[deg * stride]; };

    auto acc = static_cast<rat_t>(fetch_cf(degree));
    for (auto i = degree; i > 0u; --i) {
        acc *= h_rat;
        acc += static_cast<rat_t>(fetch_cf(i - 1u));
    }

    return mppp::sgn(acc);
}

#define HEYOKA_DETAIL_POLY_EXACT_SIGN_INST(F)                                                                          \
    template HEYOKA_DLL_PUBLIC int poly_exact_sign(const F *, std::size_t, const F &, std::size_t);

HEYOKA_DETAIL_POLY_EXACT_SIGN_INST(float)
HEYOKA_DETAIL_POLY_EXACT_SIGN_INST(double)

#if defined(HEYOKA_HAVE_LONG_DOUBLE)

HEYOKA_DETAIL_POLY_EXACT_SIGN_INST(long double)

#endif

#if defined(HEYOKA_HAVE_REAL128)

HEYOKA_DETAIL_POLY_EXACT_SIGN_INST(mppp::real128)

#endif

HEYOKA_DETAIL_POLY_EXACT_SIGN_INST(mppp::real)

#undef HEYOKA_DETAIL_POLY_EXACT_SIGN_INST

} // namespace detail

HEYOKA_END_NAMESPACE
