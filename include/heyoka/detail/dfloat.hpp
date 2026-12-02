// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#ifndef HEYOKA_DETAIL_DFLOAT_HPP
#define HEYOKA_DETAIL_DFLOAT_HPP

#include <heyoka/config.hpp>

#include <cassert>
#include <cmath>
#include <tuple>
#include <utility>

#include <mp++/real.hpp>

#include <heyoka/detail/visibility.hpp>
#include <heyoka/s11n.hpp>

HEYOKA_BEGIN_NAMESPACE

namespace detail
{

// A minimal class for double-length float arithmetic. F can be any floating-point type supported by heyoka.
template <typename F>
struct dfloat {
    F hi, lo;

    dfloat() : hi(0), lo(0) {}
    explicit dfloat(F x) : hi(x), lo(0) {}
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    explicit dfloat(F h, F l) : hi(h), lo(l) {}
    explicit dfloat(std::pair<F, F> p) : dfloat(std::move(p.first), std::move(p.second)) {}

    explicit operator F() const
    {
        return hi;
    }

private:
    // Serialization.
    friend class boost::serialization::access;
    template <typename Archive>
    void serialize(Archive &ar, unsigned)
    {
        ar & hi;
        ar & lo;
    }
};

// NOTE: we have a specialised implementation for this in order to ensure the ctors always set the components to the
// same precision (and if they can't, they will throw).
//
// NOTE: in case one day we start writing optimised implementations for mppp::real, we must be extra careful to ensure
// that exceptions do not break normalisation. This is not a concern for the other types since all their operations are
// noexcept.
template <>
struct HEYOKA_DLL_PUBLIC dfloat<mppp::real> {
    mppp::real hi, lo;

    dfloat();
    dfloat(const dfloat &);
    dfloat(dfloat &&) noexcept;
    explicit dfloat(mppp::real);
    explicit dfloat(mppp::real, mppp::real);
    dfloat &operator=(const dfloat &);
    dfloat &operator=(dfloat &&) noexcept;
    ~dfloat();

    explicit operator mppp::real() const &;
    explicit operator mppp::real() &&;

private:
    // Serialization.
    friend class boost::serialization::access;
    template <typename Archive>
    void serialize(Archive &ar, unsigned)
    {
        ar & hi;
        ar & lo;
    }
};

template <typename F>
bool isfinite(const dfloat<F> &x)
{
    using std::isfinite;

    return isfinite(x.hi) && isfinite(x.lo);
}

// Error-free transformation of the sum of two floating point numbers.
//
// This is Dekker's algorithm, which requires abs(a) >= abs(b). See algorithm 2.2 here:
//
// https://www.researchgate.net/publication/228568591_Error-free_transformations_in_real_and_complex_floating_point_arithmetic
template <typename F>
std::pair<F, F> eft_add_dekker(const F &a, const F &b)
{
    // NOTE: in general we do not want x/y to be const, so that they can effectively be moved.
    //
    // NOLINTBEGIN(misc-const-correctness)
    auto x = a + b;
    auto y = (a - x) + b;
    // NOLINTEND(misc-const-correctness)

    return std::make_pair(std::move(x), std::move(y));
}

// Error-free transformation of the sum of two floating point numbers.
//
// This is Knuth's algorithm. See algorithm 2.1 here:
//
// https://www.researchgate.net/publication/228568591_Error-free_transformations_in_real_and_complex_floating_point_arithmetic
template <typename F>
std::pair<F, F> eft_add_knuth(const F &a, const F &b)
{
    // NOTE: in general we do not want x/y to be const, so that they can effectively be moved.
    //
    // NOLINTBEGIN(misc-const-correctness)
    auto x = a + b;
    const auto z = x - a;
    auto y = (a - (x - z)) + (b - z);
    // NOLINTEND(misc-const-correctness)

    return std::make_pair(std::move(x), std::move(y));
}

// Normalise a double-length float.
//
// Taken from:
// https://github.com/fhajji/ntl/blob/6918e6b80336cee34f2131fcf71a58c72b931174/src/quad_float.cpp#L125
//
// NOTE: this is based on the error-free trasformation requiring abs(x.hi) >= abs(x.lo).
template <typename F>
dfloat<F> normalise(const dfloat<F> &x)
{
    // LCOV_EXCL_START
#if !defined(NDEBUG)
    using std::abs;

    if (isfinite(x)) {
        assert(abs(x.hi) >= abs(x.lo));
    }
#endif
    // LCOV_EXCL_STOP

    auto [u, v] = eft_add_dekker(x.hi, x.lo);

    return dfloat<F>(std::move(u), std::move(v));
}

// Addition.
//
// This is taken with minimal adaptations from NTL. It is the AccurateDWPlusDW algorithm, which is analysed in:
//
// https://doi.org/10.1145/3121432
//
// Barring overflow and underflow, and with u denoting the unit roundoff, if a and b are normalised then:
//
// - the result is normalised and its relative error is less than 3*u**2 / (1 - 4*u). In particular, the sign of the
//   result is always correct, and the result is zero only if a + b is exactly zero;
// - the addition is **not** monotone: b > c does not imply a + b >= a + c, not even for the hi parts of the results.
//   This can happen only if b and c are very close to each other (the difference being roughly less than
//   6*u**2*|a + b|). Do not write code relying on the ordering of the results of double-length additions/subtractions;
// - if either operand is a single-length value (i.e., its lo part is zero), then the addition is monotone with respect
//   to both operands. This has been verified numerically (exhaustively, in very low precision), but not proven.
template <typename F>
dfloat<F> operator+(const dfloat<F> &a, const dfloat<F> &b)
{
    // NOTE: x_hi + y_hi is the exact result of a.hi + b.hi.
    // x_lo + y_lo  is the exact result of a.lo + b.lo.
    auto [x_hi, y_hi] = eft_add_knuth(a.hi, b.hi);
    auto [x_lo, y_lo] = eft_add_knuth(a.lo, b.lo);

    // The plan is now to:
    //
    // - add x_lo to y_hi, and normalise;
    // - add y_lo to v, and normalise again.
    //
    // NOTE: see the paper above for why Dekker's EFT can be used here.
    auto [u, v] = eft_add_dekker(x_hi, y_hi + x_lo);
    std::tie(u, v) = eft_add_dekker(u, v + y_lo);

    return dfloat<F>(std::move(u), std::move(v));
}

// Subtraction.
template <typename F>
dfloat<F> operator-(const dfloat<F> &x, const dfloat<F> &y)
{
    return x + dfloat<F>(-y.hi, -y.lo);
}

// A few convenience overloads.
template <typename F>
dfloat<F> operator+(const dfloat<F> &x, const F &y)
{
    return x + dfloat<F>(y);
}

template <typename F>
dfloat<F> &operator+=(dfloat<F> &x, const dfloat<F> &y)
{
    return x = x + y;
}

template <typename F>
dfloat<F> &operator+=(dfloat<F> &x, const F &y)
{
    return x = x + dfloat<F>(y);
}

template <typename F>
dfloat<F> operator-(const dfloat<F> &x, const F &y)
{
    return x - dfloat<F>(y);
}

template <typename F>
dfloat<F> operator-(const F &x, const dfloat<F> &y)
{
    return dfloat<F>(x) - y;
}

// Comparisons.
template <typename F>
bool operator==(const dfloat<F> &x, const dfloat<F> &y)
{
    return x.hi == y.hi && x.lo == y.lo;
}

template <typename F>
bool operator==(const dfloat<F> &x, const F &y)
{
    return x == dfloat<F>(y);
}

template <typename F>
bool operator!=(const dfloat<F> &x, const dfloat<F> &y)
{
    return !(x == y);
}

template <typename F>
bool operator<(const dfloat<F> &x, const dfloat<F> &y)
{
    return (x.hi < y.hi) || (x.hi == y.hi && x.lo < y.lo);
}

template <typename F>
bool operator<(const F &x, const dfloat<F> &y)
{
    return dfloat<F>(x) < y;
}

template <typename F>
bool operator>(const dfloat<F> &x, const dfloat<F> &y)
{
    return (x.hi > y.hi) || (x.hi == y.hi && x.lo > y.lo);
}

template <typename F>
bool operator>(const F &x, const dfloat<F> &y)
{
    return dfloat<F>(x) > y;
}

template <typename F>
bool operator<=(const dfloat<F> &x, const dfloat<F> &y)
{
    return (x.hi < y.hi) || (x.hi == y.hi && x.lo <= y.lo);
}

template <typename F>
bool operator<=(const F &x, const dfloat<F> &y)
{
    return dfloat<F>(x) <= y;
}

template <typename F>
bool operator>=(const dfloat<F> &x, const dfloat<F> &y)
{
    return (x.hi > y.hi) || (x.hi == y.hi && x.lo >= y.lo);
}

template <typename F>
bool operator>=(const dfloat<F> &x, const F &y)
{
    return x >= dfloat<F>(y);
}

template <typename F>
bool operator>=(const F &x, const dfloat<F> &y)
{
    return dfloat<F>(x) >= y;
}

} // namespace detail

HEYOKA_END_NAMESPACE

#endif
