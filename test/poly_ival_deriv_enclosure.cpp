// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include <heyoka/config.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>

#include <llvm/IR/Type.h>

#if defined(HEYOKA_HAVE_REAL128)

#include <mp++/real128.hpp>

#endif

#include <mp++/real.hpp>

#include <heyoka/detail/llvm_helpers.hpp>
#include <heyoka/detail/poly_ival.hpp>
#include <heyoka/kw.hpp>
#include <heyoka/llvm_state.hpp>

#include "catch.hpp"
#include "test_utils.hpp"

// Tests for llvm_add_poly_deriv_enclosure().
//
// llvm_add_poly_deriv_enclosure() computes an interval [lo, hi] enclosing the values of the derivative q'(x) of a
// polynomial q with interval coefficients, for all x in a non-negative interval [x_lo, x_hi]. The tests check, using
// rationals, that [lo, hi] contains the enclosure computed by the interval Horner scheme in exact arithmetic, that it
// contains the values of q' at sample points, that the bounds are valid (never NaN, never in the invalid forms
// [-inf, -inf] and [+inf, +inf]), and that the enclosure is tight up to the rounding errors of the scheme.

using namespace heyoka;
using namespace heyoka_test;

using Catch::Matchers::Message;

using rat = boost::multiprecision::cpp_rational;

// The polynomial degrees tested.
const std::vector<std::uint32_t> degrees = {0, 1, 2, 3, 4, 7, 10, 20, 40};

// Pointer to a function computing the enclosure of the derivative of a polynomial. The arguments are the array of
// interval coefficients (in the flattened lo-negated format), the array (x_lo, x_hi) and the output array of size 2
// (lo, hi).
template <typename T>
using deriv_t = void (*)(const T *, const T *, T *);

// Add to s a function computing the enclosure of the derivative of a polynomial of degree n via
// llvm_add_poly_deriv_enclosure(), compile s and return a pointer to the function. fp_t is the scalar LLVM type used in
// the computation, and T is the corresponding C++ type.
template <typename T>
deriv_t<T> add_deriv(llvm_state &s, llvm::Type *fp_t, std::uint32_t n)
{
    detail::llvm_add_poly_deriv_enclosure(s, "deriv", fp_t, n);

    s.compile();

    return reinterpret_cast<deriv_t<T>>(s.jit_lookup("deriv"));
}

// Overload of add_deriv() in which the scalar LLVM type is deduced from T.
template <typename T>
deriv_t<T> add_deriv(llvm_state &s, std::uint32_t n)
{
    return add_deriv<T>(s, detail::to_internal_llvm_type<T>(s), n);
}

// Convert the point coefficients cfs to the flattened lo-negated format.
template <typename T>
std::vector<T> point_cfs(const std::vector<T> &cfs)
{
    std::vector<T> ret;
    for (const auto &c : cfs) {
        ret.push_back(-c);
        ret.push_back(c);
    }

    return ret;
}

std::mt19937 rng(42);

// Check the enclosure enc computed for the derivative of the polynomial with interval coefficients cfs (in the
// flattened lo-negated format) over [bounds[0], bounds[1]].
//
// The bounds must never be NaN, and the enclosure must never be in the invalid forms [-inf, -inf] and [+inf, +inf].
// The finite bounds must enclose the exact interval Horner scheme [ex_lo, ex_hi] and the exact values of q' at sample
// points.
//
// eps is the distance between 1 and the next representable value, an empty eps meaning that the tightness must not be
// checked. max_val is the largest finite value, an empty max_val meaning that overflow is not possible. If
// S = sum_{k >= 1} k * |c_k| * x_hi**(k-1) (|c_k| being the largest magnitude in [c_k]) is at most max_val / 4, the
// bounds must be finite and each of them must differ from the exact one by at most 8 * (n + 1) * eps * S. Indeed, at
// each step of the Horner scheme each bound is affected by at most 4 roundings (up to two in the coefficient k * c_k,
// because k itself may have to be rounded, and up to two in the multiply-add), each rounding by less than eps relative
// to the rounded value. The magnitude of the bounds at the step of degree k is less than 2 * B_k, where B_k =
// sum_{j >= k} j * |c_j| * x_hi**(j-k), and the error at that step is amplified by at most x_hi**(k-1) in the result
// (the sign-dependent selection of the bounds of x does not amplify it further, because the product by a non-negative
// interval is a Lipschitz function of each bound, with constant x_hi). Because the coefficient roundings are relative
// to k * |c_k| and sum_k B_k * x_hi**(k-1) is at most n * S, the bound follows.
template <typename T>
void check_enclosure(const std::vector<T> &enc, const std::vector<T> &cfs, const std::vector<T> &bounds,
                     const std::optional<rat> &eps, const std::optional<rat> &max_val)
{
    using boost::multiprecision::abs;
    using std::isinf;
    using std::isnan;

    const auto &lo = enc[0];
    const auto &hi = enc[1];

    REQUIRE(!isnan(lo));
    REQUIRE(!isnan(hi));
    REQUIRE(!(isinf(lo) && lo > 0));
    REQUIRE(!(isinf(hi) && hi < 0));

    const auto n = static_cast<std::uint32_t>(cfs.size() / 2u - 1u);

    // Fetch the bounds of x and of the coefficients.
    const auto x_lo = to_rat(bounds[0]), x_hi = to_rat(bounds[1]);
    std::vector<std::pair<rat, rat>> c;
    for (std::uint32_t k = 0; k <= n; ++k) {
        c.emplace_back(-to_rat(cfs[2u * k]), to_rat(cfs[2u * k + 1u]));
    }

    // Compute exactly the interval Horner scheme and S.
    //
    // NOTE: the interval multiplication is computed via the generic formula, rather than via the simplified one used
    // in the implementation.
    rat ex_lo = 0, ex_hi = 0, S = 0;
    for (auto k = n; k > 0u; --k) {
        const auto &[c_lo, c_hi] = c[k];
        const auto [p_lo, p_hi]
            = std::minmax({rat(ex_lo * x_lo), rat(ex_lo * x_hi), rat(ex_hi * x_lo), rat(ex_hi * x_hi)});
        ex_lo = p_lo + k * c_lo;
        ex_hi = p_hi + k * c_hi;
        S = S * x_hi + k * std::max(rat(abs(c_lo)), rat(abs(c_hi)));
    }

    if (!isinf(lo)) {
        REQUIRE(to_rat(lo) <= ex_lo);
    }
    if (!isinf(hi)) {
        REQUIRE(ex_hi <= to_rat(hi));
    }

    // Check the values of q' at x_lo, x_hi and at the midpoint, for random choices of the coefficients.
    std::bernoulli_distribution pick_lo;
    for (const auto &x : {x_lo, x_hi, rat((x_lo + x_hi) / 2)}) {
        rat val = 0;
        for (auto k = n; k > 0u; --k) {
            val = val * x + k * (pick_lo(rng) ? c[k].first : c[k].second);
        }

        if (!isinf(lo)) {
            REQUIRE(to_rat(lo) <= val);
        }
        if (!isinf(hi)) {
            REQUIRE(val <= to_rat(hi));
        }
    }

    if (!max_val || S <= *max_val / 4) {
        REQUIRE(!isinf(lo));
        REQUIRE(!isinf(hi));

        if (eps) {
            const rat tol = 8 * (n + 1u) * *eps * S;
            REQUIRE(ex_lo - to_rat(lo) <= tol);
            REQUIRE(to_rat(hi) - ex_hi <= tol);
        }
    }
}

// Check that the function rounds outward. deriv_2 and deriv_3 are the functions for polynomials of degree 2 and 3, eps
// is the distance between 1 and the next representable value.
//
// The first two checks use the polynomials x + x**2 and x - x**2 with x = eps/8:
//
// - the exact value 1 + eps/4 must be enclosed in [1, 1 + eps],
// - the exact value 1 - eps/4 must be enclosed in [1 - eps/2, 1] (1 - eps/2 being the value preceding 1).
//
// In both cases, rounding to nearest would produce [1, 1], which does not enclose the exact value. The third check uses
// the polynomial (1 + eps) * x**3 with x = 1: the exact value 3 + 3*eps is not representable, and it must be enclosed
// in [3 + 2*eps, 3 + 4*eps]. This checks the rounding of the coefficients k * c_k. The expected enclosures are the same
// whether the multiply-adds are fused or decomposed.
template <typename T>
void check_rounding_direction(deriv_t<T> deriv_2, deriv_t<T> deriv_3, const T &zero, const T &one, const T &eps)
{
    std::vector<T> enc(2, zero);

    T x = eps / 8;
    if constexpr (std::same_as<T, mppp::real>) {
        // NOTE: mixed operations between mppp::real and integral values may increase the precision of the result,
        // whereas all the mppp::real values passed to the function must have the precision of eps. The rounding is
        // exact, because eps / 8 is a power of 2.
        x.prec_round(eps.get_prec());
    }
    const std::vector<T> bounds = {x, x};

    const auto cfs_p = point_cfs<T>({zero, one, one});
    deriv_2(cfs_p.data(), bounds.data(), enc.data());
    REQUIRE(enc == std::vector<T>{one, one + eps});

    const auto cfs_m = point_cfs<T>({zero, one, -one});
    deriv_2(cfs_m.data(), bounds.data(), enc.data());
    REQUIRE(enc == std::vector<T>{one - eps / 2, one});

    const auto cfs_3 = point_cfs<T>({zero, zero, zero, one + eps});
    const std::vector<T> bounds_1 = {one, one};
    deriv_3(cfs_3.data(), bounds_1.data(), enc.data());
    REQUIRE(enc == std::vector<T>{3 + 2 * eps, 3 + 4 * eps});
}

// Check the behaviour with infinite coefficient bounds. deriv is the function for polynomials of degree 3.
//
// The polynomial is x + x**2 + x**3, with one or both bounds of one of the coefficients replaced by infinities. The
// interval of x is [0, 1] or [1, 1]. All the finite bounds are small integers, hence they must be exact.
template <typename T>
void check_infinite_cfs(deriv_t<T> deriv, const T &zero, const T &one, const T &inf)
{
    for (const auto &x_lo : {zero, one}) {
        const std::vector<T> bounds = {x_lo, one};

        // The lower bound of the derivative of x + x**2 + x**3.
        const T lo = (x_lo == 0) ? T(1) : T(6);

        for (auto k = 1u; k <= 3u; ++k) {
            std::vector<T> enc(2, zero);

            // [-inf, 1].
            auto cfs = point_cfs<T>({zero, one, one, one});
            cfs[2u * k] = inf;
            deriv(cfs.data(), bounds.data(), enc.data());
            REQUIRE(enc == std::vector<T>{-inf, T(6)});

            // [1, inf].
            cfs = point_cfs<T>({zero, one, one, one});
            cfs[2u * k + 1u] = inf;
            deriv(cfs.data(), bounds.data(), enc.data());
            REQUIRE(enc == std::vector<T>{lo, inf});

            // [-inf, inf].
            cfs[2u * k] = inf;
            deriv(cfs.data(), bounds.data(), enc.data());
            REQUIRE(enc == std::vector<T>{-inf, inf});
        }
    }
}

// Generate random interval coefficients (in the flattened lo-negated format) for a polynomial of degree n. rnd(a, b)
// must return a random value in [a, b].
//
// The coefficients are in turn zeros, points and intervals.
template <typename T, typename F>
std::vector<T> rand_cfs(std::uint32_t n, unsigned trial, const T &zero, const F &rnd)
{
    std::vector<T> ret;
    for (std::uint32_t k = 0; k <= n; ++k) {
        auto lo = zero, hi = zero;

        switch ((k + trial) % 3u) {
            case 0u:
                break;
            case 1u:
                lo = hi = rnd(-10., 10.);
                break;
            default:
                lo = rnd(-10., 10.);
                hi = rnd(-10., 10.);
                if (hi < lo) {
                    std::swap(lo, hi);
                }
        }

        ret.push_back(-lo);
        ret.push_back(hi);
    }

    return ret;
}

// Generate random bounds for x. rnd(a, b) must return a random value in [a, b].
//
// The bounds are in turn [x_lo, x_hi], [0, x_hi], [-0, x_hi] and [x_hi, x_hi].
template <typename T, typename F>
std::vector<T> rand_bounds(unsigned trial, const T &zero, const F &rnd)
{
    T x_lo = rnd(0.1, 10.), x_hi = rnd(0.1, 10.);
    if (x_hi < x_lo) {
        std::swap(x_lo, x_hi);
    }

    switch (trial % 4u) {
        case 0u:
            break;
        case 1u:
            x_lo = zero;
            break;
        case 2u:
            x_lo = -zero;
            break;
        default:
            x_lo = x_hi;
    }

    return {x_lo, x_hi};
}

TEST_CASE("random")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        if (!ival_arith_supported<fp_t>()) {
            WARN("Skipping the test: the arithmetic does not honour the rounding mode on this platform");
            return;
        }

        const std::optional<rat> eps = to_rat(std::numeric_limits<fp_t>::epsilon());
        const std::optional<rat> max_val = max_rat<fp_t>();
        const auto rnd = [](double a, double b) { return rand_uniform<fp_t>(rng, a, b); };

        for (const auto n : degrees) {
            for (const auto opt_level : {0u, 3u}) {
                llvm_state s{kw::opt_level = opt_level};
                const auto deriv = add_deriv<fp_t>(s, n);

                for (auto trial = 0u; trial < 24u; ++trial) {
                    const auto cfs = rand_cfs(n, trial, fp_t(0), rnd);
                    const auto bounds = rand_bounds(trial, fp_t(0), rnd);

                    std::vector<fp_t> enc(2);
                    deriv(cfs.data(), bounds.data(), enc.data());

                    check_enclosure(enc, cfs, bounds, eps, max_val);
                }
            }
        }
    });
}

TEST_CASE("rounding direction")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        if (!ival_arith_supported<fp_t>()) {
            WARN("Skipping the test: the arithmetic does not honour the rounding mode on this platform");
            return;
        }

        for (const auto opt_level : {0u, 3u}) {
            llvm_state s2{kw::opt_level = opt_level}, s3{kw::opt_level = opt_level};

            check_rounding_direction(add_deriv<fp_t>(s2, 2), add_deriv<fp_t>(s3, 3), fp_t(0), fp_t(1),
                                     std::numeric_limits<fp_t>::epsilon());
        }
    });
}

TEST_CASE("infinite coefficients")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        for (const auto opt_level : {0u, 3u}) {
            llvm_state s{kw::opt_level = opt_level};

            check_infinite_cfs(add_deriv<fp_t>(s, 3), fp_t(0), fp_t(1),
                               static_cast<fp_t>(std::numeric_limits<double>::infinity()));
        }
    });
}

TEST_CASE("overflow")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        if (!ival_arith_supported<fp_t>()) {
            WARN("Skipping the test: the arithmetic does not honour the rounding mode on this platform");
            return;
        }

        const auto inf = static_cast<fp_t>(std::numeric_limits<double>::infinity());
        const auto max_val = std::numeric_limits<fp_t>::max();

        // The input polynomial is max_val * x**2, whose derivative is 2 * max_val * x.
        const auto cfs = point_cfs<fp_t>({fp_t(0), fp_t(0), max_val});

        for (const auto opt_level : {0u, 3u}) {
            llvm_state s{kw::opt_level = opt_level};
            const auto deriv = add_deriv<fp_t>(s, 2);

            std::vector<fp_t> enc(2);

            // The upper bound of the coefficient 2 * max_val overflows to +inf, whereas its lower bound (computed while
            // rounding the negated lower bound up) stops at max_val.
            const std::vector<fp_t> bounds_1 = {fp_t(1), fp_t(1)};
            deriv(cfs.data(), bounds_1.data(), enc.data());
            REQUIRE(enc == std::vector<fp_t>{max_val, inf});

            // With x_lo = 0, the lower bound is zero, and the infinite upper bound must not be multiplied by x_lo.
            const std::vector<fp_t> bounds_0 = {fp_t(0), fp_t(1)};
            deriv(cfs.data(), bounds_0.data(), enc.data());
            REQUIRE(enc == std::vector<fp_t>{fp_t(0), inf});
        }
    });
}

TEST_CASE("errors")
{
    llvm_state s;
    auto *fp_t = detail::to_internal_llvm_type<double>(s);

    // A global value with the same name exists already.
    detail::llvm_add_poly_deriv_enclosure(s, "deriv", fp_t, 3);
    REQUIRE_THROWS_MATCHES(detail::llvm_add_poly_deriv_enclosure(s, "deriv", fp_t, 3), std::invalid_argument,
                           Message("Unable to create an LLVM function with name 'deriv' - a global value with the same "
                                   "name already exists in the module"));

    // 2 * (n + 1) overflows std::uint32_t.
    REQUIRE_THROWS_MATCHES(
        detail::llvm_add_poly_deriv_enclosure(s, "deriv_2", fp_t, std::numeric_limits<std::uint32_t>::max() / 2u),
        std::overflow_error, Message("Overflow detected in llvm_add_poly_deriv_enclosure()"));
}

TEST_CASE("caller rounding mode")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        const std::uint32_t n = 20;
        const auto rnd = [](double a, double b) { return rand_uniform<fp_t>(rng, a, b); };

        llvm_state s;
        const auto deriv = add_deriv<fp_t>(s, n);

        for (auto trial = 0u; trial < 12u; ++trial) {
            const auto cfs = rand_cfs(n, trial, fp_t(0), rnd);
            const auto bounds = rand_bounds(trial, fp_t(0), rnd);

            std::vector<fp_t> enc_orig(2), enc_up(2), enc_down(2);

            // Run the function with the caller's original rounding mode.
            deriv(cfs.data(), bounds.data(), enc_orig.data());

            // The caller's original rounding mode.
            const auto orig_rounding = get_rounding<fp_t>();

            // NOTE: the test code does not perform any floating-point computation while the caller's rounding mode is
            // changed.

            // Run the function with the caller's rounding mode set to rounding up.
            set_rounding_up<fp_t>();
            const auto rounding_up = get_rounding<fp_t>();
            deriv(cfs.data(), bounds.data(), enc_up.data());
            const auto rounding_up_after = get_rounding<fp_t>();

            // Run the function with the caller's rounding mode set to rounding down.
            set_rounding_down<fp_t>();
            const auto rounding_down = get_rounding<fp_t>();
            deriv(cfs.data(), bounds.data(), enc_down.data());
            const auto rounding_down_after = get_rounding<fp_t>();

            restore_rounding<fp_t>(orig_rounding);

            // The caller's rounding mode must be restored.
            REQUIRE(rounding_up_after == rounding_up);
            REQUIRE(rounding_down_after == rounding_down);

            // The output must not depend on the caller's rounding mode.
            REQUIRE(enc_up == enc_orig);
            REQUIRE(enc_down == enc_orig);
        }
    });
}

TEST_CASE("real")
{
    using fp_t = mppp::real;

    // NOTE: with 3 bits of precision, several degrees cannot be represented exactly. This exercises the codepath in
    // which the degree is replaced by an interval enclosure.
    for (const auto prec : {3, 11, 53, 113, 200}) {
        const fp_t zero{0, prec};
        const fp_t one{1, prec};

        // eps = 2**(1 - prec) is the distance between 1 and the next value with precision prec.
        const fp_t eps{"0x1p-" + std::to_string(prec - 1), 16, prec};

        // NOTE: the tightness bound in check_enclosure() holds only if (n + 1) * eps is small.
        const auto eps_rat = (prec == 3) ? std::optional<rat>{} : std::optional<rat>{to_rat(eps)};

        const auto rnd = [prec](double a, double b) { return rand_uniform_real(rng, a, b, prec); };

        // NOTE: the function operates on mppp::real values with precision prec. All the mppp::real objects passed to it
        // (inputs and outputs) must have this precision.
        for (const auto n : degrees) {
            for (const auto opt_level : {0u, 3u}) {
                llvm_state s{kw::opt_level = opt_level};
                const auto deriv = add_deriv<fp_t>(s, detail::internal_llvm_type_like(s, zero), n);

                // The same checks as in the "random" test case. Overflow is not possible, hence the output must be
                // finite.
                for (auto trial = 0u; trial < 24u; ++trial) {
                    const auto cfs = rand_cfs(n, trial, zero, rnd);
                    const auto bounds = rand_bounds(trial, zero, rnd);

                    std::vector<fp_t> enc(2u, zero);
                    deriv(cfs.data(), bounds.data(), enc.data());

                    // The function must not alter the precision of the output values.
                    REQUIRE(enc[0].get_prec() == prec);
                    REQUIRE(enc[1].get_prec() == prec);

                    check_enclosure(enc, cfs, bounds, eps_rat, std::nullopt);
                }
            }
        }

        // The same checks as in the "rounding direction" and "infinite coefficients" test cases.
        for (const auto opt_level : {0u, 3u}) {
            llvm_state s2{kw::opt_level = opt_level}, s3{kw::opt_level = opt_level};
            const auto deriv_2 = add_deriv<fp_t>(s2, detail::internal_llvm_type_like(s2, zero), 2);
            const auto deriv_3 = add_deriv<fp_t>(s3, detail::internal_llvm_type_like(s3, zero), 3);

            check_rounding_direction(deriv_2, deriv_3, zero, one, eps);
            check_infinite_cfs(deriv_3, zero, one, fp_t{std::numeric_limits<double>::infinity(), prec});
        }
    }
}
