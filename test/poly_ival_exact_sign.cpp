// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include <heyoka/config.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>

#if defined(HEYOKA_HAVE_REAL128)

#include <mp++/real128.hpp>

#endif

#include <mp++/real.hpp>

#include <heyoka/detail/llvm_helpers.hpp>
#include <heyoka/detail/poly_ival.hpp>
#include <heyoka/llvm_state.hpp>

#include "catch.hpp"
#include "test_utils.hpp"

// Tests for poly_exact_sign().
//
// poly_exact_sign() computes the sign of a polynomial at a point in exact rational arithmetic. The tests check the
// output against a reference implementation based on a different rational number library, and on polynomials whose sign
// at the evaluation point is known.

using namespace heyoka;
using namespace heyoka_test;

using rat = boost::multiprecision::cpp_rational;

std::mt19937 rng(42);

// The polynomial degrees tested.
const std::vector<std::uint32_t> degrees = {0, 1, 2, 3, 4, 7, 10, 20, 40};

// Spread the coefficients cfs with the given stride, filling the gaps with gap.
template <typename T>
std::vector<T> spread(const std::vector<T> &cfs, std::size_t stride, const T &gap)
{
    std::vector<T> ret((cfs.size() - 1u) * stride + 1u, gap);
    for (std::size_t i = 0; i < cfs.size(); ++i) {
        ret[i * stride] = cfs[i];
    }

    return ret;
}

// Check that the sign of the polynomial with coefficients cfs (in ascending order) at the point h is expected, for
// several values of the stride. gap is the value used to fill the gaps between the coefficients: it is NaN in the
// tests, so that reading it by mistake is detected (the conversion of NaN to a rational fails).
template <typename T>
void check_sign(const std::vector<T> &cfs, const T &h, int expected, const T &gap)
{
    for (const auto stride : {1u, 2u, 3u, 7u}) {
        const auto cfs_s = spread(cfs, stride, gap);

        REQUIRE(detail::poly_exact_sign(cfs_s.data(), cfs.size() - 1u, h, stride) == expected);
    }
}

// Reference implementation of poly_exact_sign().
template <typename T>
int ref_sign(const std::vector<T> &cfs, const T &h)
{
    const auto h_rat = to_rat(h);

    rat acc = 0;
    for (auto i = cfs.size(); i > 0u; --i) {
        acc = acc * h_rat + to_rat(cfs[i - 1u]);
    }

    return static_cast<int>(acc > 0) - static_cast<int>(acc < 0);
}

// Check polynomials which have an exact root at h, constructed as (x - h) * q(x), where q has small integer
// coefficients. The values of h are such that all the coefficients are exactly representable in all the types tested.
// When the constant coefficient is increased/decreased by the smallest possible amount, the sign at h must become
// positive/negative.
//
// to_t converts a double to T.
template <typename T, typename F>
void check_exact_zero(const F &to_t, const T &gap)
{
    using std::nextafter;

    std::uniform_int_distribution<int> idist(-10, 10), idist_nz(1, 10);
    std::bernoulli_distribution sign;

    for (const auto h : {1., -1., 2., -2., .5, -.5, 3., -3.}) {
        for (const auto m : {0u, 1u, 2u, 5u, 9u}) {
            // Generate q, making sure that its constant coefficient is nonzero. This way, the constant coefficient of
            // the product is nonzero too, and the perturbations below are relative to a nonzero value.
            std::vector<double> q(m + 1u);
            for (auto &c : q) {
                c = idist(rng);
            }
            q[0] = sign(rng) ? idist_nz(rng) : -idist_nz(rng);

            // Compute (x - h) * q(x).
            std::vector<T> p;
            for (std::uint32_t i = 0; i <= m + 1u; ++i) {
                const auto prev = (i > 0u) ? q[i - 1u] : 0.;
                const auto cur = (i <= m) ? q[i] : 0.;
                p.push_back(to_t(prev - h * cur));
            }

            const auto h_t = to_t(h);

            check_sign(p, h_t, 0, gap);

            const auto c0 = p[0];
            p[0] = nextafter(c0, to_t(1000.));
            check_sign(p, h_t, 1, gap);
            p[0] = nextafter(c0, to_t(-1000.));
            check_sign(p, h_t, -1, gap);
        }
    }
}

// Check the polynomials (x - 1)**n at the points 1 + k*eps, where eps is the distance between 1 and the next
// representable value. The exact values are (k*eps)**n, that is, they are much smaller than the rounding errors of any
// floating-point evaluation. to_t converts a double to T.
template <typename T, typename F>
void check_cancellation(const F &to_t, const T &one, const T &eps, const T &gap)
{
    for (const auto n : {1u, 2u, 3u, 7u, 10u}) {
        // Compute the coefficients of (x - 1)**n, i.e., C(n, k) * (-1)**(n - k).
        std::vector<T> p;
        double binom = 1;
        for (std::uint32_t k = 0; k <= n; ++k) {
            p.push_back(to_t(((n - k) % 2u == 0u) ? binom : -binom));
            binom = binom * (n - k) / (k + 1u);
        }

        check_sign(p, one, 0, gap);

        for (const auto k : {1, 2, 3}) {
            // NOTE: the values 1 + k*eps are exactly representable, whereas the spacing below 1 is eps / 2: 1 - k*eps
            // is also exactly representable.
            const T h_above = one + to_t(static_cast<double>(k)) * eps;
            check_sign(p, h_above, 1, gap);

            const T h_below = one - to_t(static_cast<double>(k)) * eps;
            check_sign(p, h_below, (n % 2u == 0u) ? 1 : -1, gap);
        }
    }
}

// The quiet NaN used to fill the gaps between the coefficients.
template <typename T>
T quiet_nan()
{
    return std::numeric_limits<T>::quiet_NaN();
}

// Generate random polynomial coefficients of type T for a polynomial of degree n, in [-10, 10].
//
// NOTE: every third coefficient is zero.
template <typename T>
std::vector<T> rand_cfs(std::uint32_t n)
{
    std::vector<T> cfs(n + 1u);
    for (std::uint32_t i = 0; i <= n; ++i) {
        cfs[i] = (i % 3u == 2u) ? T(0) : rand_uniform<T>(rng, -10., 10.);
    }

    return cfs;
}

TEST_CASE("random")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        for (const auto n : degrees) {
            for (auto trial = 0; trial < 20; ++trial) {
                const auto cfs = rand_cfs<fp_t>(n);

                // Generate h. The first two trials use h = 0 and h = -0.
                fp_t h(0);
                if (trial == 1) {
                    h = -h;
                } else if (trial > 1) {
                    h = rand_uniform<fp_t>(rng, -10., 10.);
                }

                check_sign(cfs, h, ref_sign(cfs, h), quiet_nan<fp_t>());
            }
        }
    });
}

TEST_CASE("exact zero")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        check_exact_zero<fp_t>([](double v) { return static_cast<fp_t>(v); }, quiet_nan<fp_t>());
    });
}

TEST_CASE("cancellation")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        check_cancellation<fp_t>([](double v) { return static_cast<fp_t>(v); }, fp_t(1),
                                 std::numeric_limits<fp_t>::epsilon(), quiet_nan<fp_t>());
    });
}

// Check that, for the polynomials of the "cancellation" test case, the rigorous enclosure computed by
// llvm_add_poly_eval_enclosure() contains zero, that is, it cannot determine the sign. This is the situation in which
// poly_exact_sign() is used.
//
// NOTE: for n < 3, all the operations may be exact (if the multiply-adds are fused), in which case the enclosure
// determines the sign.
TEST_CASE("undecided enclosure")
{
    const auto eps = std::numeric_limits<double>::epsilon();

    for (const auto n : {3u, 7u, 10u}) {
        llvm_state s;
        detail::llvm_add_poly_eval_enclosure(s, "eval", detail::to_internal_llvm_type<double>(s), n, 1);
        s.compile();
        auto *eval = reinterpret_cast<void (*)(const double *, const double *, double *)>(s.jit_lookup("eval"));

        std::vector<double> p;
        double binom = 1;
        for (std::uint32_t k = 0; k <= n; ++k) {
            p.push_back(((n - k) % 2u == 0u) ? binom : -binom);
            binom = binom * (n - k) / (k + 1u);
        }

        for (const auto h : {1. + eps, 1. - eps}) {
            double enc[2] = {};
            eval(p.data(), &h, enc);

            REQUIRE(enc[0] <= 0);
            REQUIRE(enc[1] >= 0);

            REQUIRE(detail::poly_exact_sign(p.data(), p.size() - 1u, h, 1) != 0);
        }
    }
}

TEST_CASE("real")
{
    using fp_t = mppp::real;

    for (const auto prec : {11, 53, 113, 200}) {
        const fp_t nan{std::numeric_limits<double>::quiet_NaN(), prec};

        const auto to_t = [prec](double v) { return fp_t{v, prec}; };

        // The same checks as in the "random" test case.
        for (const auto n : degrees) {
            for (auto trial = 0; trial < 20; ++trial) {
                std::vector<fp_t> cfs(n + 1u, fp_t{0, prec});
                for (std::uint32_t i = 0; i <= n; ++i) {
                    if (i % 3u != 2u) {
                        cfs[i] = rand_uniform_real(rng, -10., 10., prec);
                    }
                }

                fp_t h{0, prec};
                if (trial == 1) {
                    h = -h;
                } else if (trial > 1) {
                    h = rand_uniform_real(rng, -10., 10., prec);
                }

                check_sign(cfs, h, ref_sign(cfs, h), nan);
            }
        }

        // The same checks as in the "exact zero" and "cancellation" test cases. eps = 2**(1 - prec) is the distance
        // between 1 and the next value with precision prec.
        check_exact_zero<fp_t>(to_t, nan);
        check_cancellation<fp_t>(to_t, fp_t{1, prec}, fp_t{"0x1p-" + std::to_string(prec - 1), 16, prec}, nan);
    }
}
